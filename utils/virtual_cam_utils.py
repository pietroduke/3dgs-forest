import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix, getWorld2View2


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion (w, x, y, z) using Shepperd's method."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22

    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif m00 > m11 and m00 > m22:
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S

    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float = 0.5) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions (w, x, y, z)."""
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = (1.0 - t) * q0 + t * q1
        return q / max(np.linalg.norm(q), 1e-12)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    w0 = math.sin(theta_0 - theta) / sin_theta_0
    w1 = math.sin(theta) / sin_theta_0
    q = w0 * q0 + w1 * q1
    return q / max(np.linalg.norm(q), 1e-12)


def _mean_quat(quats: List[np.ndarray]) -> np.ndarray:
    """Hemisphere-aligned normalized mean quaternion for small angular spread (UAV neighbors)."""
    ref = quats[0] / max(np.linalg.norm(quats[0]), 1e-12)
    acc = np.zeros(4, dtype=np.float64)
    for q in quats:
        qn = q / max(np.linalg.norm(q), 1e-12)
        if float(np.dot(qn, ref)) < 0.0:
            qn = -qn
        acc += qn
    return acc / max(np.linalg.norm(acc), 1e-12)


class VirtualCamera(MiniCam):
    """Lightweight virtual camera carrying DSM-raycasted inverse depth supervision."""

    def __init__(
        self,
        uid: int,
        width: int,
        height: int,
        fovy: float,
        fovx: float,
        cx_norm: float,
        cy_norm: float,
        znear: float,
        zfar: float,
        R: np.ndarray,
        T: np.ndarray,
        target_invdepth: torch.Tensor,
        depth_mask: torch.Tensor,
        valid_ratio: float,
        data_device: str = "cpu",
    ):
        w2v = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0, 1).cuda()
        proj = getProjectionMatrix(
            znear=znear, zfar=zfar, fovX=fovx, fovY=fovy, cx_norm=cx_norm, cy_norm=cy_norm
        ).transpose(0, 1).cuda()
        full_proj = (w2v.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        super().__init__(width, height, fovy, fovx, znear, zfar, w2v, full_proj)

        self.uid = uid
        self.image_name = f"virtual_{uid:04d}"
        self.cx_norm = float(cx_norm)
        self.cy_norm = float(cy_norm)
        self.R = R
        self.T = T
        self.valid_ratio = float(valid_ratio)
        self.data_device = torch.device(data_device)
        # Store compact fp16 target maps to minimize CPU/GPU memory footprint.
        self.target_invdepth = target_invdepth.to(dtype=torch.float16, device=self.data_device)
        self.depth_mask = depth_mask.to(dtype=torch.bool, device=self.data_device)


def _compute_neighbor_edges_and_triangles(
    xy: np.ndarray, edge_factor: float = 1.8
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
    """
    Build interior edges and triangles strictly inside the real camera XY network.
    Uses scipy.spatial.Delaunay when available; falls back to mutual k-NN edges.
    Long boundary edges (> edge_factor * median_edge_len) are removed.
    """
    n = xy.shape[0]
    if n < 2:
        return [], []

    edges_set = set()
    triangles: List[Tuple[int, int, int]] = []

    try:
        from scipy.spatial import Delaunay

        if n >= 3:
            tri = Delaunay(xy)
            simplices = tri.simplices
            all_edge_lens = []
            for a, b, c in simplices:
                for u, v in ((a, b), (b, c), (c, a)):
                    all_edge_lens.append(float(np.linalg.norm(xy[u] - xy[v])))
            if not all_edge_lens:
                return [], []
            max_len = edge_factor * float(np.median(all_edge_lens))

            for a, b, c in simplices:
                a, b, c = int(a), int(b), int(c)
                lab = float(np.linalg.norm(xy[a] - xy[b]))
                lbc = float(np.linalg.norm(xy[b] - xy[c]))
                lca = float(np.linalg.norm(xy[c] - xy[a]))
                if lab <= max_len:
                    edges_set.add((min(a, b), max(a, b)))
                if lbc <= max_len:
                    edges_set.add((min(b, c), max(b, c)))
                if lca <= max_len:
                    edges_set.add((min(c, a), max(c, a)))
                if max(lab, lbc, lca) <= max_len:
                    triangles.append(tuple(sorted((a, b, c))))
            return sorted(edges_set), sorted(set(triangles))
    except ImportError:
        pass

    # Fallback without scipy: mutual k-NN edges on XY plane.
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    k = min(6, n - 1)
    knn_idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    knn_sets = [set(int(j) for j in row) for row in knn_idx]

    cand_edges = []
    cand_lens = []
    for i in range(n):
        for j in knn_sets[i]:
            if i < j and i in knn_sets[j]:
                cand_edges.append((i, j))
                cand_lens.append(float(dist[i, j]))
    if not cand_edges:
        return [], []
    max_len = edge_factor * float(np.median(cand_lens))
    edges = [e for e, d in zip(cand_edges, cand_lens) if d <= max_len]
    return edges, []


def _build_steep_slope_mask(dem_constraint, max_slope: float) -> torch.Tensor:
    """
    Build a boolean (H, W) mask where True marks reliable (non-vertical-cliff) DSM pixels.
    Steep vertical jumps in 2.5D DSM (e.g., side walls of canopies) are masked out.
    """
    if max_slope <= 0:
        return dem_constraint.valid_raw_2d

    dsm = dem_constraint.dsm_raw_2d
    valid = dem_constraint.valid_raw_2d

    dx = torch.zeros_like(dsm)
    dy = torch.zeros_like(dsm)

    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:, :] & valid[:-1, :]
    gx = torch.abs(dsm[:, 1:] - dsm[:, :-1]) * dem_constraint.inv_px_x
    gy = torch.abs(dsm[1:, :] - dsm[:-1, :]) * dem_constraint.inv_px_y

    gx = torch.where(vx, gx, torch.zeros_like(gx))
    gy = torch.where(vy, gy, torch.zeros_like(gy))

    dx[:, :-1] = torch.maximum(dx[:, :-1], gx)
    dx[:, 1:] = torch.maximum(dx[:, 1:], gx)
    dy[:-1, :] = torch.maximum(dy[:-1, :], gy)
    dy[1:, :] = torch.maximum(dy[1:, :], gy)

    return valid & (torch.maximum(dx, dy) <= max_slope)


@torch.no_grad()
def raycast_dsm_invdepth(
    dem_constraint,
    R: np.ndarray,
    T: np.ndarray,
    width: int,
    height: int,
    fovx: float,
    fovy: float,
    cx_norm: float,
    cy_norm: float,
    znear: float,
    zfar: float,
    reliable_mask_2d: torch.Tensor,
    num_coarse_steps: int = 48,
    num_refine_steps: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    GPU ray-cast from a virtual camera onto the raw DSM surface.

    Because camera-space ray directions have z_cam = 1.0, the hit parameter t equals
    p_view.z in scene coordinates, matching diff-gaussian-rasterization's expected
    inverse depth: invdepth = 1.0 / t.

    Returns:
      invdepth: (1, H, W) float32 tensor (0 where invalid)
      mask:     (1, H, W) bool tensor
      valid_ratio: fraction of valid pixels in [0, 1]
    """
    device = dem_constraint.device
    tan_half_x = math.tan(0.5 * fovx)
    tan_half_y = math.tan(0.5 * fovy)

    xs = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / float(width)
    ys = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / float(height)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    # Unnormalized camera-space rays with z_cam = 1.0 so t == p_view.z.
    dir_x = (2.0 * grid_x - 2.0 * cx_norm) * tan_half_x
    dir_y = (2.0 * grid_y - 2.0 * cy_norm) * tan_half_y
    dir_z = torch.ones_like(dir_x)
    dirs_cam = torch.stack((dir_x, dir_y, dir_z), dim=-1)  # (H, W, 3)

    # C2W = [[R, -R @ T], [0, 1]] (matches utils.graphics_utils.getWorld2View2).
    R_t = torch.tensor(R, dtype=torch.float32, device=device)
    T_t = torch.tensor(T, dtype=torch.float32, device=device)
    cam_center = -torch.matmul(R_t, T_t)  # (3,)
    dirs_world = torch.matmul(dirs_cam, R_t.t())  # (H, W, 3)

    # Transform ray origin and directions to DEM coordinates.
    o_dem = torch.matmul(cam_center, dem_constraint.A.t()) + dem_constraint.t  # (3,)
    d_dem = torch.matmul(dirs_world, dem_constraint.A.t())  # (H, W, 3)

    ox, oy, oz = o_dem[0], o_dem[1], o_dem[2]
    dx = d_dem[..., 0]
    dy = d_dem[..., 1]
    dz = d_dem[..., 2]

    # Only downward-pointing rays reliably intersect the 2.5D DSM heightfield from above.
    downward = dz < -1e-3
    dz_safe = torch.where(downward, dz, torch.full_like(dz, -1.0))

    t_enter = torch.clamp((dem_constraint.dsm_global_max - oz) / dz_safe, min=znear)
    t_exit = torch.clamp((dem_constraint.dtm_global_min - oz) / dz_safe, max=zfar)
    ray_active = downward & (t_exit > t_enter)

    if not ray_active.any():
        empty_d = torch.zeros((1, height, width), dtype=torch.float32, device=device)
        empty_m = torch.zeros((1, height, width), dtype=torch.bool, device=device)
        return empty_d, empty_m, 0.0

    # Clamp invalid rays so dt is finite.
    t_enter = torch.where(ray_active, t_enter, torch.full_like(t_enter, znear))
    t_exit = torch.where(ray_active, t_exit, torch.full_like(t_exit, znear))
    span = t_exit - t_enter

    dsm_raw = dem_constraint.dsm_raw_2d
    valid_raw = dem_constraint.valid_raw_2d
    W_dem = dem_constraint.W
    H_dem = dem_constraint.H
    x_min = dem_constraint.x_min
    y_max = dem_constraint.y_max
    inv_px_x = dem_constraint.inv_px_x
    inv_px_y = dem_constraint.inv_px_y

    def _sample_dsm_at_t(t_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        px = ox + t_val * dx
        py = oy + t_val * dy
        ix = torch.floor((px - x_min) * inv_px_x).long()
        iy = torch.floor((y_max - py) * inv_px_y).long()
        in_b = (ix >= 0) & (ix < W_dem) & (iy >= 0) & (iy < H_dem)
        ix_c = ix.clamp_(0, W_dem - 1)
        iy_c = iy.clamp_(0, H_dem - 1)
        z_surf = dsm_raw[iy_c, ix_c]
        v_surf = in_b & valid_raw[iy_c, ix_c]
        return z_surf, v_surf, ix_c, iy_c

    # Coarse march across [t_enter, t_exit] to locate first surface crossing.
    hit = torch.zeros((height, width), dtype=torch.bool, device=device)
    t_lo = t_enter.clone()
    t_hi = t_exit.clone()
    t_prev = t_enter.clone()
    prev_above = torch.ones((height, width), dtype=torch.bool, device=device)

    steps = max(8, int(num_coarse_steps))
    for s in range(steps):
        frac = float(s) / float(steps - 1)
        t_cur = t_enter + frac * span
        z_surf, v_surf, _, _ = _sample_dsm_at_t(t_cur)
        pz = oz + t_cur * dz
        below_surf = v_surf & (pz <= z_surf)

        # Record first valid crossing from above DSM to at/below DSM.
        if s == 0:
            new_hit = False
            prev_above = ray_active & (~below_surf)
        else:
            new_hit = ray_active & (~hit) & prev_above & below_surf
            t_lo = torch.where(new_hit, t_prev, t_lo)
            t_hi = torch.where(new_hit, t_cur, t_hi)
            hit = hit | new_hit
            prev_above = torch.where(v_surf, pz > z_surf, prev_above)
        t_prev = t_cur

    if not hit.any():
        empty_d = torch.zeros((1, height, width), dtype=torch.float32, device=device)
        empty_m = torch.zeros((1, height, width), dtype=torch.bool, device=device)
        return empty_d, empty_m, 0.0

    # Binary bisection refinement within [t_lo, t_hi] (~2 cm precision for 60 m slab).
    for _ in range(max(1, int(num_refine_steps))):
        t_mid = 0.5 * (t_lo + t_hi)
        z_surf, v_surf, _, _ = _sample_dsm_at_t(t_mid)
        pz = oz + t_mid * dz
        is_below = v_surf & (pz <= z_surf)
        t_hi = torch.where(hit & is_below, t_mid, t_hi)
        t_lo = torch.where(hit & (~is_below), t_mid, t_lo)

    t_hit = 0.5 * (t_lo + t_hi)
    _, _, hit_ix, hit_iy = _sample_dsm_at_t(t_hit)
    reliable_hit = hit & reliable_mask_2d[hit_iy, hit_ix] & (t_hit > znear) & (t_hit < zfar)

    invdepth = torch.where(reliable_hit, 1.0 / t_hit.clamp_min(1e-4), torch.zeros_like(t_hit))
    mask = reliable_hit
    valid_ratio = float(mask.float().mean().item())
    return invdepth.unsqueeze(0), mask.unsqueeze(0), valid_ratio


def build_virtual_cameras(
    train_cameras: List,
    dem_constraint,
    mode: str = "both",
    max_virtual_cams: int = 120,
    edge_factor: float = 1.8,
    render_scale: float = 0.25,
    max_slope: float = 5.0,
    min_valid_ratio: float = 0.05,
    num_coarse_steps: int = 48,
    num_refine_steps: int = 6,
    data_device: str = "cpu",
) -> List[VirtualCamera]:
    """
    Interpolate virtual cameras strictly between neighboring real training cameras
    and precompute DSM-raycasted inverse depth maps on GPU.
    """
    if len(train_cameras) < 2:
        print("[VCam] Fewer than 2 training cameras; skipping virtual camera generation.")
        return []

    centers = []
    quats = []
    fovxs = []
    fovys = []
    cxs = []
    cys = []
    widths = []
    heights = []

    for cam in train_cameras:
        R = np.asarray(cam.R, dtype=np.float64)
        T = np.asarray(cam.T, dtype=np.float64)
        C = -R @ T
        centers.append(C)
        quats.append(_rotmat_to_quat(R))
        fovxs.append(float(cam.FoVx))
        fovys.append(float(cam.FoVy))
        cxs.append(float(getattr(cam, "cx_norm", 0.5)))
        cys.append(float(getattr(cam, "cy_norm", 0.5)))
        widths.append(int(cam.image_width))
        heights.append(int(cam.image_height))

    centers_np = np.stack(centers, axis=0)
    # Use XY plane in DEM coordinates for neighborhood graph so tilted scene frames still work.
    centers_dem = centers_np @ dem_constraint.T_scene_to_dem_np[:3, :3].T + dem_constraint.T_scene_to_dem_np[:3, 3]
    edges, triangles = _compute_neighbor_edges_and_triangles(centers_dem[:, :2], edge_factor=edge_factor)

    candidates: List[Tuple[Tuple[int, ...], str]] = []
    mode_l = mode.lower().strip()
    if mode_l in ("edges", "both"):
        for e in edges:
            candidates.append((e, "edge"))
    if mode_l in ("centroids", "both"):
        for tri in triangles:
            candidates.append((tri, "centroid"))

    if not candidates:
        print("[VCam] No valid neighbor pairs/triangles found; skipping virtual camera generation.")
        return []

    # Deterministically subsample evenly if more candidates than max_virtual_cams.
    if max_virtual_cams > 0 and len(candidates) > max_virtual_cams:
        pick_idx = np.linspace(0, len(candidates) - 1, num=max_virtual_cams, dtype=int)
        candidates = [candidates[int(i)] for i in pick_idx]

    scale = max(0.05, min(1.0, float(render_scale)))
    reliable_mask_2d = _build_steep_slope_mask(dem_constraint, max_slope=max_slope)

    znear = float(train_cameras[0].znear)
    zfar = float(train_cameras[0].zfar)

    virtual_cams: List[VirtualCamera] = []
    skipped_low_valid = 0

    for idx, (parents, kind) in enumerate(candidates):
        if kind == "edge":
            i, j = parents
            C_v = 0.5 * (centers_np[i] + centers_np[j])
            q_v = _slerp(quats[i], quats[j], 0.5)
        else:
            C_v = np.mean(centers_np[list(parents)], axis=0)
            q_v = _mean_quat([quats[p] for p in parents])

        R_v = _quat_to_rotmat(q_v)
        T_v = -R_v.T @ C_v

        fovx_v = float(np.mean([fovxs[p] for p in parents]))
        fovy_v = float(np.mean([fovys[p] for p in parents]))
        cx_v = float(np.mean([cxs[p] for p in parents]))
        cy_v = float(np.mean([cys[p] for p in parents]))
        w_v = max(16, int(round(np.mean([widths[p] for p in parents]) * scale)))
        h_v = max(16, int(round(np.mean([heights[p] for p in parents]) * scale)))

        invdepth, dmask, valid_ratio = raycast_dsm_invdepth(
            dem_constraint=dem_constraint,
            R=R_v,
            T=T_v,
            width=w_v,
            height=h_v,
            fovx=fovx_v,
            fovy=fovy_v,
            cx_norm=cx_v,
            cy_norm=cy_v,
            znear=znear,
            zfar=zfar,
            reliable_mask_2d=reliable_mask_2d,
            num_coarse_steps=num_coarse_steps,
            num_refine_steps=num_refine_steps,
        )

        if valid_ratio < min_valid_ratio:
            skipped_low_valid += 1
            continue

        virtual_cams.append(
            VirtualCamera(
                uid=idx,
                width=w_v,
                height=h_v,
                fovy=fovy_v,
                fovx=fovx_v,
                cx_norm=cx_v,
                cy_norm=cy_v,
                znear=znear,
                zfar=zfar,
                R=R_v.astype(np.float32),
                T=T_v.astype(np.float32),
                target_invdepth=invdepth,
                depth_mask=dmask,
                valid_ratio=valid_ratio,
                data_device=data_device,
            )
        )

    if virtual_cams:
        avg_valid = float(np.mean([vc.valid_ratio for vc in virtual_cams])) * 100.0
        print(
            f"[VCam] Generated {len(virtual_cams)}/{len(candidates)} virtual cameras "
            f"(mode={mode_l}, res={virtual_cams[0].image_width}x{virtual_cams[0].image_height}, "
            f"avg_valid={avg_valid:.1f}%, skipped={skipped_low_valid})"
        )
    else:
        print(f"[VCam] Warning: 0 valid virtual cameras generated (skipped={skipped_low_valid}).")

    return virtual_cams


def compute_virtual_depth_loss(
    pred_invdepth: torch.Tensor,
    target_invdepth: torch.Tensor,
    depth_mask: torch.Tensor,
    clamp_rel_error: float = 2.0,
) -> torch.Tensor:
    """
    Scale-invariant relative inverse-depth Smooth-L1 loss on valid DSM-raycasted pixels.
    Independent of UAV flight altitude: a 5% depth error produces ~0.05 loss magnitude.
    """
    if pred_invdepth.ndim == 2:
        pred_invdepth = pred_invdepth.unsqueeze(0)
    if not depth_mask.any():
        return pred_invdepth.new_tensor(0.0)
    pred_v = pred_invdepth[depth_mask]
    tgt_v = target_invdepth[depth_mask].to(dtype=pred_v.dtype)
    rel_err = torch.abs(pred_v - tgt_v) / (tgt_v + 1e-4)
    if clamp_rel_error > 0:
        rel_err = torch.clamp(rel_err, max=clamp_rel_error)
    return F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=0.1)
