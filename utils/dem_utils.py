import json
import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _quat_to_rotmat(r: torch.Tensor) -> torch.Tensor:
    """Convert unnormalized (N, 4) wxyz quaternions to (N, 3, 3) rotation matrices on any device."""
    norm = torch.sqrt(torch.sum(r * r, dim=-1, keepdim=True) + 1e-12)
    q = r / norm
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.empty((q.size(0), 3, 3), dtype=r.dtype, device=r.device)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _make_sim3_matrix(
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Build a 4x4 Sim(3) matrix (yaw around Z axis, uniform scale, translation)."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = scale * c
    T[0, 1] = -scale * s
    T[1, 0] = scale * s
    T[1, 1] = scale * c
    T[2, 2] = scale
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def load_scene_to_dem_transform(
    transform_path: str = "",
    source_path: str = "",
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    scale: float = 1.0,
) -> Tuple[np.ndarray, str]:
    """
    Resolve the 4x4 Sim(3) transform mapping scene/COLMAP coordinates -> DEM coordinates (e.g., UTM).

    Supported JSON formats for transform_path:
      - {"matrix_4x4": [[...], [...], [...], [...]]}
      - {"translation": [dx, dy, dz], "yaw_deg": 0.0, "scale": 1.0}
      - {"offset": [dx, dy, dz], "yaw_deg": 0.0, "scale": 1.0}
    """
    resolved_path = transform_path
    if not resolved_path and source_path:
        candidate = os.path.join(source_path, "dem_transform.json")
        if os.path.exists(candidate):
            resolved_path = candidate

    if resolved_path:
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(f"DEM transform file not found: {resolved_path}")
        with open(resolved_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "matrix_4x4" in data:
            T = np.asarray(data["matrix_4x4"], dtype=np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"Expected 4x4 matrix in {resolved_path}, got {T.shape}")
            return T, f"file:{resolved_path}"
        tr = data.get("translation", data.get("offset", [0.0, 0.0, 0.0]))
        yw = float(data.get("yaw_deg", 0.0))
        sc = float(data.get("scale", 1.0))
        return _make_sim3_matrix(tuple(tr), yw, sc), f"file:{resolved_path}"

    is_manual = (
        any(abs(v) > 1e-9 for v in offset)
        or abs(yaw_deg) > 1e-9
        or abs(scale - 1.0) > 1e-9
    )
    if is_manual:
        return _make_sim3_matrix(offset, yaw_deg, scale), "cli_args"

    return np.eye(4, dtype=np.float64), "identity"


def _sanitize_elevation_array(arr: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    if nodata is not None and np.isfinite(nodata):
        out[np.isclose(out, float(nodata), rtol=1e-5, atol=1e-3)] = np.nan
    out[~np.isfinite(out)] = np.nan
    # Guard against common sentinel values such as -9999 or -3.4e38.
    out[out < -1e4] = np.nan
    return out


def _get_cache_path(dsm_path: str, dtm_path: str, target_res: float, cache_dir: str = "") -> str:
    dsm_stat = os.stat(dsm_path)
    dtm_stat = os.stat(dtm_path)
    tag = (
        f"res{target_res:.4f}"
        f"_dsm{dsm_stat.st_size}_{int(dsm_stat.st_mtime)}"
        f"_dtm{dtm_stat.st_size}_{int(dtm_stat.st_mtime)}"
    )
    base_dir = cache_dir if cache_dir else os.path.dirname(os.path.abspath(dtm_path))
    return os.path.join(base_dir, f"dem_cache_{tag}.npz")


def load_aligned_dem_grids(
    dsm_path: str,
    dtm_path: str,
    target_res: float = 0.15,
    cache_dir: str = "",
    use_cache: bool = True,
) -> Dict[str, object]:
    """
    Load DSM and DTM GeoTIFFs onto a single shared (H, W) float32 grid.
      - DSM uses MAX resampling to preserve canopy tops.
      - DTM uses MIN resampling to preserve ground surface.
      - Both NoData masks are normalized to NaN and combined into valid_mask.
      - Results are cached as a compressed .npz for instant reloads.
    """
    if not os.path.exists(dsm_path):
        raise FileNotFoundError(f"DSM file not found: {dsm_path}")
    if not os.path.exists(dtm_path):
        raise FileNotFoundError(f"DTM file not found: {dtm_path}")

    cache_path = _get_cache_path(dsm_path, dtm_path, target_res, cache_dir)
    if use_cache and os.path.exists(cache_path):
        print(f"[DEM] Loading cached DSM/DTM grid from {cache_path}")
        cached = np.load(cache_path, allow_pickle=False)
        return {
            "dsm": cached["dsm"],
            "dtm": cached["dtm"],
            "valid_mask": cached["valid_mask"],
            "x_min": float(cached["x_min"]),
            "x_max": float(cached["x_max"]),
            "y_min": float(cached["y_min"]),
            "y_max": float(cached["y_max"]),
            "pixel_size_x": float(cached["pixel_size_x"]),
            "pixel_size_y": float(cached["pixel_size_y"]),
            "crs": str(cached["crs"]),
        }

    try:
        import rasterio
        from rasterio.transform import from_bounds
        from rasterio.warp import Resampling, reproject
    except ImportError as exc:
        raise ImportError(
            "Loading GeoTIFF DSM/DTM requires 'rasterio'. "
            "Install it with `pip install rasterio` (or provide a pre-built cache .npz)."
        ) from exc

    with rasterio.open(dtm_path) as dtm_src, rasterio.open(dsm_path) as dsm_src:
        if dtm_src.crs is not None and dsm_src.crs is not None and dtm_src.crs != dsm_src.crs:
            print(f"[DEM] Warning: CRS differs (DSM={dsm_src.crs}, DTM={dtm_src.crs}). Reprojecting DSM to DTM CRS.")

        # Shared grid anchored to DTM's CRS and intersection bounds (or DTM bounds).
        x_min = max(float(dtm_src.bounds.left), float(dsm_src.bounds.left)) if dtm_src.crs == dsm_src.crs else float(dtm_src.bounds.left)
        x_max = min(float(dtm_src.bounds.right), float(dsm_src.bounds.right)) if dtm_src.crs == dsm_src.crs else float(dtm_src.bounds.right)
        y_min = max(float(dtm_src.bounds.bottom), float(dsm_src.bounds.bottom)) if dtm_src.crs == dsm_src.crs else float(dtm_src.bounds.bottom)
        y_max = min(float(dtm_src.bounds.top), float(dsm_src.bounds.top)) if dtm_src.crs == dsm_src.crs else float(dtm_src.bounds.top)

        if target_res > 0:
            dst_w = max(1, int(math.ceil((x_max - x_min) / target_res)))
            dst_h = max(1, int(math.ceil((y_max - y_min) / target_res)))
        else:
            dst_w = int(dtm_src.width)
            dst_h = int(dtm_src.height)

        dst_transform = from_bounds(x_min, y_min, x_max, y_max, dst_w, dst_h)
        dst_crs = dtm_src.crs

        print(
            f"[DEM] Resampling DSM ({dsm_src.width}x{dsm_src.height}, max) and "
            f"DTM ({dtm_src.width}x{dtm_src.height}, min) -> shared grid ({dst_w}x{dst_h})..."
        )

        dtm_dst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(dtm_src, 1),
            destination=dtm_dst,
            src_transform=dtm_src.transform,
            src_crs=dtm_src.crs,
            src_nodata=dtm_src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.min,
        )

        dsm_dst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(dsm_src, 1),
            destination=dsm_dst,
            src_transform=dsm_src.transform,
            src_crs=dsm_src.crs,
            src_nodata=dsm_src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.max,
        )

        dtm_arr = _sanitize_elevation_array(dtm_dst, dtm_src.nodata)
        dsm_arr = _sanitize_elevation_array(dsm_dst, dsm_src.nodata)
        valid_mask = np.isfinite(dsm_arr) & np.isfinite(dtm_arr)

        # Ensure DSM >= DTM on valid pixels to avoid an empty feasible band from tiny rounding errors.
        dsm_arr[valid_mask] = np.maximum(dsm_arr[valid_mask], dtm_arr[valid_mask])
        dsm_arr[~valid_mask] = np.nan
        dtm_arr[~valid_mask] = np.nan

        pixel_size_x = (x_max - x_min) / float(dst_w)
        pixel_size_y = (y_max - y_min) / float(dst_h)
        crs_str = str(dst_crs) if dst_crs is not None else ""

    if use_cache:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(
            cache_path,
            dsm=dsm_arr,
            dtm=dtm_arr,
            valid_mask=valid_mask,
            x_min=np.float64(x_min),
            x_max=np.float64(x_max),
            y_min=np.float64(y_min),
            y_max=np.float64(y_max),
            pixel_size_x=np.float64(pixel_size_x),
            pixel_size_y=np.float64(pixel_size_y),
            crs=crs_str,
        )
        print(f"[DEM] Saved cache to {cache_path}")

    return {
        "dsm": dsm_arr,
        "dtm": dtm_arr,
        "valid_mask": valid_mask,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "pixel_size_x": pixel_size_x,
        "pixel_size_y": pixel_size_y,
        "crs": crs_str,
    }


class DEMConstraint:
    """
    GPU-resident DSM/DTM elevation constraint for 3D Gaussian Splatting.

    Provides:
      1. Exact Sim(3) mapping from scene coordinates into DEM coordinates.
      2. Anisotropic Gaussian extent (sigma_x, sigma_y, sigma_z) in DEM coordinates.
      3. Local-footprint DSM max / DTM min sampling (safe around steep canopy edges).
      4. Coarse-to-fine margin annealing.
      5. Differentiable soft elevation hinge loss (horizontal lookups detached).
    """

    def __init__(
        self,
        dsm_grid: np.ndarray,
        dtm_grid: np.ndarray,
        valid_mask: np.ndarray,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        T_scene_to_dem: np.ndarray,
        device: str = "cuda",
        margin_high_init: float = 1.5,
        margin_high_final: float = 0.5,
        margin_low_init: float = 1.5,
        margin_low_final: float = 0.5,
        extent_k: float = 2.0,
        max_footprint_radius: float = 1.5,
    ):
        assert dsm_grid.shape == dtm_grid.shape == valid_mask.shape
        self.device = torch.device(device)
        self.H, self.W = dsm_grid.shape
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.span_x = self.x_max - self.x_min
        self.span_y = self.y_max - self.y_min
        self.pixel_size_x = self.span_x / float(self.W)
        self.pixel_size_y = self.span_y / float(self.H)

        self.margin_high_init = float(margin_high_init)
        self.margin_high_final = float(margin_high_final)
        self.margin_low_init = float(margin_low_init)
        self.margin_low_final = float(margin_low_final)
        self.extent_k = float(extent_k)
        self.max_footprint_radius = float(max_footprint_radius)

        # Store sentinels for invalid pixels so reduction ops never bleed NaNs.
        dsm_clean = np.where(valid_mask, dsm_grid, -1e9).astype(np.float32)
        dtm_clean = np.where(valid_mask, dtm_grid, 1e9).astype(np.float32)

        # Precompute 3x3 dilated DSM (local max) and eroded DTM (local min) once on GPU
        # so the soft elevation loss only needs a single integer lookup per Gaussian.
        # Keep raw DSM/valid 2D maps (~10 MB at 0.25m) for accurate virtual-camera ray-casting.
        with torch.no_grad():
            self.dsm_raw_2d = torch.from_numpy(dsm_clean).to(self.device).contiguous()
            self.valid_raw_2d = torch.from_numpy(valid_mask).to(self.device).contiguous()
            dtm_2d = torch.from_numpy(dtm_clean).to(self.device).unsqueeze(0).unsqueeze(0)
            dsm_pad = F.pad(self.dsm_raw_2d.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=-1e9)
            dtm_pad = F.pad(dtm_2d, (1, 1, 1, 1), mode="constant", value=1e9)
            self.dsm_dilated_2d = F.max_pool2d(dsm_pad, kernel_size=3, stride=1, padding=0).squeeze(0).squeeze(0).contiguous()
            self.dtm_eroded_2d = (-F.max_pool2d(-dtm_pad, kernel_size=3, stride=1, padding=0)).squeeze(0).squeeze(0).contiguous()
            self.valid_dilated_2d = ((self.dsm_dilated_2d > -1e8) & (self.dtm_eroded_2d < 1e8)).contiguous()
            if valid_mask.any():
                self.dsm_global_max = float(np.max(dsm_grid[valid_mask]))
                self.dtm_global_min = float(np.min(dtm_grid[valid_mask]))
            else:
                self.dsm_global_max = 0.0
                self.dtm_global_min = 0.0
            del dtm_2d, dsm_pad, dtm_pad

        self.inv_px_x = float(self.W) / self.span_x
        self.inv_px_y = float(self.H) / self.span_y

        T_np = np.asarray(T_scene_to_dem, dtype=np.float64)
        self.T_scene_to_dem_np = T_np
        self.A = torch.tensor(T_np[:3, :3], dtype=torch.float32, device=self.device)
        self.t = torch.tensor(T_np[:3, 3], dtype=torch.float32, device=self.device)
        self.a_z = self.A[2].contiguous()
        self.t_z = self.t[2]
        self.A_inv = torch.linalg.inv(self.A)

        # 5-point cross footprint offset pattern in normalized [-1, 1] units (used in hard enforce).
        self.footprint_offsets = torch.tensor(
            [
                [0.0, 0.0],
                [-1.0, 0.0],
                [1.0, 0.0],
                [0.0, -1.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
            device=self.device,
        )

    @classmethod
    def from_args(cls, args, scene_points_xyz: Optional[np.ndarray] = None, device: str = "cuda") -> "DEMConstraint":
        if not args.dsm_path or not args.dtm_path:
            raise ValueError("Both --dsm_path and --dtm_path must be specified when --use_dem_constraint is enabled.")

        grids = load_aligned_dem_grids(
            dsm_path=args.dsm_path,
            dtm_path=args.dtm_path,
            target_res=args.dem_target_res,
            cache_dir=args.dem_cache_dir,
            use_cache=True,
        )

        T_np, src = load_scene_to_dem_transform(
            transform_path=args.dem_transform,
            source_path=args.source_path,
            offset=(args.dem_offset_x, args.dem_offset_y, args.dem_offset_z),
            yaw_deg=args.dem_yaw_deg,
            scale=args.dem_scale,
        )
        print(f"[DEM] Using scene->DEM transform from: {src}")

        valid_ratio = float(np.mean(grids["valid_mask"])) * 100.0
        print(
            f"[DEM] Grid {grids['dsm'].shape[1]}x{grids['dsm'].shape[0]} "
            f"px=({grids['pixel_size_x']:.3f}m, {grids['pixel_size_y']:.3f}m) "
            f"X=[{grids['x_min']:.2f}, {grids['x_max']:.2f}] "
            f"Y=[{grids['y_min']:.2f}, {grids['y_max']:.2f}] "
            f"valid={valid_ratio:.1f}%"
        )

        constraint = cls(
            dsm_grid=grids["dsm"],
            dtm_grid=grids["dtm"],
            valid_mask=grids["valid_mask"],
            x_min=grids["x_min"],
            x_max=grids["x_max"],
            y_min=grids["y_min"],
            y_max=grids["y_max"],
            T_scene_to_dem=T_np,
            device=device,
            margin_high_init=args.dem_margin_high_init,
            margin_high_final=args.dem_margin_high_final,
            margin_low_init=args.dem_margin_low_init,
            margin_low_final=args.dem_margin_low_final,
            extent_k=args.dem_extent_k,
            max_footprint_radius=args.dem_max_footprint_radius,
        )

        if scene_points_xyz is not None and scene_points_xyz.shape[0] > 0:
            pts = torch.as_tensor(scene_points_xyz, dtype=torch.float32, device=constraint.device)
            pts_dem = constraint.transform_points(pts)
            in_xy = (
                (pts_dem[:, 0] >= constraint.x_min)
                & (pts_dem[:, 0] <= constraint.x_max)
                & (pts_dem[:, 1] >= constraint.y_min)
                & (pts_dem[:, 1] <= constraint.y_max)
            )
            overlap_pct = float(in_xy.float().mean().item()) * 100.0
            print(f"[DEM] Initial point overlap with DEM XY bounds: {overlap_pct:.1f}%")
            if overlap_pct < 1.0:
                raise RuntimeError(
                    f"Initial scene points have {overlap_pct:.1f}% XY overlap with DEM bounds "
                    f"X=[{constraint.x_min:.2f}, {constraint.x_max:.2f}], "
                    f"Y=[{constraint.y_min:.2f}, {constraint.y_max:.2f}]. "
                    f"Scene DEM X range=[{pts_dem[:, 0].min().item():.2f}, {pts_dem[:, 0].max().item():.2f}], "
                    f"Y range=[{pts_dem[:, 1].min().item():.2f}, {pts_dem[:, 1].max().item():.2f}]. "
                    "Please provide a valid --dem_transform JSON or --dem_offset_x/y/z."
                )

        return constraint

    def get_margins(self, iteration: int, max_iterations: int) -> Tuple[float, float]:
        """Linearly anneal upper and lower margins from init to final across training."""
        if max_iterations <= 0:
            return self.margin_high_final, self.margin_low_final
        t = float(max(0.0, min(1.0, iteration / float(max_iterations))))
        m_high = self.margin_high_init + t * (self.margin_high_final - self.margin_high_init)
        m_low = self.margin_low_init + t * (self.margin_low_final - self.margin_low_init)
        return m_high, m_low

    def transform_points(self, xyz: torch.Tensor) -> torch.Tensor:
        return torch.matmul(xyz, self.A.t()) + self.t

    def compute_dem_basis(
        self, scaling: torch.Tensor, rotation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Gaussian basis in DEM coordinates.
        Returns:
          R_scene: (N, 3, 3) normalized rotation matrices in scene coordinates.
          L_dem:   (N, 3, 3) scaled basis columns A @ R_scene @ diag(scaling) in DEM coords.
          sigma:   (N, 3) exact standard deviations (sigma_x, sigma_y, sigma_z) along DEM axes.
        """
        R_scene = _quat_to_rotmat(rotation)
        L_scene = R_scene * scaling.unsqueeze(1)
        L_dem = torch.matmul(self.A.unsqueeze(0), L_scene)
        sigma = torch.sqrt(torch.sum(L_dem * L_dem, dim=-1) + 1e-12)
        return R_scene, L_dem, sigma

    def _compute_z_and_sigma_z(
        self, xyz: torch.Tensor, scaling: torch.Tensor, rotation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute exact DEM elevation z_dem and vertical std sigma_z without building
        full (N, 3, 3) rotation matrices. Exact for any Sim(3) transform A.
        """
        z_dem = torch.matmul(xyz, self.a_z) + self.t_z

        q = rotation * torch.rsqrt(torch.sum(rotation * rotation, dim=-1, keepdim=True) + 1e-12)
        w = q[:, 0:1]
        v = q[:, 1:4]
        a_z = self.a_z.unsqueeze(0)
        # Compute R^T @ a_z via Rodrigues quaternion action (inverted sign on w).
        t_vec = 2.0 * torch.cross(v, a_z.expand_as(v), dim=-1)
        r_t_az = a_z - w * t_vec + torch.cross(v, t_vec, dim=-1)
        l_dem_z = r_t_az * scaling
        sigma_z = torch.sqrt(torch.sum(l_dem_z * l_dem_z, dim=-1) + 1e-12)
        return z_dem, sigma_z

    @torch.no_grad()
    def sample_bounds_fast(self, xyz_dem: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Fast 1-point integer lookup against precomputed 3x3 dilated DSM / eroded DTM."""
        N = xyz_dem.shape[0]
        if N == 0:
            empty_f = torch.empty((0,), dtype=xyz_dem.dtype, device=xyz_dem.device)
            empty_b = torch.empty((0,), dtype=torch.bool, device=xyz_dem.device)
            return {"valid": empty_b, "dsm_max": empty_f, "dtm_min": empty_f}

        ix = torch.floor((xyz_dem[:, 0] - self.x_min) * self.inv_px_x).long()
        iy = torch.floor((self.y_max - xyz_dem[:, 1]) * self.inv_px_y).long()
        in_bounds = (ix >= 0) & (ix < self.W) & (iy >= 0) & (iy < self.H)

        ix_c = ix.clamp_(0, self.W - 1)
        iy_c = iy.clamp_(0, self.H - 1)

        dsm_v = self.dsm_dilated_2d[iy_c, ix_c]
        dtm_v = self.dtm_eroded_2d[iy_c, ix_c]
        valid = in_bounds & self.valid_dilated_2d[iy_c, ix_c]

        dsm_max = torch.where(valid, torch.maximum(dsm_v, dtm_v), torch.zeros_like(dsm_v))
        dtm_min = torch.where(valid, dtm_v, torch.zeros_like(dtm_v))
        return {"valid": valid, "dsm_max": dsm_max, "dtm_min": dtm_min}

    @torch.no_grad()
    def sample_footprint_bounds(
        self,
        xyz_dem: torch.Tensor,
        sigma_dem: torch.Tensor,
        k: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample local max(DSM) and min(DTM) across each Gaussian's XY footprint
        using 5-point direct integer indexing against the dilated DSM / eroded DTM.
        """
        k_val = self.extent_k if k is None else float(k)
        N = xyz_dem.shape[0]
        if N == 0:
            empty_f = torch.empty((0,), dtype=xyz_dem.dtype, device=xyz_dem.device)
            empty_b = torch.empty((0,), dtype=torch.bool, device=xyz_dem.device)
            return {"valid": empty_b, "dsm_max": empty_f, "dtm_min": empty_f}

        rx = torch.clamp(k_val * sigma_dem[:, 0], min=0.0, max=self.max_footprint_radius)
        ry = torch.clamp(k_val * sigma_dem[:, 1], min=0.0, max=self.max_footprint_radius)

        # (N, 5) query points in DEM XY.
        qx = xyz_dem[:, 0:1] + rx.unsqueeze(1) * self.footprint_offsets[:, 0].unsqueeze(0)
        qy = xyz_dem[:, 1:2] + ry.unsqueeze(1) * self.footprint_offsets[:, 1].unsqueeze(0)

        ix = torch.floor((qx - self.x_min) * self.inv_px_x).long()
        iy = torch.floor((self.y_max - qy) * self.inv_px_y).long()
        in_bounds = (ix >= 0) & (ix < self.W) & (iy >= 0) & (iy < self.H)

        ix_c = ix.clamp_(0, self.W - 1)
        iy_c = iy.clamp_(0, self.H - 1)

        dsm_s = self.dsm_dilated_2d[iy_c, ix_c]
        dtm_s = self.dtm_eroded_2d[iy_c, ix_c]
        sample_valid = in_bounds & self.valid_dilated_2d[iy_c, ix_c]

        dsm_masked = torch.where(sample_valid, dsm_s, torch.full_like(dsm_s, -1e9))
        dtm_masked = torch.where(sample_valid, dtm_s, torch.full_like(dtm_s, 1e9))

        any_valid = sample_valid.any(dim=1)
        dsm_max = dsm_masked.max(dim=1).values
        dtm_min = dtm_masked.min(dim=1).values
        dsm_max = torch.where(any_valid, torch.maximum(dsm_max, dtm_min), torch.zeros_like(dsm_max))
        dtm_min = torch.where(any_valid, dtm_min, torch.zeros_like(dtm_min))

        return {"valid": any_valid, "dsm_max": dsm_max, "dtm_min": dtm_min}

    def compute_elevation_loss(
        self,
        raw_xyz: torch.Tensor,
        raw_scaling: torch.Tensor,
        raw_rotation: torch.Tensor,
        raw_opacity: torch.Tensor,
        margin_high: float,
        margin_low: float,
        k: Optional[float] = None,
        active_mask: Optional[torch.Tensor] = None,
        scaling_activation=torch.exp,
        opacity_activation=torch.sigmoid,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Two-stage fast soft elevation hinge loss:
          1. Under torch.no_grad(), evaluate candidate (optionally visible-only) Gaussians
             with fast 1-point integer DEM indexing and no (N, 3, 3) matrix allocations.
          2. Run autograd ONLY on the small subset of Gaussians actually violating DSM/DTM.
        """
        k_val = self.extent_k if k is None else float(k)

        with torch.no_grad():
            if active_mask is not None:
                if active_mask.dtype == torch.bool:
                    mask_1d = active_mask
                    if mask_1d.ndim > 1:
                        if mask_1d.shape[0] == raw_xyz.shape[0]:
                            mask_1d = mask_1d.reshape(raw_xyz.shape[0], -1).any(dim=-1)
                        else:
                            mask_1d = mask_1d.reshape(-1)
                    if mask_1d.shape[0] != raw_xyz.shape[0]:
                        raise ValueError(
                            f"active_mask length ({mask_1d.shape[0]}) does not match Gaussians count ({raw_xyz.shape[0]}). "
                            f"Original active_mask shape: {tuple(active_mask.shape)}"
                        )
                    cand_idx = torch.nonzero(mask_1d, as_tuple=False).reshape(-1)
                else:
                    # gaussian_renderer returns visibility_filter as (radii > 0).nonzero() with shape (K, 1)
                    cand_idx = active_mask.reshape(-1).long()
                if cand_idx.numel() == 0:
                    zero = raw_xyz.new_tensor(0.0)
                    return zero, {"num_valid": 0.0, "num_above": 0.0, "num_below": 0.0, "max_excess": 0.0}
                xyz_c = raw_xyz[cand_idx]
                scale_c = scaling_activation(raw_scaling[cand_idx])
                rot_c = raw_rotation[cand_idx]
                op_c = opacity_activation(raw_opacity[cand_idx].squeeze(-1))
            else:
                cand_idx = None
                xyz_c = raw_xyz
                scale_c = scaling_activation(raw_scaling)
                rot_c = raw_rotation
                op_c = opacity_activation(raw_opacity.squeeze(-1))

            # Only need X/Y for lookup and Z/sigma_z for elevation comparison.
            xyz_dem_xy = torch.matmul(xyz_c, self.A[:2].t()) + self.t[:2]
            z_dem_c, sigma_z_c = self._compute_z_and_sigma_z(xyz_c, scale_c, rot_c)

            bounds = self.sample_bounds_fast(xyz_dem_xy)
            valid = bounds["valid"]
            if not valid.any():
                zero = raw_xyz.new_tensor(0.0)
                return zero, {"num_valid": 0.0, "num_above": 0.0, "num_below": 0.0, "max_excess": 0.0}

            z_hi = bounds["dsm_max"] + margin_high
            z_lo = bounds["dtm_min"] - margin_low
            above = valid & ((z_dem_c + k_val * sigma_z_c) > z_hi)
            below = valid & ((z_dem_c - k_val * sigma_z_c) < z_lo)
            viol_local = above | below

            num_valid = float(valid.sum().item())
            num_above = float(above.sum().item())
            num_below = float(below.sum().item())

            if not viol_local.any():
                zero = raw_xyz.new_tensor(0.0)
                return zero, {"num_valid": num_valid, "num_above": 0.0, "num_below": 0.0, "max_excess": 0.0}

            denom = op_c[valid].sum().clamp_min(1.0)
            if cand_idx is not None:
                viol_idx = cand_idx[viol_local]
            else:
                viol_idx = torch.nonzero(viol_local, as_tuple=False).squeeze(-1)
            z_hi_v = z_hi[viol_local]
            z_lo_v = z_lo[viol_local]
            w_v = op_c[viol_local]

        # Stage 2: Differentiable forward ONLY on violating Gaussians.
        xyz_v = raw_xyz[viol_idx]
        scale_v = scaling_activation(raw_scaling[viol_idx])
        rot_v = raw_rotation[viol_idx]
        z_dem_v, sigma_z_v = self._compute_z_and_sigma_z(xyz_v, scale_v, rot_v)

        upper_excess = F.relu((z_dem_v + k_val * sigma_z_v) - z_hi_v)
        lower_excess = F.relu(z_lo_v - (z_dem_v - k_val * sigma_z_v))
        loss = (w_v * (upper_excess + lower_excess)).sum() / denom

        with torch.no_grad():
            max_excess = float(torch.maximum(upper_excess, lower_excess).max().item())

        return loss, {
            "num_valid": num_valid,
            "num_above": num_above,
            "num_below": num_below,
            "max_excess": max_excess,
        }
