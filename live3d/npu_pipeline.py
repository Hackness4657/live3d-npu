"""100% Pure-NPU Live 2D-to-3D Spatial Windows Pipeline for AMD Ryzen AI XDNA 2.

Key Spatial Windows 3D Architecture Upgrades:
  1. Universal AMD XDNA 2 NPU Execution (`VitisAIExecutionProvider` via Ryzen AI 1.9 OR
     Windows ML 2.0 Dynamic Catalog + `ort.ModelCompiler` EP Context caching).
  2. Full Horizontal Resolution Preservation for Half-SBS (ZIMO M1 4K) & Full-SBS (XREAL Aura).
  3. Aspect-Ratio Safe Framing (any Windows app window shape renders without distortion).
  4. Desktop UI & Text Flatness Stabilizer (`ui_text_protection`) so browsers, Explorer,
     and coding/office windows float as crisp flat 3D glass panels without wavy letters.
  5. 3 Instant Scene Profiles: `desktop` (Windows 3D 桌面), `cinema` (劇院), `gaming` (遊戲).
  6. Decoupled 120Hz Depth-Snapped 3D Spatial Cursor & Auto-Hiding Toast HUD!
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ImageNet normalization constants for Depth Anything V2
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

SCENE_PROFILES: Dict[str, dict] = {
    "desktop": {
        "label": "🖥️ Windows 3D 桌面",
        "strength": 0.65,
        "pop_out_bias": 0.08,
        "max_pop_out": 0.36,
        "ema_alpha": 0.30,
        "ui_text_protection": True,
        "subtitle_guard": True,
        "depth_stride": 1,
    },
    "cinema": {
        "label": "🎬 劇院／動畫",
        "strength": 0.92,
        "pop_out_bias": 0.15,
        "max_pop_out": 0.48,
        "ema_alpha": 0.28,
        "ui_text_protection": False,
        "subtitle_guard": True,
        "depth_stride": 1,
    },
    "gaming": {
        "label": "🎮 遊戲低延遲",
        "strength": 1.05,
        "pop_out_bias": 0.18,
        "max_pop_out": 0.50,
        "ema_alpha": 0.55,
        "ui_text_protection": False,
        "subtitle_guard": True,
        "depth_stride": 2,
    },
}

PROFILE_ORDER = ["desktop", "cinema", "gaming"]


def get_profile_label(profile_name: str) -> str:
    """Return localized display label for a 3D scene profile."""
    from live3d.i18n import tr

    key = f"profile_{profile_name}"
    val = tr(key)
    if val != key:
        return val
    return SCENE_PROFILES.get(profile_name, {}).get("label", profile_name)


@dataclass
class Live3DParams:
    """Thread-safe runtime tuning parameters (adjustable live via GUI / hotkeys)."""

    scene_profile: str = "desktop"      # "desktop" | "cinema" | "gaming"

    # Depth controls (Adjustable + Auto-Depth)
    auto_depth: bool = True             # dynamically modulate 3D depth by scene complexity & motion
    strength: float = 0.75              # user depth scale (0.0 flat 2D .. 1.5 strong 3D)
    auto_depth_speed: float = 0.08      # smooth depth gain adaptation rate per frame

    # Pop-out & Convergence controls (Adjustable + Auto-Convergence)
    auto_convergence: bool = True       # dynamically track scene convergence plane
    convergence: float = 0.50           # manual convergence when auto_convergence=False (0..1)
    pop_out_bias: float = 0.12          # pop-out distance offset (-0.35 recessed .. +0.35 closer pop-out)
    max_pop_out: float = 0.45           # safety cap on foreground pop-out above screen plane (0.10..0.50)
    window_violation_guard: bool = True # avoid foreground edges sticking out past left/right bezel
    auto_conv_speed: float = 0.06       # smooth eye-comfort vergence tracking rate per frame

    # Spatial Windows Desktop & Visual Comfort
    ui_text_protection: bool = True     # stabilize disparity inside dense UI/text panels so text stays crisp
    ema_alpha: float = 0.32             # disparity temporal smoothing factor (lower = smoother)
    scene_cut_thresh: float = 0.12      # SAD threshold for hard scene cuts
    subtitle_guard: bool = True         # flatten bottom 14% band to protect taskbar/subtitles/HUD

    # Display / HUD / Cursor
    debug_depth: bool = False           # preview disparity map instead of 3D SBS
    osd_mode: str = "toast"             # "toast" (auto-hide after 2.8s) | "always" | "off"
    stereo_cursor: bool = True          # 120Hz depth-snapped 3D spatial cursor on Left+Right views
    cursor_cloak: bool = False          # hide OS 2D hardware cursor during single-monitor click-through
    click_through: bool = False         # live click-through state synced with Win32BorderlessPresenter
    exit_hotkey_label: str = "Alt+G"    # displayed in OSD
    output_mode: str = "half_sbs"       # "half_sbs" (ZIMO M1) | "full_sbs" (XREAL Aura) | "anaglyph"
    depth_stride: int = 1               # 1 = depth every frame; 2 = depth @ 30fps, synth @ 60fps

    def apply_profile(self, profile_name: str) -> str:
        p = SCENE_PROFILES.get(profile_name)
        if not p:
            return get_profile_label(self.scene_profile)
        self.scene_profile = profile_name
        self.strength = p["strength"]
        self.pop_out_bias = p["pop_out_bias"]
        self.max_pop_out = p["max_pop_out"]
        self.ema_alpha = p["ema_alpha"]
        self.ui_text_protection = p["ui_text_protection"]
        self.subtitle_guard = p["subtitle_guard"]
        self.depth_stride = p.get("depth_stride", 1)
        return get_profile_label(profile_name)


class TemporalDisparityFilter:
    """Temporal stabilizer + Auto-Depth + Auto-Convergence + UI Text Flatness Guard."""

    def __init__(self) -> None:
        self._prev_small: Optional[np.ndarray] = None
        self._ema_disp: Optional[np.ndarray] = None
        self._ema_lo: float = 0.0
        self._ema_hi: float = 1.0
        self.active_convergence: float = 0.50
        self.active_depth_strength: float = 0.75
        self.last_scene_cut: bool = False

    def reset(self) -> None:
        self._prev_small = None
        self._ema_disp = None
        self.active_convergence = 0.50
        self.active_depth_strength = 0.75

    @staticmethod
    def _stabilize_ui_text_regions(disp_01: np.ndarray, small_rgb_01: np.ndarray) -> np.ndarray:
        """Flatten micro-depth ripples inside dense Windows UI / text regions.

        Detects high-frequency luminance edges (text strokes, icons, window borders) via Sobel
        gradients, builds a soft text-density mask, and blends disparity toward a smooth local
        card plane so entire UI windows sit at clean 3D depths while letters stay 100% straight.
        """
        luma = (
            0.299 * small_rgb_01[:, :, 0]
            + 0.587 * small_rgb_01[:, :, 1]
            + 0.114 * small_rgb_01[:, :, 2]
        ).astype(np.float32)
        gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.abs(gx) + np.abs(gy)

        # Local edge density over a ~7x7 neighborhood on 224x392 image
        edge_density = cv2.blur(grad_mag, (9, 9))
        text_mask = np.clip((edge_density - 0.18) * 2.4, 0.0, 0.82).astype(np.float32)

        planar_disp = cv2.blur(disp_01, (19, 19))
        return (disp_01 * (1.0 - text_mask) + planar_disp * text_mask).astype(np.float32)

    def _compute_auto_depth_strength(
        self, raw_disp: np.ndarray, sad: float, params: Live3DParams, is_cut: bool
    ) -> float:
        p5, p50, p95 = np.percentile(raw_disp, (5.0, 50.0, 95.0))
        rel_span = float(p95 - p5) / (abs(float(p50)) + 1e-3)
        scene_gain = float(np.clip(0.50 + 0.52 * min(rel_span / 1.6, 1.35), 0.50, 1.20))
        motion_factor = 1.0 if is_cut else float(np.clip(1.0 - max(0.0, sad - 0.03) * 2.5, 0.75, 1.0))

        target_strength = float(np.clip(params.strength * scene_gain * motion_factor, 0.0, 1.50))

        if is_cut:
            self.active_depth_strength = 0.35 * self.active_depth_strength + 0.65 * target_strength
        else:
            speed = float(np.clip(params.auto_depth_speed, 0.01, 0.50))
            self.active_depth_strength = (
                (1.0 - speed) * self.active_depth_strength + speed * target_strength
            )
        return self.active_depth_strength

    def _compute_auto_convergence(
        self, disp_01: np.ndarray, params: Live3DParams, is_cut: bool
    ) -> float:
        h, w = disp_01.shape
        roi = disp_01[int(h * 0.15) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]
        focus_depth = float(np.percentile(roi, 75.0))

        target_conv = focus_depth - params.pop_out_bias

        if params.window_violation_guard:
            ew = max(2, int(w * 0.08))
            left_edge = disp_01[:, :ew]
            right_edge = disp_01[:, -ew:]
            edge_depth = float(
                max(np.percentile(left_edge, 90.0), np.percentile(right_edge, 90.0))
            )
            edge_floor = edge_depth - max(0.0, params.pop_out_bias) * 0.35
            target_conv = max(target_conv, edge_floor)

        target_conv = float(np.clip(target_conv, 0.08, 0.92))

        if is_cut:
            self.active_convergence = 0.30 * self.active_convergence + 0.70 * target_conv
        else:
            speed = float(np.clip(params.auto_conv_speed, 0.01, 0.50))
            self.active_convergence = (1.0 - speed) * self.active_convergence + speed * target_conv

        return self.active_convergence

    def update(
        self, raw_disp: np.ndarray, small_rgb_01: np.ndarray, params: Live3DParams
    ) -> np.ndarray:
        sad = 0.0
        is_cut = False
        if self._prev_small is not None and self._prev_small.shape == small_rgb_01.shape:
            sad = float(np.mean(np.abs(small_rgb_01 - self._prev_small)))
            if sad > params.scene_cut_thresh:
                is_cut = True
        self._prev_small = small_rgb_01
        self.last_scene_cut = is_cut

        lo, hi = np.percentile(raw_disp, (2.0, 98.0))
        hi = max(float(hi), float(lo) + 1e-4)
        lo = float(lo)

        if self._ema_disp is None or is_cut:
            self._ema_lo, self._ema_hi = lo, hi
        else:
            self._ema_lo = 0.85 * self._ema_lo + 0.15 * lo
            self._ema_hi = 0.85 * self._ema_hi + 0.15 * hi

        norm = np.clip((raw_disp - self._ema_lo) / (self._ema_hi - self._ema_lo + 1e-5), 0.0, 1.0).astype(
            np.float32
        )

        if params.ui_text_protection:
            norm = self._stabilize_ui_text_regions(norm, small_rgb_01)

        if self._ema_disp is None or is_cut or self._ema_disp.shape != norm.shape:
            self._ema_disp = norm
        else:
            a = float(np.clip(params.ema_alpha, 0.05, 1.0))
            self._ema_disp = ((1.0 - a) * self._ema_disp + a * norm).astype(np.float32)

        if params.auto_depth:
            self._compute_auto_depth_strength(raw_disp, sad, params, is_cut)
        else:
            self.active_depth_strength = float(np.clip(params.strength, 0.0, 1.50))

        if params.auto_convergence:
            self._compute_auto_convergence(self._ema_disp, params, is_cut)
        else:
            self.active_convergence = float(
                np.clip(params.convergence - params.pop_out_bias, 0.05, 0.95)
            )

        return self.remap_for_synth(
            self._ema_disp, params, self.active_convergence, self.active_depth_strength
        )

    @staticmethod
    def remap_for_synth(
        disp_01: np.ndarray,
        params: Live3DParams,
        convergence_plane: float,
        effective_strength: Optional[float] = None,
    ) -> np.ndarray:
        eff_str = params.strength if effective_strength is None else effective_strength
        rel = (disp_01 - convergence_plane) * eff_str
        max_pop = float(np.clip(params.max_pop_out, 0.05, 0.50))
        rel = np.clip(rel, -0.50, max_pop)
        mapped = np.clip(rel + 0.5, 0.0, 1.0).astype(np.float32)

        if params.subtitle_guard:
            h = mapped.shape[0]
            band_start = int(h * 0.86)
            band_h = h - band_start
            if band_h > 1:
                ramp = np.linspace(0.0, 0.88, band_h, dtype=np.float32)[:, None]
                mapped[band_start:, :] = mapped[band_start:, :] * (1.0 - ramp) + 0.5 * ramp

        return mapped


def fit_frame_preserve_aspect(
    frame_rgb: np.ndarray, target_w: int, target_h: int
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Resize `frame_rgb` into `(target_h, target_w)` preserving aspect ratio when mismatched.

    Returns `(fitted_rgb, (x_offset_norm, y_offset_norm, width_norm, height_norm))`.
    If aspect ratios are within 6%, performs a direct fast resize with `(0, 0, 1, 1)`.
    """
    src_h, src_w = frame_rgb.shape[:2]
    if src_h == target_h and src_w == target_w:
        return frame_rgb, (0.0, 0.0, 1.0, 1.0)

    src_ar = src_w / max(1, src_h)
    dst_ar = target_w / max(1, target_h)
    if abs(src_ar - dst_ar) / dst_ar <= 0.06:
        return (
            cv2.resize(frame_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA),
            (0.0, 0.0, 1.0, 1.0),
        )

    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(2, int(round(src_w * scale)))
    new_h = max(2, int(round(src_h * scale)))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    viewport = (ox / target_w, oy / target_h, new_w / target_w, new_h / target_h)
    return canvas, viewport


def _load_osd_font(size_px: int):
    """Load a crisp Windows system CJK/Unicode TrueType font for multi-language 3D HUD."""
    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size_px)
            except Exception:
                continue
    return ImageFont.load_default()


def _build_ort_session(
    model_path: Path,
    backend: str,
    config_path: Path,
    cache_dir: Path,
    cache_key: str,
    enable_report: bool = False,
):
    """Create an inference session targeting AMD XDNA NPU, Intel AI Boost NPU, or CPU."""
    from live3d.npu_provider import build_npu_session

    return build_npu_session(
        model_path=model_path,
        backend=backend,
        config_path=config_path,
        cache_dir=cache_dir,
        cache_key=cache_key,
        enable_report=enable_report,
    )


class FastZeroGPUStereoSynthesizer:
    """Ultra-fast ~2.5ms zero-GPU vectorized stereo synthesizer (OpenCV AVX2 remap).

    Automatically engaged ONLY if Stage 2 MPI ONNX did not offload to NPU (e.g. CPU backend
    or a WinML EP build that declines the 300-node MPI graph). Uses asymmetric one-sided
    foreground depth dilation so foreground objects cleanly occlude the background without
    rubbery edge stretching, matching `mpi_synth_model.py`'s exact binocular parallax sign.
    """

    def __init__(self, out_h: int, out_w: int, max_shift_px: Optional[float] = None) -> None:
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.max_shift_px = float(max_shift_px if max_shift_px is not None else max(10.0, round(out_w * 0.0145)))

        # Pre-allocated contiguous coordinate grids & output buffer (0 per-frame allocations)
        gx = np.arange(self.out_w, dtype=np.float32)
        gy = np.arange(self.out_h, dtype=np.float32)
        self._grid_x = np.broadcast_to(gx[None, :], (self.out_h, self.out_w)).copy()
        self._grid_y = np.broadcast_to(gy[:, None], (self.out_h, self.out_w)).copy()
        self._map_l = np.empty((self.out_h, self.out_w), dtype=np.float32)
        self._map_r = np.empty((self.out_h, self.out_w), dtype=np.float32)
        self._sbs_bgr = np.empty((self.out_h, self.out_w * 2, 3), dtype=np.uint8)
        self._dilate_kernel = np.ones((1, 7), dtype=np.uint8)

    def synthesize_bgr(
        self,
        rgb_uint8: np.ndarray,
        disp_lo_hw: np.ndarray,
        output_mode: str = "half_sbs",
        debug_depth: bool = False,
    ) -> np.ndarray:
        if debug_depth:
            vis = np.clip(disp_lo_hw * 255.0, 0, 255).astype(np.uint8)
            vis = cv2.resize(vis, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
            vis_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
            return np.concatenate([vis_bgr, vis_bgr], axis=1)

        disp_hi = cv2.resize(disp_lo_hw, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        # Asymmetric one-sided horizontal max-dilation on foreground prevents rubber-sheet
        # stretching along foreground/background edges while keeping 0% GPU and <0.4ms cost.
        disp_l = cv2.dilate(disp_hi, self._dilate_kernel, anchor=(6, 0), iterations=1)
        disp_r = cv2.dilate(disp_hi, self._dilate_kernel, anchor=(0, 0), iterations=1)

        scale = np.float32(2.0 * self.max_shift_px)
        half = np.float32(0.5)

        # Left eye: closer object (disp > 0.5) shifts RIGHT -> backward sample from x - shift
        np.subtract(disp_l, half, out=self._map_l)
        np.multiply(self._map_l, scale, out=self._map_l)
        np.subtract(self._grid_x, self._map_l, out=self._map_l)

        # Right eye: closer object (disp > 0.5) shifts LEFT -> backward sample from x + shift
        np.subtract(disp_r, half, out=self._map_r)
        np.multiply(self._map_r, scale, out=self._map_r)
        np.add(self._grid_x, self._map_r, out=self._map_r)

        bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        left_bgr = cv2.remap(
            bgr, self._map_l, self._grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        right_bgr = cv2.remap(
            bgr, self._map_r, self._grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        if output_mode == "anaglyph":
            ana = np.empty_like(left_bgr)
            ana[:, :, 0] = right_bgr[:, :, 0]  # B from right
            ana[:, :, 1] = right_bgr[:, :, 1]  # G from right
            ana[:, :, 2] = left_bgr[:, :, 2]   # R from left
            return ana

        self._sbs_bgr[:, : self.out_w, :] = left_bgr
        self._sbs_bgr[:, self.out_w :, :] = right_bgr
        return self._sbs_bgr.copy()


class PureNPULive3DEngine:
    """Asynchronous NPU stereo engine with decoupled 120Hz 3D Spatial Cursor & Unicode Toast HUD."""

    def __init__(
        self,
        depth_model: Path,
        stereo_model: Path,
        backend: str = "npu",
        config_depth: Optional[Path] = None,
        config_stereo: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        params: Optional[Live3DParams] = None,
    ) -> None:
        from live3d.npu_provider import get_session_npu_info
        from live3d.runtime_paths import (
            get_app_data_dir,
            get_resource_path,
            register_npu_dll_dirs,
        )

        register_npu_dll_dirs()
        cfg_depth = config_depth or get_resource_path("vai_ep_config.json")
        cfg_stereo = config_stereo or get_resource_path("vai_ep_config_cnn.json")
        cache = cache_dir or (get_app_data_dir() / "npu_cache")

        self.params = params or Live3DParams()
        self.backend = backend

        self.depth_sess, self.provider_label = _build_ort_session(
            depth_model,
            backend=backend,
            config_path=cfg_depth,
            cache_dir=cache,
            cache_key=f"{depth_model.stem}_bf16",
            enable_report=True,
        )
        self.depth_npu_info = get_session_npu_info(self.depth_sess)

        self.stereo_sess, _ = _build_ort_session(
            stereo_model,
            backend=backend,
            config_path=cfg_stereo if cfg_stereo.exists() else cfg_depth,
            cache_dir=cache,
            cache_key=f"{stereo_model.stem}_bf16",
            enable_report=True,
        )
        self.stereo_npu_info = get_session_npu_info(self.stereo_sess)

        d_inp = self.depth_sess.get_inputs()[0]
        self.depth_in_name = d_inp.name
        self.depth_h, self.depth_w = int(d_inp.shape[2]), int(d_inp.shape[3])

        s_rgb_inp = self.stereo_sess.get_inputs()[0]
        s_disp_inp = self.stereo_sess.get_inputs()[1]
        self.stereo_rgb_name = s_rgb_inp.name
        self.stereo_disp_name = s_disp_inp.name
        self.synth_h, self.synth_w = int(s_rgb_inp.shape[2]), int(s_rgb_inp.shape[3])

        # Engage 2.5ms zero-GPU vectorized stereo automatically if Stage 2 ONNX fell back to CPU
        # (avoids running a 300-node MPI graph on CPU at 300ms / 45% CPU!).
        self._fast_stereo: Optional[FastZeroGPUStereoSynthesizer] = None
        if not self.stereo_npu_info.get("npu_active", False):
            self._fast_stereo = FastZeroGPUStereoSynthesizer(self.synth_h, self.synth_w)
            stereo_desc = f"Fast Zero-GPU Stereo ({self.synth_w}x{self.synth_h}/eye)"
        else:
            stereo_desc = f"Pure-NPU MPI ({self.synth_w}x{self.synth_h}/eye, {self.stereo_npu_info['npu_nodes']} NPU ops)"

        print(
            f"[Engine] {self.provider_label} | "
            f"Depth: {self.depth_w}x{self.depth_h} (NPU={self.depth_npu_info['npu_active']}, "
            f"NPU_ops={self.depth_npu_info['npu_nodes']}) | Stereo: {stereo_desc}"
        )

        self._temporal = TemporalDisparityFilter()
        self._last_mapped_disp = np.full((1, 1, self.depth_h, self.depth_w), 0.5, dtype=np.float32)

        # Pre-allocated contiguous float32 NPU input buffers (zero per-frame heap churn!)
        self._d_inp_buf = np.empty((1, 3, self.depth_h, self.depth_w), dtype=np.float32)
        self._s_rgb_buf = np.empty((1, 3, self.synth_h, self.synth_w), dtype=np.float32)

        self._in_lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._pending_rgb: Optional[np.ndarray] = None
        self._clean_sbs_bgr: Optional[np.ndarray] = None
        self._clean_disp_hw: np.ndarray = np.full((self.depth_h, self.depth_w), 0.5, dtype=np.float32)
        self._viewport: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self._frame_seq: int = 0
        self._frame_idx: int = 0

        # Toast HUD timer & cached multi-language TrueType HUD bitmap
        self._toast_until: float = time.perf_counter() + 3.5
        self._toast_banner: str = ""
        self._osd_cache_key: Tuple[str, str, int] = ("", "", 0)
        self._osd_cache_bgr: Optional[np.ndarray] = None

        self.fps: float = 0.0
        self.depth_ms: float = 0.0
        self.synth_ms: float = 0.0

        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    @property
    def active_convergence(self) -> float:
        return self._temporal.active_convergence

    @property
    def active_depth_strength(self) -> float:
        return self._temporal.active_depth_strength

    @property
    def frame_seq(self) -> int:
        return self._frame_seq

    def is_toast_visible(self) -> bool:
        return time.perf_counter() < self._toast_until

    def notify_toast(self, banner: str = "", duration_sec: float = 2.8) -> None:
        """Pop up the stereo-safe HUD toast for `duration_sec` seconds."""
        self._toast_banner = banner
        self._toast_until = time.perf_counter() + duration_sec

    def submit_frame(self, rgb_uint8: np.ndarray) -> None:
        """Submit latest captured RGB frame (drops stale frames to keep latency minimal)."""
        with self._in_lock:
            self._pending_rgb = rgb_uint8

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)

    def render_presentable_frame(
        self, source_cursor_norm: Optional[Tuple[float, float]] = None
    ) -> Optional[np.ndarray]:
        """Composite 120Hz Depth-Snapped 3D Spatial Cursor & Toast HUD onto latest NPU frame."""
        with self._out_lock:
            if self._clean_sbs_bgr is None:
                return None
            base = self._clean_sbs_bgr
            disp_hw = self._clean_disp_hw
            vp = self._viewport

        p = self.params
        now = time.perf_counter()
        need_osd = p.osd_mode == "always" or (p.osd_mode == "toast" and now < self._toast_until)
        need_cursor = p.stereo_cursor and source_cursor_norm is not None

        if not need_osd and not need_cursor:
            return base

        out = base.copy()
        if need_cursor and source_cursor_norm is not None:
            self._draw_depth_snapped_cursor(out, disp_hw, source_cursor_norm, vp)
        if need_osd:
            self._draw_osd(out)
        return out

    def _draw_depth_snapped_cursor(
        self,
        bgr: np.ndarray,
        disp_hw: np.ndarray,
        src_cursor: Tuple[float, float],
        viewport: Tuple[float, float, float, float],
    ) -> None:
        """Draw a binocular 3D Spatial Cursor snapped to the surface depth under the pointer."""
        sx_n, sy_n = src_cursor
        if not (0.0 <= sx_n <= 1.0 and 0.0 <= sy_n <= 1.0):
            return

        vx, vy, vw, vh = viewport
        nx = vx + sx_n * vw
        ny = vy + sy_n * vh

        dh, dw = disp_hw.shape
        dy = min(dh - 1, max(0, int(ny * dh)))
        dx = min(dw - 1, max(0, int(nx * dw)))
        local_d = float(disp_hw[dy, dx])
        max_shift = max(8.0, self.synth_w * 0.014)
        shift_px = int(round((local_d - 0.5) * 2.0 * max_shift * 0.85 + 1.5))

        p = self.params
        h, w = bgr.shape[:2]
        if p.output_mode in ("full_sbs", "half_sbs"):
            half_w = w // 2
            aspect_x = 0.55 if p.output_mode == "half_sbs" else 1.0
            scale_ui = max(1.0, h / 600.0)
            cy = int(ny * h)

            for eye_idx, base_x in enumerate((0, half_w)):
                eye_sign = 1 if eye_idx == 0 else -1
                cx = base_x + int(nx * half_w) + eye_sign * shift_px
                cx = max(base_x + 1, min(base_x + half_w - 2, cx))

                pts = np.array(
                    [
                        [cx, cy],
                        [cx, cy + int(round(18 * scale_ui))],
                        [cx + int(round(5 * aspect_x * scale_ui)), cy + int(round(14 * scale_ui))],
                        [cx + int(round(9 * aspect_x * scale_ui)), cy + int(round(21 * scale_ui))],
                        [cx + int(round(12 * aspect_x * scale_ui)), cy + int(round(19 * scale_ui))],
                        [cx + int(round(8 * aspect_x * scale_ui)), cy + int(round(12 * scale_ui))],
                        [cx + int(round(14 * aspect_x * scale_ui)), cy + int(round(12 * scale_ui))],
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(bgr, [pts], True, (15, 23, 42), 2, cv2.LINE_AA)
                cv2.fillPoly(bgr, [pts], (255, 255, 255))
        else:
            cx, cy = int(nx * w), int(ny * h)
            cv2.circle(bgr, (cx, cy), 6, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(bgr, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def _get_cached_osd_strip(self, text: str, max_w: int, output_mode: str) -> Optional[np.ndarray]:
        """Render a crisp TrueType multi-language HUD pill and cache the BGR array."""
        key = (text, output_mode, max_w)
        if self._osd_cache_key == key and self._osd_cache_bgr is not None:
            return self._osd_cache_bgr

        try:
            from PIL import Image, ImageDraw

            font_px = 14 if output_mode != "half_sbs" else 15
            font = _load_osd_font(font_px)
            dummy = Image.new("RGB", (16, 16))
            d0 = ImageDraw.Draw(dummy)
            bbox = d0.textbbox((0, 0), text, font=font)
            tw = max(40, bbox[2] - bbox[0])
            th = max(14, bbox[3] - bbox[1])

            pad_x, pad_y = 12, 6
            box_w = min(max_w, tw + pad_x * 2)
            box_h = th + pad_y * 2

            img = Image.new("RGB", (box_w, box_h), (15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, box_w - 1, box_h - 1), outline=(14, 165, 233), width=1)
            draw.text((pad_x, pad_y - bbox[1]), text, font=font, fill=(165, 243, 252))

            rgb = np.asarray(img, dtype=np.uint8)
            if output_mode == "half_sbs":
                # Pre-compress 0.62x horizontally so Half-SBS 2x stretch renders natural proportions
                squished_w = max(32, min(max_w, int(round(box_w * 0.62))))
                rgb = cv2.resize(rgb, (squished_w, box_h), interpolation=cv2.INTER_AREA)

            bgr_strip = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._osd_cache_key = key
            self._osd_cache_bgr = bgr_strip
            return bgr_strip
        except Exception:
            return None

    def _draw_osd(self, bgr: np.ndarray) -> None:
        """Stamp cached multi-language stereo HUD pill at comfortable +2px foreground parallax."""
        p = self.params
        d_tag = "AUTO" if p.auto_depth else "MAN"
        c_tag = "AUTO" if p.auto_convergence else "MAN"
        ct_tag = " [CT]" if p.click_through else ""
        prof_lbl = "".join(ch for ch in get_profile_label(p.scene_profile) if ord(ch) <= 0xFFFF).strip()
        extra = (
            f"  |  {self._toast_banner}"
            if self._toast_banner and time.perf_counter() < self._toast_until
            else ""
        )
        text = (
            f"{prof_lbl}{ct_tag} • {self.provider_label} {self.fps:.0f}fps "
            f"(D:{self.depth_ms:.0f}ms S:{self.synth_ms:.0f}ms)  |  "
            f"Depth({d_tag}) {self.active_depth_strength:.2f}  |  "
            f"Pop {p.pop_out_bias:+.2f}  |  "
            f"Conv({c_tag}) {self.active_convergence:.2f}  |  {p.exit_hotkey_label}{extra}"
        )
        text = "".join(ch for ch in text if ord(ch) <= 0xFFFF)

        h, w = bgr.shape[:2]
        if p.output_mode in ("full_sbs", "half_sbs"):
            half_w = w // 2
            strip = self._get_cached_osd_strip(text, max_w=max(64, half_w - 28), output_mode=p.output_mode)
            if strip is not None:
                sh, sw = strip.shape[:2]
                if 10 + sh < h:
                    # +2px binocular parallax -> floats gently in front of screen plane
                    lx = min(half_w - sw - 2, 14)
                    rx = max(half_w + 2, half_w + 10)
                    if lx >= 0 and rx + sw <= w:
                        bgr[10 : 10 + sh, lx : lx + sw] = strip
                        bgr[10 : 10 + sh, rx : rx + sw] = strip
                        return
            # ASCII fallback
            scale = 0.42 if p.output_mode == "full_sbs" else 0.35
            for ox in (12, half_w + 12):
                cv2.rectangle(bgr, (ox - 6, 8), (ox + half_w - 24, 32), (15, 23, 42), -1)
                cv2.putText(bgr, text, (ox, 25), cv2.FONT_HERSHEY_SIMPLEX, scale, (125, 249, 255), 1, cv2.LINE_AA)
        else:
            strip = self._get_cached_osd_strip(text, max_w=max(64, w - 24), output_mode="anaglyph")
            if strip is not None:
                sh, sw = strip.shape[:2]
                if 10 + sh < h and 10 + sw <= w:
                    bgr[10 : 10 + sh, 10 : 10 + sw] = strip
                    return
            cv2.rectangle(bgr, (8, 8), (min(w - 12, 720), 32), (15, 23, 42), -1)
            cv2.putText(bgr, text, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (125, 249, 255), 1, cv2.LINE_AA)

    def _format_clean_bgr(self, sbs_chw: np.ndarray, disp_hw: np.ndarray) -> np.ndarray:
        """Convert NPU Full-SBS [1, 3, H, 2*W] float32 into full-resolution BGR uint8."""
        p = self.params
        if p.debug_depth:
            vis = np.clip(disp_hw * 255.0, 0, 255).astype(np.uint8)
            vis = cv2.resize(vis, (self.synth_w, self.synth_h), interpolation=cv2.INTER_LINEAR)
            vis_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
            return np.concatenate([vis_bgr, vis_bgr], axis=1)

        sbs_rgb = np.clip(sbs_chw[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

        if p.output_mode == "anaglyph":
            left = sbs_rgb[:, : self.synth_w, :]
            right = sbs_rgb[:, self.synth_w :, :]
            anaglyph_bgr = np.empty_like(left)
            anaglyph_bgr[:, :, 0] = right[:, :, 2]
            anaglyph_bgr[:, :, 1] = right[:, :, 1]
            anaglyph_bgr[:, :, 2] = left[:, :, 0]
            return anaglyph_bgr

        return cv2.cvtColor(sbs_rgb, cv2.COLOR_RGB2BGR)

    def _worker_loop(self) -> None:
        t_stat = time.perf_counter()
        frames = 0
        inv_255 = np.float32(1.0 / 255.0)

        while self._running:
            with self._in_lock:
                frame_rgb = self._pending_rgb
                self._pending_rgb = None

            if frame_rgb is None:
                time.sleep(0.001)
                continue

            self._frame_idx += 1
            stride = max(1, int(self.params.depth_stride))

            # Fit source frame cleanly preserving aspect ratio
            synth_rgb, viewport = fit_frame_preserve_aspect(frame_rgb, self.synth_w, self.synth_h)

            # --- Stage 1: Monocular Depth on AMD XDNA / Intel AI Boost NPU ---
            if (self._frame_idx - 1) % stride == 0:
                t0 = time.perf_counter()
                small = cv2.resize(
                    synth_rgb, (self.depth_w, self.depth_h), interpolation=cv2.INTER_AREA
                )
                small_01 = small.astype(np.float32) * inv_255
                np.divide(small_01.transpose(2, 0, 1) - _MEAN, _STD, out=self._d_inp_buf[0])

                raw_disp = self.depth_sess.run(None, {self.depth_in_name: self._d_inp_buf})[0].squeeze()
                mapped = self._temporal.update(raw_disp, small_01, self.params)
                self._last_mapped_disp = np.ascontiguousarray(mapped[None, None, :, :])
                self.depth_ms = (time.perf_counter() - t0) * 1000.0
            else:
                if self._temporal._ema_disp is not None:
                    if not self.params.auto_depth:
                        self._temporal.active_depth_strength = float(
                            np.clip(self.params.strength, 0.0, 1.50)
                        )
                    if not self.params.auto_convergence:
                        self._temporal.active_convergence = float(
                            np.clip(self.params.convergence - self.params.pop_out_bias, 0.05, 0.95)
                        )
                    mapped = self._temporal.remap_for_synth(
                        self._temporal._ema_disp,
                        self.params,
                        self._temporal.active_convergence,
                        self._temporal.active_depth_strength,
                    )
                    self._last_mapped_disp = np.ascontiguousarray(mapped[None, None, :, :])

            # --- Stage 2: Pure-NPU MPI Stereo (or Fast 2.5ms Zero-GPU Stereo safety net) ---
            t1 = time.perf_counter()
            if self._fast_stereo is not None:
                clean_bgr = self._fast_stereo.synthesize_bgr(
                    synth_rgb,
                    self._last_mapped_disp[0, 0],
                    output_mode=self.params.output_mode,
                    debug_depth=self.params.debug_depth,
                )
                self.synth_ms = (time.perf_counter() - t1) * 1000.0
            else:
                np.multiply(synth_rgb.transpose(2, 0, 1), inv_255, out=self._s_rgb_buf[0], casting="unsafe")
                sbs_chw = self.stereo_sess.run(
                    None,
                    {
                        self.stereo_rgb_name: self._s_rgb_buf,
                        self.stereo_disp_name: self._last_mapped_disp,
                    },
                )[0]
                self.synth_ms = (time.perf_counter() - t1) * 1000.0
                clean_bgr = self._format_clean_bgr(sbs_chw, self._last_mapped_disp[0, 0])

            with self._out_lock:
                self._clean_sbs_bgr = clean_bgr
                self._clean_disp_hw = self._last_mapped_disp[0, 0].copy()
                self._viewport = viewport
                self._frame_seq += 1

            frames += 1
            now = time.perf_counter()
            if now - t_stat >= 1.0:
                self.fps = frames / (now - t_stat)
                frames = 0
                t_stat = now
