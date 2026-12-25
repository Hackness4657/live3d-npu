"""100% Pure-NPU Live 2D-to-3D Pipeline for AMD Ryzen AI XDNA 2 (Zero GPU Compute).

Both stages run strictly on AMD XDNA 2 NPU via ONNX Runtime VitisAIExecutionProvider:
  Stage 1: Monocular Depth Estimation (`da2_small_*.onnx`, BF16)
  Stage 2: Edge-Aware Fast Guided Upsampling + Multi-Plane Stereo Synthesis
           (`mpi_stereo_*.onnx`, BF16 -> outputs Full-SBS Left|Right directly)

Between Stage 1 and Stage 2, lightweight temporal & stereography stabilization runs on
the tiny low-res disparity map (224x364):
  - Scene-cut detection (SAD) to reset temporal history instantly on camera cuts
  - Robust 2%..98% percentile scaling with smoothed bounds (eliminates depth pumping)
  - Disparity EMA smoothing (eliminates frame-to-frame flicker)
  - Auto-Convergence (tracks central subject depth smoothly + prevents window violations)
  - Adjustable Pop-out Distance (`pop_out_bias`) & Max Pop-out Safety Cap (`max_pop_out`)
  - Subtitle / Bottom-HUD depth flattening
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ImageNet normalization constants for Depth Anything V2
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class Live3DParams:
    """Thread-safe runtime tuning parameters (adjustable live via GUI / hotkeys)."""

    # Depth controls (Adjustable + Auto-Depth)
    auto_depth: bool = True             # dynamically modulate 3D depth by scene complexity & motion
    strength: float = 0.90              # user depth scale (0.0 flat 2D .. 1.5 strong 3D)
    auto_depth_speed: float = 0.08      # smooth depth gain adaptation rate per frame

    # Pop-out & Convergence controls (Adjustable + Auto-Convergence)
    auto_convergence: bool = True       # dynamically track scene convergence plane
    convergence: float = 0.50           # manual convergence when auto_convergence=False (0..1)
    pop_out_bias: float = 0.14          # pop-out distance offset (-0.35 recessed .. +0.35 closer pop-out)
    max_pop_out: float = 0.50           # safety cap on foreground pop-out above screen plane (0.10..0.50)
    window_violation_guard: bool = True # avoid foreground edges sticking out past left/right bezel
    auto_conv_speed: float = 0.06       # smooth eye-comfort vergence tracking rate per frame

    # Temporal & visual comfort
    ema_alpha: float = 0.35             # disparity temporal smoothing factor (lower = smoother)
    scene_cut_thresh: float = 0.12      # SAD threshold for hard scene cuts
    subtitle_guard: bool = True         # flatten bottom 14% band to protect subtitles/HUD

    # Display / performance
    debug_depth: bool = False           # preview disparity map instead of 3D SBS
    show_osd: bool = True               # show compact live status HUD
    stereo_cursor: bool = True          # draw dual-eye cursor on Left+Right halves (fixes ZIMO M1 double cursor)
    exit_hotkey_label: str = "Alt+G"    # displayed in OSD
    output_mode: str = "half_sbs"       # "half_sbs" (ZIMO M1) | "full_sbs" (XREAL Aura) | "anaglyph"
    depth_stride: int = 1               # 1 = depth every frame; 2 = depth @ 30fps, synth @ 60fps


class TemporalDisparityFilter:
    """Temporal stabilizer + Auto-Depth + Auto-Convergence + Pop-out Distance controller."""

    def __init__(self) -> None:
        self._prev_small: Optional[np.ndarray] = None
        self._ema_disp: Optional[np.ndarray] = None
        self._ema_lo: float = 0.0
        self._ema_hi: float = 1.0
        self.active_convergence: float = 0.50
        self.active_depth_strength: float = 0.90
        self.last_scene_cut: bool = False

    def reset(self) -> None:
        self._prev_small = None
        self._ema_disp = None
        self.active_convergence = 0.50
        self.active_depth_strength = 0.90

    def _compute_auto_depth_strength(
        self, raw_disp: np.ndarray, sad: float, params: Live3DParams, is_cut: bool
    ) -> float:
        """Compute scene-adaptive 3D depth strength (Auto-Depth).

        - Measures relative depth dynamic range (p95 - p5) / (median + eps) and spatial depth
          spread so flat scenes/UI/close-ups don't get over-inflated, while rich multi-layer
          scenes open up cleanly.
        - Slightly eases depth during rapid camera pans (high SAD) to reduce motion discomfort.
        - Multiplies by user's `params.strength` so manual fine-tuning still works in Auto mode.
        """
        p5, p50, p95 = np.percentile(raw_disp, (5.0, 50.0, 95.0))
        rel_span = float(p95 - p5) / (abs(float(p50)) + 1e-3)
        # Map relative span into comfort gain [0.45, 1.20]
        scene_gain = float(np.clip(0.45 + 0.55 * min(rel_span / 1.6, 1.35), 0.45, 1.20))

        # Motion comfort attenuation during fast pans (non-cut)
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
        """Estimate comfortable convergence plane with window-violation guard & pop-out bias.

        - Samples central ROI (where the viewer focuses) at 75th percentile for subject depth.
        - Checks left/right 8% screen edges to detect objects touching the frame bezel.
        - Shifts convergence behind the subject by `pop_out_bias` so foreground pops out
          toward the viewer by the user's preferred distance (or recedes if negative).
        - Glides smoothly during continuous shots (~300-500ms eye comfort), snaps faster on cuts.
        """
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
        """Stabilize raw depth and remap into [0, 1] for the NPU MPI Stereo Synthesizer."""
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

        norm = np.clip((raw_disp - self._ema_lo) / (self._ema_hi - self._ema_lo + 1e-5), 0.0, 1.0)

        if self._ema_disp is None or is_cut or self._ema_disp.shape != norm.shape:
            self._ema_disp = norm.astype(np.float32)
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
        """Remap [0, 1] normalized disparity using live depth strength, convergence & pop-out cap.

        The NPU MPI synthesizer treats:
          0.5 = zero-disparity screen plane (convergence)
          1.0 = max foreground pop-out (+max_shift_px)
          0.0 = max background recess  (-max_shift_px)
        """
        eff_str = params.strength if effective_strength is None else effective_strength
        rel = (disp_01 - convergence_plane) * eff_str
        # Cap foreground pop-out (positive side) independently for eye comfort
        max_pop = float(np.clip(params.max_pop_out, 0.05, 0.50))
        rel = np.clip(rel, -0.50, max_pop)
        mapped = np.clip(rel + 0.5, 0.0, 1.0).astype(np.float32)

        if params.subtitle_guard:
            h = mapped.shape[0]
            band_start = int(h * 0.86)
            band_h = h - band_start
            if band_h > 1:
                ramp = np.linspace(0.0, 0.85, band_h, dtype=np.float32)[:, None]
                mapped[band_start:, :] = mapped[band_start:, :] * (1.0 - ramp) + 0.5 * ramp

        return mapped


def _build_ort_session(
    model_path: Path,
    backend: str,
    config_path: Path,
    cache_dir: Path,
    cache_key: str,
    enable_report: bool = False,
):
    """Create an ONNX Runtime session targeting AMD XDNA 2 NPU (or CPU fallback)."""
    import onnxruntime as ort

    ctx_candidate = model_path.with_name(f"{model_path.stem}_ctx.onnx")
    use_ctx = backend == "npu" and ctx_candidate.exists()
    actual_path = ctx_candidate if use_ctx else model_path

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 2

    if backend == "npu":
        cache_dir.mkdir(parents=True, exist_ok=True)
        if enable_report:
            os.environ["XLNX_ONNX_EP_REPORT_FILE"] = f"{cache_key}_report.json"

        vai_opts = {
            "cache_dir": str(cache_dir.resolve()),
            "cache_key": cache_key,
            "enable_cache_file_io_in_mem": "0",
        }
        if not use_ctx and config_path.exists():
            vai_opts["config_file"] = str(config_path.resolve())

        print(f"[NPU] Loading {actual_path.name} on VitisAIExecutionProvider (AMD XDNA 2)...")
        return ort.InferenceSession(
            str(actual_path),
            sess_options=sess_opts,
            providers=["VitisAIExecutionProvider"],
            provider_options=[vai_opts],
        )

    if backend == "cpu":
        print(f"[CPU] Loading {model_path.name} on CPUExecutionProvider (test/fallback mode)...")
        return ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    raise ValueError(f"Unsupported backend: {backend}. Pure-NPU build supports 'npu' or 'cpu'.")


class PureNPULive3DEngine:
    """Asynchronous single-worker NPU engine (zero AIE context contention, zero GPU compute)."""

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
        from live3d.runtime_paths import (
            get_app_data_dir,
            get_resource_path,
            register_ryzen_ai_dll_dirs,
        )

        register_ryzen_ai_dll_dirs()
        cfg_depth = config_depth or get_resource_path("vai_ep_config.json")
        cfg_stereo = config_stereo or get_resource_path("vai_ep_config_cnn.json")
        cache = cache_dir or (get_app_data_dir() / "npu_cache")

        self.params = params or Live3DParams()
        self.backend = backend

        self.depth_sess = _build_ort_session(
            depth_model,
            backend=backend,
            config_path=cfg_depth,
            cache_dir=cache,
            cache_key=f"{depth_model.stem}_bf16",
            enable_report=True,
        )
        self.stereo_sess = _build_ort_session(
            stereo_model,
            backend=backend,
            config_path=cfg_stereo if cfg_stereo.exists() else cfg_depth,
            cache_dir=cache,
            cache_key=f"{stereo_model.stem}_bf16",
            enable_report=True,
        )

        d_inp = self.depth_sess.get_inputs()[0]
        self.depth_in_name = d_inp.name
        self.depth_h, self.depth_w = int(d_inp.shape[2]), int(d_inp.shape[3])

        s_rgb_inp = self.stereo_sess.get_inputs()[0]
        s_disp_inp = self.stereo_sess.get_inputs()[1]
        self.stereo_rgb_name = s_rgb_inp.name
        self.stereo_disp_name = s_disp_inp.name
        self.synth_h, self.synth_w = int(s_rgb_inp.shape[2]), int(s_rgb_inp.shape[3])

        print(
            f"[Engine] Depth input: {self.depth_w}x{self.depth_h} | "
            f"NPU Stereo Synth: {self.synth_w}x{self.synth_h} per eye "
            f"(Full-SBS {self.synth_w * 2}x{self.synth_h})"
        )

        self._temporal = TemporalDisparityFilter()
        self._last_mapped_disp = np.full((1, 1, self.depth_h, self.depth_w), 0.5, dtype=np.float32)

        self._in_lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._pending_rgb: Optional[np.ndarray] = None
        self._latest_sbs_bgr: Optional[np.ndarray] = None
        self._cursor_norm: Optional[tuple[float, float]] = None
        self._frame_idx = 0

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

    def set_cursor_norm(self, norm_xy: Optional[tuple[float, float]]) -> None:
        """Update normalized cursor position (0..1, 0..1) on the output monitor for stereo cursor."""
        self._cursor_norm = norm_xy

    def submit_frame(self, rgb_uint8: np.ndarray) -> None:
        """Submit latest captured RGB frame (drops stale frames to keep latency minimal)."""
        with self._in_lock:
            self._pending_rgb = rgb_uint8

    def get_latest_output_bgr(self) -> Optional[np.ndarray]:
        """Return latest NPU-generated output image (HxWx3 BGR uint8 for Win32 GDI blit)."""
        with self._out_lock:
            return self._latest_sbs_bgr

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)

    def _draw_stereo_cursor(self, bgr: np.ndarray) -> np.ndarray:
        """Draw a synchronized dual-eye pointer at zero parallax so SBS displays fuse 1 crisp cursor."""
        p = self.params
        pos = self._cursor_norm
        if not p.stereo_cursor or pos is None:
            return bgr
        nx, ny = pos
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return bgr

        h, w = bgr.shape[:2]
        if p.output_mode in ("full_sbs", "half_sbs"):
            half_w = w // 2
            sx = 0.5 if p.output_mode == "half_sbs" else 1.0
            cy = int(ny * h)
            for base_x in (0, half_w):
                cx = base_x + int(nx * half_w)
                pts = np.array(
                    [
                        [cx, cy],
                        [cx, cy + 16],
                        [cx + int(round(4 * sx)), cy + 12],
                        [cx + int(round(8 * sx)), cy + 19],
                        [cx + int(round(10 * sx)), cy + 17],
                        [cx + int(round(6 * sx)), cy + 11],
                        [cx + int(round(12 * sx)), cy + 11],
                    ],
                    dtype=np.int32,
                )
                cv2.fillPoly(bgr, [pts], (255, 255, 255))
                cv2.polylines(bgr, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cx, cy = int(nx * w), int(ny * h)
            cv2.circle(bgr, (cx, cy), 5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(bgr, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        return bgr

    def _draw_osd(self, bgr: np.ndarray) -> np.ndarray:
        """Draw stereo-safe cursor + compact HUD at the top of each eye view."""
        bgr = self._draw_stereo_cursor(bgr)
        p = self.params
        if not p.show_osd:
            return bgr
        d_tag = "AUTO" if p.auto_depth else "MAN"
        c_tag = "AUTO" if p.auto_convergence else "MAN"
        text = (
            f"NPU {self.fps:.0f}fps | "
            f"Depth({d_tag}):{self.active_depth_strength:.2f} | "
            f"Pop:{p.pop_out_bias:+.2f} | "
            f"Conv({c_tag}):{self.active_convergence:.2f} | {p.exit_hotkey_label}:Exit"
        )
        h, w = bgr.shape[:2]
        if p.output_mode in ("full_sbs", "half_sbs"):
            half_w = w // 2
            scale = 0.45 if p.output_mode == "full_sbs" else 0.34
            box_w = min(half_w - 14, 620 if p.output_mode == "full_sbs" else 440)
            for ox in (8, half_w + 8):
                cv2.rectangle(bgr, (ox - 4, 6), (ox + box_w, 28), (0, 0, 0), -1)
                cv2.putText(
                    bgr, text, (ox, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, (80, 255, 160), 1, cv2.LINE_AA
                )
        else:
            cv2.rectangle(bgr, (8, 6), (620, 30), (0, 0, 0), -1)
            cv2.putText(
                bgr, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 160), 1, cv2.LINE_AA
            )
        return bgr

    def _format_output_bgr(self, sbs_chw: np.ndarray, disp_hw: np.ndarray) -> np.ndarray:
        """Convert NPU Full-SBS [1, 3, H, 2*W] float32 into BGR uint8 for Win32 display."""
        p = self.params
        if p.debug_depth:
            vis = np.clip(disp_hw * 255.0, 0, 255).astype(np.uint8)
            vis = cv2.resize(vis, (self.synth_w, self.synth_h), interpolation=cv2.INTER_NEAREST)
            vis_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
            out = np.concatenate([vis_bgr, vis_bgr], axis=1)
            return self._draw_osd(out)

        sbs_rgb = np.clip(sbs_chw[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

        if p.output_mode == "anaglyph":
            left = sbs_rgb[:, : self.synth_w, :]
            right = sbs_rgb[:, self.synth_w :, :]
            anaglyph_bgr = np.empty_like(left)
            anaglyph_bgr[:, :, 0] = right[:, :, 2]  # B
            anaglyph_bgr[:, :, 1] = right[:, :, 1]  # G
            anaglyph_bgr[:, :, 2] = left[:, :, 0]   # R
            return self._draw_osd(anaglyph_bgr)

        sbs_bgr = cv2.cvtColor(sbs_rgb, cv2.COLOR_RGB2BGR)
        if p.output_mode == "half_sbs":
            sbs_bgr = cv2.resize(sbs_bgr, (self.synth_w, self.synth_h), interpolation=cv2.INTER_AREA)

        return self._draw_osd(sbs_bgr)

    def _worker_loop(self) -> None:
        t_stat = time.perf_counter()
        frames = 0

        while self._running:
            with self._in_lock:
                frame_rgb = self._pending_rgb
                self._pending_rgb = None

            if frame_rgb is None:
                time.sleep(0.001)
                continue

            self._frame_idx += 1
            stride = max(1, int(self.params.depth_stride))

            # --- Stage 1: Monocular Depth on AMD XDNA 2 NPU ---
            if (self._frame_idx - 1) % stride == 0:
                t0 = time.perf_counter()
                small = cv2.resize(
                    frame_rgb, (self.depth_w, self.depth_h), interpolation=cv2.INTER_AREA
                )
                small_01 = small.astype(np.float32) * (1.0 / 255.0)
                d_inp = np.ascontiguousarray(((small_01.transpose(2, 0, 1) - _MEAN) / _STD)[None, ...])

                raw_disp = self.depth_sess.run(None, {self.depth_in_name: d_inp})[0].squeeze()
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

            # --- Stage 2: Pure-NPU MPI Stereo Synthesis on AMD XDNA 2 NPU ---
            t1 = time.perf_counter()
            if frame_rgb.shape[0] != self.synth_h or frame_rgb.shape[1] != self.synth_w:
                synth_rgb = cv2.resize(
                    frame_rgb, (self.synth_w, self.synth_h), interpolation=cv2.INTER_AREA
                )
            else:
                synth_rgb = frame_rgb

            s_rgb_inp = np.ascontiguousarray(
                (synth_rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]
            )

            sbs_chw = self.stereo_sess.run(
                None,
                {
                    self.stereo_rgb_name: s_rgb_inp,
                    self.stereo_disp_name: self._last_mapped_disp,
                },
            )[0]
            self.synth_ms = (time.perf_counter() - t1) * 1000.0

            out_bgr = self._format_output_bgr(sbs_chw, self._last_mapped_disp[0, 0])
            with self._out_lock:
                self._latest_sbs_bgr = out_bgr

            frames += 1
            now = time.perf_counter()
            if now - t_stat >= 1.0:
                self.fps = frames / (now - t_stat)
                frames = 0
                t_stat = now
