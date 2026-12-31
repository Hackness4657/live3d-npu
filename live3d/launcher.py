"""120Hz Spatial 3D Session Runner & GUI Entry Point for Dual-Vendor Pure-NPU Live 3D.

Features:
  - Supports both AMD Ryzen AI (XDNA / XDNA 2) and Intel Core Ultra (Intel AI Boost) NPUs
  - Decoupled 120Hz presentation loop with Depth-Snapped 3D Spatial Cursor & Auto-Hiding Toast HUD
  - All 17 global hotkeys customizable by the user (default Start/Exit: `Alt + G`; `ESC` never exits)
  - Spatial 3D Desktop (`wgc_monitor`), Auto-Follow Active Window (`wgc_active`), Single Window (`wgc_window`), and DXGI
  - Crash-safe `SystemCursorCloak` management when single-monitor click-through cloak is opted in
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

from live3d.capture import create_capture, wait_for_first_frame
from live3d.hotkeys import DEFAULT_HOTKEYS, merge_hotkeys
from live3d.i18n import set_language, tr
from live3d.npu_pipeline import (
    PROFILE_ORDER,
    Live3DParams,
    PureNPULive3DEngine,
    get_profile_label,
)
from live3d.win32_display import (
    MultiGlobalHotkeyListener,
    SystemCursorCloak,
    Win32BorderlessPresenter,
    list_monitors,
)
from live3d.win32_system import load_settings


@dataclass
class RunConfig:
    capture_mode: str = "wgc_monitor"   # "wgc_monitor" | "wgc_active" | "wgc_window" | "dxgi"
    window_name: Optional[str] = None
    capture_monitor: int = 1            # 1-based monitor index
    capture_cursor: bool = False        # optional OS cursor capture in dual-screen mode
    output_monitor: int = 1             # 1-based monitor index (ZIMO M1 or XREAL Aura)
    windowed_preview: bool = False
    click_through: bool = False         # experimental single-screen click-through (default OFF)
    backend: str = "npu"                # "npu" (Auto AMD/Intel) | "amd_npu" | "intel_npu" | "cpu"
    depth_model: Path = Path("models/da2_small_140x252.onnx")
    stereo_model: Path = Path("models/mpi_stereo_960x540_p13.onnx")
    target_fps: int = 60
    params: Live3DParams = field(default_factory=Live3DParams)
    hotkeys: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_HOTKEYS))
    on_params_mutated: Optional[Callable[[], None]] = None


def run_live_session(
    cfg: RunConfig,
    stop_event: Optional[threading.Event] = None,
    register_toggle_hotkey: bool = True,
) -> None:
    """Start WGC Spatial Capture + Pure-NPU (AMD XDNA / Intel AI Boost) 3D Engine + Win32 Presenter."""
    if not cfg.depth_model.exists():
        raise FileNotFoundError(
            f"Depth ONNX model not found: {cfg.depth_model}\n"
            "Run `python export_model.py --bundle-installer-models` to generate ONNX models."
        )
    if not cfg.stereo_model.exists():
        raise FileNotFoundError(
            f"Stereo MPI ONNX model not found: {cfg.stereo_model}\n"
            "Run `python export_model.py --bundle-installer-models` to generate ONNX models."
        )

    hotkeys = merge_hotkeys(cfg.hotkeys)
    cfg.params.exit_hotkey_label = hotkeys.get("toggle_live") or "Tray"

    monitors = list_monitors()
    out_idx = max(1, min(cfg.output_monitor, len(monitors))) - 1
    out_mon = monitors[out_idx]
    print(
        f"[Display] Output Monitor: {out_mon.label} ({out_mon.width}x{out_mon.height}) | "
        f"ClickThrough={cfg.click_through}"
    )

    engine = PureNPULive3DEngine(
        depth_model=cfg.depth_model,
        stereo_model=cfg.stereo_model,
        backend=cfg.backend,
        params=cfg.params,
        output_width=out_mon.width,
        output_height=out_mon.height,
    )

    # Push WGC frames directly into engine on capture arrival (decoupled from Win32 presentation!)
    use_direct_push = cfg.capture_mode.lower().strip() != "dxgi"
    cap = create_capture(
        mode=cfg.capture_mode,
        window_name=cfg.window_name,
        monitor_index=cfg.capture_monitor,
        target_fps=cfg.target_fps,
        cursor_capture=cfg.capture_cursor,
        draw_border=False,
        on_frame=engine.submit_frame if use_direct_push else None,
    )

    print("[Capture] Waiting for first frame...")
    first = wait_for_first_frame(cap, timeout_sec=10.0)
    print(f"[Capture] Locked: {first.shape[1]}x{first.shape[0]}x{first.shape[2]} ({cfg.capture_mode.upper()})")
    engine.submit_frame(first)

    params = cfg.params
    local_stop = stop_event or threading.Event()
    cursor_cloak = SystemCursorCloak()

    params.click_through = bool(cfg.click_through)

    def _sync_cloak() -> None:
        if params.click_through and not cfg.windowed_preview and params.cursor_cloak:
            cursor_cloak.enable()
        else:
            cursor_cloak.disable()

    def handle_action(action: str) -> None:
        if action == "toggle_live":
            local_stop.set()
            return

        banner = ""
        if action == "cycle_profile":
            cur_idx = PROFILE_ORDER.index(params.scene_profile) if params.scene_profile in PROFILE_ORDER else 0
            nxt = PROFILE_ORDER[(cur_idx + 1) % len(PROFILE_ORDER)]
            lbl = params.apply_profile(nxt)
            banner = lbl
        elif action == "depth_up":
            params.strength = round(min(1.50, params.strength + 0.05), 2)
            banner = f"Depth {params.strength:.2f}"
        elif action == "depth_down":
            params.strength = round(max(0.00, params.strength - 0.05), 2)
            banner = f"Depth {params.strength:.2f}"
        elif action == "toggle_auto_depth":
            params.auto_depth = not params.auto_depth
            banner = f"Auto-Depth {'ON' if params.auto_depth else 'OFF'}"
        elif action == "pop_out_closer":
            params.pop_out_bias = round(min(0.35, params.pop_out_bias + 0.03), 2)
            banner = f"Pop-Out {params.pop_out_bias:+.2f}"
        elif action == "pop_out_farther":
            params.pop_out_bias = round(max(-0.35, params.pop_out_bias - 0.03), 2)
            banner = f"Pop-Out {params.pop_out_bias:+.2f}"
        elif action == "max_pop_up":
            params.max_pop_out = round(min(0.50, params.max_pop_out + 0.04), 2)
            banner = f"Cap {params.max_pop_out:.2f}"
        elif action == "max_pop_down":
            params.max_pop_out = round(max(0.10, params.max_pop_out - 0.04), 2)
            banner = f"Cap {params.max_pop_out:.2f}"
        elif action == "toggle_auto_conv":
            params.auto_convergence = not params.auto_convergence
            banner = f"Auto-Conv {'ON' if params.auto_convergence else 'OFF'}"
        elif action == "toggle_ui_text_guard":
            params.ui_text_protection = not params.ui_text_protection
            banner = f"UI Text Guard {'ON' if params.ui_text_protection else 'OFF'}"
        elif action == "toggle_edge_guard":
            params.window_violation_guard = not params.window_violation_guard
            banner = f"Edge Guard {'ON' if params.window_violation_guard else 'OFF'}"
        elif action == "toggle_subtitle_guard":
            params.subtitle_guard = not params.subtitle_guard
            banner = f"Taskbar/Sub Guard {'ON' if params.subtitle_guard else 'OFF'}"
        elif action == "toggle_cursor_cloak":
            params.cursor_cloak = not params.cursor_cloak
            _sync_cloak()
            banner = f"2D Cursor Cloak {'ON' if params.cursor_cloak else 'OFF'}"
        elif action == "toggle_debug_depth":
            params.debug_depth = not params.debug_depth
            banner = f"Depth Heatmap {'ON' if params.debug_depth else 'OFF'}"
        elif action == "toggle_osd":
            modes = ["toast", "always", "off"]
            cur_m = modes.index(params.osd_mode) if params.osd_mode in modes else 0
            params.osd_mode = modes[(cur_m + 1) % len(modes)]
            banner = f"HUD: {params.osd_mode.upper()}"
        elif action == "reset_params":
            params.apply_profile("desktop")
            params.auto_depth = True
            params.auto_convergence = True
            params.window_violation_guard = True
            banner = f"Reset -> {get_profile_label('desktop')}"
        else:
            return

        engine.notify_toast(banner, duration_sec=2.8)
        if cfg.on_params_mutated is not None:
            try:
                cfg.on_params_mutated()
            except Exception:
                pass

    session_bindings = {
        act: hk
        for act, hk in hotkeys.items()
        if hk and (register_toggle_hotkey or act != "toggle_live")
    }
    hotkey_listener = MultiGlobalHotkeyListener(
        bindings=session_bindings,
        on_action=handle_action,
        id_offset=10,
    )
    hotkey_listener.start()
    print(f"[Hotkey] Active global hotkeys ({len(session_bindings)} bound); Exit: {hotkeys['toggle_live']}")

    presenter = Win32BorderlessPresenter(
        monitor=out_mon,
        windowed_preview=cfg.windowed_preview,
        click_through=cfg.click_through,
        output_mode=params.output_mode,
    )

    _sync_cloak()

    # Event-driven ultra-low-latency presentation loop (0ms wait on new frames; 30Hz cursor-only idle cap)
    cursor_only_interval = 1.0 / 30.0
    last_frame_id: Optional[int] = None
    last_seq: int = -1
    last_cursor: Optional[tuple[float, float]] = None
    last_toast_vis: bool = False
    last_click_through: bool = bool(params.click_through)
    last_topmost_t: float = time.perf_counter()
    last_present_t: float = 0.0

    try:
        while not local_stop.is_set() and presenter.poll_events():
            t0 = time.perf_counter()

            cur_ct = bool(params.click_through)
            if cur_ct != last_click_through:
                presenter.set_click_through(cur_ct)
                _sync_cloak()
                last_click_through = cur_ct
                engine.notify_toast(
                    "Click-Through ON" if cur_ct else "Click-Through OFF",
                    duration_sec=2.4,
                )

            if not use_direct_push:
                frame = cap.get_latest_frame()
                if frame is not None and id(frame) != last_frame_id:
                    last_frame_id = id(frame)
                    engine.submit_frame(frame)

            cur_norm = presenter.get_cursor_norm_in_rect(cap.get_capture_rect())
            cur_seq = engine.frame_seq
            toast_vis = engine.is_toast_visible()

            new_video = cur_seq != last_seq
            cursor_or_toast = (not new_video) and (
                cur_norm != last_cursor or toast_vis != last_toast_vis
            ) and ((t0 - last_present_t) >= cursor_only_interval)

            if new_video or cursor_or_toast:
                out_img = engine.render_presentable_frame(source_cursor_norm=cur_norm)
                if out_img is not None:
                    tp0 = time.perf_counter()
                    presenter.present(out_img)
                    tp1 = time.perf_counter()
                    engine.report_presented_frame((tp1 - tp0) * 1000.0, is_new_video=new_video)
                    last_seq = cur_seq
                    last_cursor = cur_norm
                    last_toast_vis = toast_vis
                    last_present_t = tp1
            else:
                # Sleep until the stereo thread finishes the next 60fps frame (or 8ms max for message pump)
                engine.wait_for_new_frame(timeout_sec=0.008)

            if t0 - last_topmost_t >= 1.0:
                presenter.reassert_topmost()
                last_topmost_t = t0
    finally:
        cursor_cloak.disable()
        hotkey_listener.stop()
        cap.stop()
        engine.stop()
        presenter.close()


def launch_gui(start_minimized: bool = False, instance_guard=None) -> None:
    """Launch the modern multi-language CustomTkinter Consumer GUI."""
    saved = load_settings()
    set_language(saved.get("language", "auto"))

    from live3d.gui_app import launch_modern_gui

    launch_modern_gui(start_minimized=start_minimized, instance_guard=instance_guard)
