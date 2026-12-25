"""Entry point for Live 3D Aura (Pure AMD XDNA 2 NPU on Windows 11).

Run without arguments to open the Windows GUI launcher (with Alt+G global hotkey & Tray):
    python main.py

Start minimized directly to System Tray (used by Windows Startup):
    python main.py --minimized

Or run directly via CLI:
    python main.py --cli --window "YouTube" --output-monitor 2 --pop-out 0.14
"""
from __future__ import annotations

import argparse
from pathlib import Path

from live3d.hotkeys import merge_hotkeys
from live3d.launcher import RunConfig, launch_gui, run_live_session
from live3d.npu_pipeline import Live3DParams
from live3d.runtime_paths import get_data_path, register_ryzen_ai_dll_dirs
from live3d.win32_system import load_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Live 2D-to-3D — 100% AMD XDNA 2 NPU (Zero GPU Compute)"
    )
    p.add_argument("--cli", action="store_true", help="Run headless CLI mode instead of GUI")
    p.add_argument("--minimized", action="store_true", help="Start GUI minimized in Windows System Tray")
    p.add_argument("--capture", choices=["wgc", "dxgi"], default="wgc")
    p.add_argument("--window", type=str, default=None, help="Target window title (WGC)")
    p.add_argument("--capture-monitor", type=int, default=1, help="1-based source monitor index")
    p.add_argument("--output-monitor", type=int, default=1, help="1-based output monitor (ZIMO M1 / Aura)")
    p.add_argument("--windowed", action="store_true", help="Show windowed preview instead of fullscreen")
    p.add_argument("--click-through", action="store_true", help="Experimental mouse/key click-through overlay (default OFF)")
    p.add_argument("--backend", choices=["npu", "cpu"], default="npu")
    p.add_argument("--depth-model", type=Path, default=Path("models/da2_small_224x392.onnx"))
    p.add_argument("--stereo-model", type=Path, default=Path("models/mpi_stereo_960x540_p13.onnx"))
    p.add_argument("--output-mode", choices=["half_sbs", "full_sbs", "anaglyph"], default="half_sbs")
    p.add_argument("--fps", type=int, default=60)

    # Depth controls (Adjustable + Auto-Depth)
    p.add_argument("--strength", type=float, default=0.90, help="Depth strength scale (0.0 .. 1.5)")
    p.add_argument("--no-auto-depth", action="store_true", help="Disable Auto-Depth adaptation")

    # Pop-out & Auto-Convergence options
    p.add_argument("--no-auto-conv", action="store_true", help="Disable Auto-Convergence")
    p.add_argument("--convergence", type=float, default=0.50, help="Manual convergence plane (0..1)")
    p.add_argument(
        "--pop-out",
        type=float,
        default=0.14,
        help="Pop-out distance offset (-0.35 recessed .. +0.35 closer pop-out)",
    )
    p.add_argument(
        "--max-pop-out",
        type=float,
        default=0.50,
        help="Max foreground pop-out cap (0.10 .. 0.50)",
    )
    p.add_argument("--no-edge-guard", action="store_true", help="Disable window-violation edge guard")
    p.add_argument("--no-subtitle-guard", action="store_true", help="Disable bottom subtitle flattening")
    p.add_argument("--depth-stride", type=int, default=1, help="Run depth every N frames (1 or 2)")
    return p


def main() -> None:
    register_ryzen_ai_dll_dirs()
    parser = build_parser()
    args = parser.parse_args()

    if not args.cli and args.window is None:
        launch_gui(start_minimized=args.minimized)
        return

    saved = load_settings()
    cfg = RunConfig(
        capture_mode=args.capture,
        window_name=args.window,
        capture_monitor=args.capture_monitor,
        output_monitor=args.output_monitor,
        windowed_preview=args.windowed,
        click_through=args.click_through,
        backend=args.backend,
        depth_model=get_data_path(str(args.depth_model)),
        stereo_model=get_data_path(str(args.stereo_model)),
        target_fps=args.fps,
        params=Live3DParams(
            auto_depth=not args.no_auto_depth,
            strength=args.strength,
            auto_convergence=not args.no_auto_conv,
            convergence=args.convergence,
            pop_out_bias=args.pop_out,
            max_pop_out=args.max_pop_out,
            window_violation_guard=not args.no_edge_guard,
            subtitle_guard=not args.no_subtitle_guard,
            output_mode=args.output_mode,
            depth_stride=args.depth_stride,
        ),
        hotkeys=merge_hotkeys(saved.get("hotkeys")),
    )
    run_live_session(cfg)


if __name__ == "__main__":
    main()
