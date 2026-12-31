"""Entry point for Live 3D NPU (100% Pure AMD XDNA & Intel AI Boost NPU on Windows 11).

Run without arguments to open the multi-language Windows Consumer GUI (with Alt+G & System Tray):
    python main.py

Start minimized directly to System Tray (used by Windows Startup):
    python main.py --minimized

Run directly via CLI:
    python main.py --cli --capture wgc_monitor --backend npu --output-monitor 2 --profile desktop
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# In a console=False consumer Windows GUI .exe, sys.stdout/sys.stderr are None unless piped.
# Redirecting None streams to persistent `live3d.log` captures all NPU probe & runtime diagnostics
# (and prevents third-party libraries from crashing on .write()).
def _init_gui_log_streams() -> None:
    if sys.stdout is not None and sys.stderr is not None:
        return
    # Skip opening the shared GUI log file inside internal worker subprocesses
    if any(
        fl in sys.argv[1:]
        for fl in ("--winml-ep-probe", "--npu-compile-probe", "--cursor-watchdog", "--restore-cursor")
    ):
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
        return
    log_stream = None
    try:
        from live3d.runtime_paths import get_app_data_dir

        log_dir = get_app_data_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "live3d.log"
        # Cap log file at ~1 MB by rotating on fresh GUI launch
        mode = "w" if (not log_path.exists() or log_path.stat().st_size > 1_000_000) else "a"
        log_stream = open(log_path, mode, encoding="utf-8", errors="replace", buffering=1)
        import datetime

        log_stream.write(f"\n=== Live 3D NPU session start {datetime.datetime.now().isoformat(timespec='seconds')} ===\n")
    except Exception:
        log_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log_stream
    if sys.stderr is None:
        sys.stderr = log_stream


_init_gui_log_streams()


def _handle_early_internal_flags() -> None:
    """Fast-path internal helper modes before importing GUI / heavy modules."""
    argv = sys.argv[1:]
    if not argv:
        return

    if "--winml-ep-probe" in argv:
        from live3d.npu_provider import run_winml_ep_probe_cli

        sys.exit(run_winml_ep_probe_cli())

    if "--npu-compile-probe" in argv:
        idx = argv.index("--npu-compile-probe")
        spec_path = argv[idx + 1] if idx + 1 < len(argv) else ""
        from live3d.npu_provider import run_npu_compile_probe_cli

        sys.exit(run_npu_compile_probe_cli(spec_path))

    if "--cursor-watchdog" in argv:
        idx = argv.index("--cursor-watchdog")
        pid = int(argv[idx + 1]) if idx + 1 < len(argv) else 0
        from live3d.win32_display import run_cursor_watchdog_cli

        sys.exit(run_cursor_watchdog_cli(pid))

    if "--restore-cursor" in argv:
        from live3d.win32_display import restore_system_cursors

        restore_system_cursors()
        sys.exit(0)

    if "--self-test" in argv:
        import traceback

        try:
            rc = _run_self_test()
        except Exception:
            traceback.print_exc()
            rc = 1
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(rc)


def _run_self_test() -> int:
    """Smoke-test bundled runtimes (i18n, ONNX Runtime, OpenVINO, CustomTkinter, ONNX models)."""
    from live3d.hotkeys import ACTION_SPECS, get_action_label
    from live3d.i18n import SUPPORTED_LANGUAGES, set_language, tr
    from live3d.runtime_paths import get_data_path, register_npu_dll_dirs

    register_npu_dll_dirs()
    print("[SelfTest] Verifying 7-language i18n catalog & 17 hotkey labels...")
    for code, name in SUPPORTED_LANGUAGES:
        resolved = set_language(code)
        title = tr("app_window_title")
        assert title and title != "app_window_title", f"Missing title for {code}"
        for act_id, _, _ in ACTION_SPECS:
            lbl = get_action_label(act_id)
            assert lbl and not lbl.startswith("act_"), f"Missing hotkey label {act_id} in {resolved}"
    print(f"[SelfTest] i18n OK ({len(SUPPORTED_LANGUAGES)} options, {len(ACTION_SPECS)} hotkeys).")

    import onnxruntime as ort

    print(
        f"[SelfTest] ONNX Runtime {ort.__version__} | Providers: {ort.get_available_providers()} | "
        f"register_ep={callable(getattr(ort, 'register_execution_provider_library', None))}"
    )

    if sys.platform == "win32":
        import winui3.microsoft.windows.ai.machinelearning as _winml  # noqa: F401
        from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import (  # noqa: F401
            initialize as _wasdk_init,
        )

        print("[SelfTest] Windows ML (winui3 / wasdk) bindings OK.")

    try:
        import openvino as ov

        core = ov.Core()
        print(f"[SelfTest] OpenVINO {ov.__version__} | Available devices: {core.available_devices}")
    except Exception as exc:
        print(f"[SelfTest] OpenVINO note: {exc}")

    import customtkinter as ctk  # noqa: F401

    print("[SelfTest] CustomTkinter OK.")

    midas_p = get_data_path("models/midas_small_224x384.onnx")
    midas_u8 = get_data_path("models/midas_small_224x384_u8s8.onnx")
    da2_p = get_data_path("models/da2_small_168x294.onnx")
    stereo_p = get_data_path("models/mpi_stereo_960x540_p13.onnx")
    print(f"[SelfTest] Pure-CNN MiDaS 224x384 exists={midas_p.exists()} (INT8 u8s8={midas_u8.exists()})")
    print(f"[SelfTest] ViT DA2 168x294 exists={da2_p.exists()} | Stereo ONNX exists={stereo_p.exists()}")
    if midas_p.exists() and stereo_p.exists():
        import numpy as np

        sess_d = ort.InferenceSession(str(midas_p), providers=["CPUExecutionProvider"])
        sess_s = ort.InferenceSession(str(stereo_p), providers=["CPUExecutionProvider"])
        out_d = sess_d.run(None, {"pixel_values": np.zeros((1, 3, 224, 384), dtype=np.float32)})[0]
        s_disp_shape = [int(x) for x in sess_s.get_inputs()[1].shape]
        out_s = sess_s.run(
            None,
            {
                "rgb": np.zeros((1, 3, 540, 960), dtype=np.float32),
                "disp_lo": np.full(s_disp_shape, 0.5, dtype=np.float32),
            },
        )[0]
        assert out_d.squeeze().shape == (224, 384), f"Unexpected MiDaS 224x384 shape: {out_d.shape}"
        assert out_s.shape == (1, 3, 540, 1920), f"Unexpected stereo shape: {out_s.shape}"
        print("[SelfTest] Bundled Pure-CNN MiDaS 224x384 + 13-Plane MPI Stereo ONNX end-to-end inference OK!")

    import time
    import numpy as np
    from live3d.npu_pipeline import FastZeroGPUStereoSynthesizer, _sanitize_osd_text

    assert _sanitize_osd_text("🖥️ Windows 3D 桌面") == "Windows 3D 桌面", "Emoji/VS16 sanitize failed"

    # Verify Direct-4K 32-bit BGRA Half-SBS single-pass CV_16SC2 remap (3840x2160x4 -> 3840x2160x4!)
    src_4k_bgra = np.zeros((2160, 3840, 4), dtype=np.uint8)
    src_4k_bgra[:, :, 3] = 255
    disp_224 = np.full((224, 384), 0.65, dtype=np.float32)
    fast_synth = FastZeroGPUStereoSynthesizer(2160, 1920, channels=4)
    fast_out = fast_synth.synthesize_bgr(src_4k_bgra, disp_224, output_mode="half_sbs")
    t_s0 = time.perf_counter()
    for _ in range(5):
        fast_out = fast_synth.synthesize_bgr(src_4k_bgra, disp_224, output_mode="half_sbs")
    avg_4k_ms = ((time.perf_counter() - t_s0) * 1000.0) / 5.0
    assert fast_out.shape == (2160, 3840, 4), f"Unexpected Direct-4K BGRA stereo shape: {fast_out.shape}"
    print(f"[SelfTest] Direct-4K BGRA (3840x2160x4) CV_16SC2 Stereo OK! (runner avg={avg_4k_ms:.1f} ms)")

    if sys.platform == "win32":
        from live3d.win32_display import Win32BorderlessPresenter, list_monitors

        mons = list_monitors()
        pres = Win32BorderlessPresenter(monitor=mons[0], windowed_preview=True)
        try:
            pres.present(fast_out)
            pres.poll_events()
        finally:
            pres.close()
        print("[SelfTest] Win32 64-bit GDI 32bpp SetDIBitsToDevice 4K presenter blit OK!")

        pres_ct = Win32BorderlessPresenter(monitor=mons[0], windowed_preview=False, click_through=True)
        try:
            pres_ct.present(fast_out)
            pres_ct.poll_events()
            ct_ok, ct_ex = pres_ct.verify_click_through_active()
            assert ct_ok, f"Click-through verification failed (ExStyle=0x{ct_ex:08X})"
            print(f"[SelfTest] Win32 Click-Through WindowFromPoint verified OK! (ExStyle=0x{ct_ex:08X})")
        finally:
            pres_ct.close()

    print("[SelfTest] ALL CHECKS PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Live 3D NPU — 100% Pure AMD XDNA & Intel AI Boost NPU (Zero GPU Compute)"
    )
    p.add_argument("--cli", action="store_true", help="Run headless CLI mode instead of GUI")
    p.add_argument("--minimized", action="store_true", help="Start GUI minimized in System Tray")
    p.add_argument(
        "--lang",
        choices=["auto", "zh_TW", "en", "ja", "ko", "zh_CN", "es", "de"],
        default=None,
        help="UI language code (default: auto-detect Windows language)",
    )
    p.add_argument(
        "--capture",
        choices=["wgc_monitor", "wgc_active", "wgc_window", "wgc", "dxgi"],
        default="wgc_monitor",
        help="Capture mode: wgc_monitor (Spatial 3D Desktop), wgc_active (Auto-Follow Active App), wgc_window, or dxgi",
    )
    p.add_argument("--window", type=str, default=None, help="Target window title query (for wgc_window)")
    p.add_argument("--capture-monitor", type=int, default=1, help="1-based source monitor index")
    p.add_argument("--output-monitor", type=int, default=1, help="1-based 3D output monitor (ZIMO M1 / Aura)")
    p.add_argument("--windowed", action="store_true", help="Show windowed preview instead of fullscreen")
    p.add_argument("--click-through", action="store_true", help="Experimental single-monitor click-through overlay")
    p.add_argument(
        "--backend",
        choices=["npu", "amd_npu", "intel_npu", "cpu"],
        default="npu",
        help="Inference backend: npu (Auto AMD/Intel NPU), amd_npu, intel_npu, or cpu",
    )
    p.add_argument("--profile", choices=["desktop", "cinema", "gaming"], default="desktop")
    p.add_argument("--depth-model", type=Path, default=Path("models/midas_small_224x384.onnx"))
    p.add_argument("--stereo-model", type=Path, default=Path("models/mpi_stereo_960x540_p13.onnx"))
    p.add_argument("--output-mode", choices=["half_sbs", "full_sbs", "anaglyph"], default="half_sbs")
    p.add_argument("--osd-mode", choices=["toast", "always", "off"], default="toast")
    p.add_argument("--fps", type=int, default=60)

    # Depth & Pop-out tuning
    p.add_argument("--strength", type=float, default=None, help="Override depth strength (0.0 .. 1.5)")
    p.add_argument("--no-auto-depth", action="store_true", help="Disable Auto-Depth adaptation")
    p.add_argument("--no-auto-conv", action="store_true", help="Disable Auto-Convergence")
    p.add_argument("--convergence", type=float, default=0.50, help="Manual convergence plane (0..1)")
    p.add_argument("--pop-out", type=float, default=None, help="Override pop-out distance (-0.35 .. +0.35)")
    p.add_argument("--max-pop-out", type=float, default=None, help="Override max pop-out cap (0.10 .. 0.50)")
    p.add_argument("--no-ui-text-guard", action="store_true", help="Disable desktop UI text flatness guard")
    p.add_argument("--no-edge-guard", action="store_true", help="Disable window-violation edge guard")
    p.add_argument("--no-subtitle-guard", action="store_true", help="Disable taskbar/subtitle plane lock")
    p.add_argument("--depth-stride", type=int, default=1, help="Run depth every N frames (1 or 2)")
    return p


def main() -> None:
    _handle_early_internal_flags()

    from live3d.hotkeys import merge_hotkeys
    from live3d.i18n import set_language
    from live3d.launcher import RunConfig, launch_gui, run_live_session
    from live3d.npu_pipeline import Live3DParams
    from live3d.runtime_paths import get_data_path, register_npu_dll_dirs
    from live3d.win32_system import SingleInstanceGuard, load_settings

    register_npu_dll_dirs()
    parser = build_parser()
    args = parser.parse_args()

    saved = load_settings()
    set_language(args.lang or saved.get("language", "auto"))

    if not args.cli and args.window is None:
        guard = SingleInstanceGuard()
        if not guard.try_acquire_primary():
            # Existing tray instance has been signaled to bring its window to foreground
            return
        try:
            launch_gui(start_minimized=args.minimized, instance_guard=guard)
        finally:
            guard.release()
        return

    cap_mode = "wgc_window" if (args.window and args.capture == "wgc_monitor") else args.capture
    params = Live3DParams(
        auto_depth=not args.no_auto_depth,
        auto_convergence=not args.no_auto_conv,
        convergence=args.convergence,
        window_violation_guard=not args.no_edge_guard,
        osd_mode=args.osd_mode,
        output_mode=args.output_mode,
        depth_stride=args.depth_stride,
    )
    params.apply_profile(args.profile)
    if args.strength is not None:
        params.strength = args.strength
    if args.pop_out is not None:
        params.pop_out_bias = args.pop_out
    if args.max_pop_out is not None:
        params.max_pop_out = args.max_pop_out
    if args.no_ui_text_guard:
        params.ui_text_protection = False
    if args.no_subtitle_guard:
        params.subtitle_guard = False

    cfg = RunConfig(
        capture_mode=cap_mode,
        window_name=args.window,
        capture_monitor=args.capture_monitor,
        output_monitor=args.output_monitor,
        windowed_preview=args.windowed,
        click_through=args.click_through,
        backend=args.backend,
        depth_model=get_data_path(str(args.depth_model)),
        stereo_model=get_data_path(str(args.stereo_model)),
        target_fps=args.fps,
        params=params,
        hotkeys=merge_hotkeys(saved.get("hotkeys")),
    )
    run_live_session(cfg)


if __name__ == "__main__":
    main()
