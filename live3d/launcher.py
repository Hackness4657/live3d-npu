"""Runner loop & Windows Tkinter GUI Launcher for Pure-NPU Live 2D-to-3D.

Features:
  - Fully customizable global hotkeys for ALL 14 actions (with interactive key recorder)
  - Default global Start / Exit toggle hotkey: `Alt + G` (ESC does NOT exit 3D)
  - Adjustable Depth + Auto-Depth
  - Adjustable Pop-out distance + Auto-Convergence + Max Pop-out cap + Edge Guard
  - Start with Windows (HKCU Run), Start Minimized to Tray, and Close to System Tray
  - Automatic persistence of settings & custom hotkeys to `settings.json`
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from live3d.capture import create_capture, wait_for_first_frame
from live3d.hotkeys import (
    ACTION_SPECS,
    DEFAULT_HOTKEYS,
    merge_hotkeys,
    tk_event_to_hotkey,
)
from live3d.npu_pipeline import Live3DParams, PureNPULive3DEngine
from live3d.win32_display import (
    GlobalHotkeyListener,
    MultiGlobalHotkeyListener,
    Win32BorderlessPresenter,
    list_monitors,
    list_visible_windows,
)
from live3d.win32_system import (
    SystemTrayController,
    is_startup_enabled,
    load_settings,
    save_settings,
    set_startup_enabled,
)


@dataclass
class RunConfig:
    capture_mode: str = "wgc"        # "wgc" | "dxgi"
    window_name: Optional[str] = None
    capture_monitor: int = 1         # 1-based monitor index
    capture_cursor: bool = False     # enable when capturing a 2nd monitor (e.g. GPD Win 5 -> ZIMO M1)
    output_monitor: int = 1          # 1-based monitor index (ZIMO M1 or XREAL Aura)
    windowed_preview: bool = False
    click_through: bool = False      # optional experimental click-through overlay (default OFF for stability)
    backend: str = "npu"             # "npu" (AMD XDNA 2) | "cpu"
    depth_model: Path = Path("models/da2_small_224x392.onnx")
    stereo_model: Path = Path("models/mpi_stereo_960x540_p13.onnx")
    target_fps: int = 60
    params: Live3DParams = field(default_factory=Live3DParams)
    hotkeys: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_HOTKEYS))


def run_live_session(
    cfg: RunConfig,
    stop_event: Optional[threading.Event] = None,
    register_toggle_hotkey: bool = True,
) -> None:
    """Start WGC capture + AMD XDNA 2 Pure-NPU 2D-to-3D engine + Win32 SBS display."""
    if not cfg.depth_model.exists():
        raise FileNotFoundError(
            f"找不到深度模型：{cfg.depth_model}\n"
            "請先執行 `python export_model.py --preset zimo_m1 --precompile` (或 `--preset balanced`) 匯出並編譯 NPU 模型。"
        )
    if not cfg.stereo_model.exists():
        raise FileNotFoundError(
            f"找不到 NPU 立體合成模型：{cfg.stereo_model}\n"
            "請先執行 `python export_model.py --preset zimo_m1 --precompile` (或 `--preset balanced`) 匯出並編譯 NPU 模型。"
        )

    hotkeys = merge_hotkeys(cfg.hotkeys)
    cfg.params.exit_hotkey_label = hotkeys.get("toggle_live") or "Tray"

    monitors = list_monitors()
    out_idx = max(1, min(cfg.output_monitor, len(monitors))) - 1
    out_mon = monitors[out_idx]
    print(f"[Display] Output Monitor: {out_mon.label} | ClickThrough={cfg.click_through}")

    engine = PureNPULive3DEngine(
        depth_model=cfg.depth_model,
        stereo_model=cfg.stereo_model,
        backend=cfg.backend,
        params=cfg.params,
    )

    cap = create_capture(
        mode=cfg.capture_mode,
        window_name=cfg.window_name,
        monitor_index=cfg.capture_monitor,
        target_fps=cfg.target_fps,
        cursor_capture=cfg.capture_cursor,
        draw_border=False,
    )

    print("[Capture] Waiting for first frame...")
    first = wait_for_first_frame(cap, timeout_sec=10.0)
    print(f"[Capture] Locked: {first.shape[1]}x{first.shape[0]} ({cfg.capture_mode.upper()})")
    engine.submit_frame(first)

    params = cfg.params
    local_stop = stop_event or threading.Event()

    def handle_action(action: str) -> None:
        if action == "toggle_live":
            local_stop.set()
            return
        if action == "depth_up":
            params.strength = round(min(1.50, params.strength + 0.05), 2)
        elif action == "depth_down":
            params.strength = round(max(0.00, params.strength - 0.05), 2)
        elif action == "toggle_auto_depth":
            params.auto_depth = not params.auto_depth
        elif action == "pop_out_closer":
            params.pop_out_bias = round(min(0.35, params.pop_out_bias + 0.03), 2)
        elif action == "pop_out_farther":
            params.pop_out_bias = round(max(-0.35, params.pop_out_bias - 0.03), 2)
        elif action == "max_pop_up":
            params.max_pop_out = round(min(0.50, params.max_pop_out + 0.04), 2)
        elif action == "max_pop_down":
            params.max_pop_out = round(max(0.10, params.max_pop_out - 0.04), 2)
        elif action == "toggle_auto_conv":
            params.auto_convergence = not params.auto_convergence
        elif action == "toggle_edge_guard":
            params.window_violation_guard = not params.window_violation_guard
        elif action == "toggle_subtitle_guard":
            params.subtitle_guard = not params.subtitle_guard
        elif action == "toggle_debug_depth":
            params.debug_depth = not params.debug_depth
        elif action == "toggle_osd":
            params.show_osd = not params.show_osd
        elif action == "reset_params":
            params.auto_depth = True
            params.strength = 0.90
            params.auto_convergence = True
            params.pop_out_bias = 0.14
            params.max_pop_out = 0.50
            params.window_violation_guard = True
        else:
            return

        print(
            f"[Tune] Depth({'AUTO' if params.auto_depth else 'MAN'}): "
            f"base={params.strength:.2f} eff={engine.active_depth_strength:.2f} | "
            f"PopOut={params.pop_out_bias:+.2f} (Cap={params.max_pop_out:.2f}) | "
            f"Conv({'AUTO' if params.auto_convergence else 'MAN'}): {engine.active_convergence:.2f}"
        )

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
    )

    frame_interval = 1.0 / max(1, cfg.target_fps)
    try:
        while not local_stop.is_set() and presenter.poll_events():
            t0 = time.perf_counter()
            engine.set_cursor_norm(presenter.get_cursor_norm())
            frame = cap.get_latest_frame()
            if frame is not None:
                engine.submit_frame(frame)

            out_bgr = engine.get_latest_output_bgr()
            if out_bgr is not None:
                presenter.present(out_bgr)

            dt = time.perf_counter() - t0
            if dt < frame_interval:
                time.sleep(frame_interval - dt)
    finally:
        hotkey_listener.stop()
        cap.stop()
        engine.stop()
        presenter.close()


def _discover_models(prefix: str) -> list[str]:
    models_dir = Path("models")
    if not models_dir.exists():
        return []
    return sorted(
        str(p)
        for p in models_dir.glob(f"{prefix}*.onnx")
        if not p.name.endswith("_ctx.onnx")
    )


def _open_hotkey_dialog(parent, current_hotkeys: Dict[str, str], on_saved) -> None:
    """Interactive Tkinter dialog allowing the user to record a custom hotkey for EVERY action."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    dlg = tk.Toplevel(parent)
    dlg.title("自訂所有動作熱鍵 (點擊按鈕後直接按下按鍵組合)")
    dlg.geometry("540x560")
    dlg.resizable(False, False)
    dlg.transient(parent)
    dlg.grab_set()

    draft = dict(current_hotkeys)
    recording_action: list[Optional[str]] = [None]
    btn_map: Dict[str, ttk.Button] = {}

    ttk.Label(
        dlg,
        text="點擊右側按鈕後，直接按下想要的組合鍵（建議使用 Alt / Ctrl / Shift 搭配按鍵，避免與遊戲衝突）。\n按 ESC 可取消該次錄製。",
        font=("Microsoft JhengHei UI", 9),
        foreground="#444444",
        wraplength=500,
    ).pack(padx=12, pady=(10, 6))

    list_frame = ttk.Frame(dlg)
    list_frame.pack(fill="both", expand=True, padx=12, pady=4)

    def refresh_labels():
        for act, _, _ in ACTION_SPECS:
            if recording_action[0] == act:
                btn_map[act].config(text="請按下組合鍵...")
            else:
                val = draft.get(act, "")
                btn_map[act].config(text=val if val else "（未設定）")

    def begin_record(action: str):
        recording_action[0] = action
        refresh_labels()
        dlg.focus_force()

    def clear_action(action: str):
        if recording_action[0] == action:
            recording_action[0] = None
        draft[action] = ""
        refresh_labels()

    for idx, (act, label, _default) in enumerate(ACTION_SPECS):
        row = ttk.Frame(list_frame)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=30).pack(side="left")
        b = ttk.Button(row, text="", width=16, command=lambda a=act: begin_record(a))
        b.pack(side="left", padx=4)
        btn_map[act] = b
        ttk.Button(row, text="清除", width=5, command=lambda a=act: clear_action(a)).pack(side="left")

    refresh_labels()

    def on_key_press(event):
        act = recording_action[0]
        if act is None:
            return
        if event.keysym == "Escape":
            recording_action[0] = None
            refresh_labels()
            return "break"

        hk = tk_event_to_hotkey(event)
        if hk is None:
            return "break"

        # Check conflict with other actions
        for other_act, other_label, _ in ACTION_SPECS:
            if other_act != act and draft.get(other_act, "").lower() == hk.lower():
                if not messagebox.askyesno(
                    "熱鍵衝突",
                    f"熱鍵 `{hk}` 目前已指派給「{other_label}」。\n要覆蓋並清除原動作的熱鍵嗎？",
                    parent=dlg,
                ):
                    recording_action[0] = None
                    refresh_labels()
                    return "break"
                draft[other_act] = ""

        draft[act] = hk
        recording_action[0] = None
        refresh_labels()
        return "break"

    dlg.bind("<KeyPress>", on_key_press)

    def reset_defaults():
        recording_action[0] = None
        draft.clear()
        draft.update(DEFAULT_HOTKEYS)
        refresh_labels()

    def save_and_close():
        if not draft.get("toggle_live"):
            messagebox.showwarning(
                "提醒",
                "「開始 / 離開 Live 3D」未設定熱鍵，請至少設定一組熱鍵（例如 Alt+G）以便隨時離開 3D。",
                parent=dlg,
            )
            return
        on_saved(dict(draft))
        dlg.destroy()

    footer = ttk.Frame(dlg)
    footer.pack(fill="x", padx=12, pady=10)
    ttk.Button(footer, text="恢復預設熱鍵", command=reset_defaults).pack(side="left")
    ttk.Button(footer, text="取消", command=dlg.destroy).pack(side="right", padx=4)
    ttk.Button(footer, text="儲存並套用", command=save_and_close).pack(side="right", padx=4)


def launch_gui(start_minimized: bool = False) -> None:
    """Launch modern CustomTkinter consumer GUI (falls back to classic Tkinter if unavailable)."""
    try:
        from live3d.gui_app import launch_modern_gui

        launch_modern_gui(start_minimized=start_minimized)
        return
    except ImportError:
        pass

    import tkinter as tk
    from tkinter import messagebox, ttk

    saved = load_settings()
    hotkeys: Dict[str, str] = merge_hotkeys(saved.get("hotkeys"))

    root = tk.Tk()
    root.title("Live 3D for XREAL Aura — Pure AMD XDNA 2 NPU")
    root.geometry("580x745")
    root.resizable(False, False)

    pad = {"padx": 12, "pady": 4}

    title_lbl = ttk.Label(
        root,
        text=f"Live 2D → 3D (純 AMD XDNA 2 NPU / 全域熱鍵 {hotkeys['toggle_live']})",
        font=("Microsoft JhengHei UI", 12, "bold"),
    )
    title_lbl.pack(pady=(10, 4))

    # --- 1. Capture Source ---
    f_cap = ttk.LabelFrame(root, text="1. 畫面擷取來源 (預設 WGC)")
    f_cap.pack(fill="x", **pad)

    cap_mode_var = tk.StringVar(value=saved.get("capture_mode", "wgc_window"))
    r_frame = ttk.Frame(f_cap)
    r_frame.pack(fill="x", padx=8, pady=3)
    ttk.Radiobutton(r_frame, text="WGC 指定視窗 (推薦)", variable=cap_mode_var, value="wgc_window").pack(side="left", padx=6)
    ttk.Radiobutton(r_frame, text="WGC 整個螢幕", variable=cap_mode_var, value="wgc_monitor").pack(side="left", padx=6)
    ttk.Radiobutton(r_frame, text="DXGI 整個螢幕", variable=cap_mode_var, value="dxgi").pack(side="left", padx=6)

    win_row = ttk.Frame(f_cap)
    win_row.pack(fill="x", padx=8, pady=3)
    ttk.Label(win_row, text="目標視窗：").pack(side="left")
    window_var = tk.StringVar(value=saved.get("window_name", ""))
    win_combo = ttk.Combobox(win_row, textvariable=window_var, width=40)
    win_combo.pack(side="left", padx=4)

    def refresh_windows():
        wins = list_visible_windows()
        win_combo["values"] = wins
        if wins and not window_var.get():
            window_var.set(wins[0])

    ttk.Button(win_row, text="重整", width=6, command=refresh_windows).pack(side="left")
    refresh_windows()

    monitors = list_monitors()
    mon_labels = [m.label for m in monitors]

    def _safe_mon(idx_1based: int) -> str:
        i = max(1, min(int(idx_1based), len(mon_labels))) - 1
        return mon_labels[i]

    mon_row = ttk.Frame(f_cap)
    mon_row.pack(fill="x", padx=8, pady=3)
    ttk.Label(mon_row, text="來源螢幕：").pack(side="left")
    cap_mon_var = tk.StringVar(value=_safe_mon(saved.get("capture_monitor", 1)))
    ttk.Combobox(mon_row, textvariable=cap_mon_var, values=mon_labels, state="readonly", width=32).pack(side="left", padx=4)
    cap_cursor_var = tk.BooleanVar(value=saved.get("capture_cursor", False))
    ttk.Checkbutton(mon_row, text="擷取來源游標 (雙螢幕推薦)", variable=cap_cursor_var).pack(side="left", padx=4)

    # --- 2. Output Display (ZIMO M1 / XREAL Aura) ---
    f_out = ttk.LabelFrame(root, text="2. 輸出顯示設定 (ZIMO M1 Half-SBS / XREAL Aura Full-SBS)")
    f_out.pack(fill="x", **pad)

    out_row = ttk.Frame(f_out)
    out_row.pack(fill="x", padx=8, pady=3)
    ttk.Label(out_row, text="輸出螢幕：").pack(side="left")
    default_out_idx = saved.get("output_monitor", len(monitors))
    out_mon_var = tk.StringVar(value=_safe_mon(default_out_idx))
    ttk.Combobox(out_row, textvariable=out_mon_var, values=mon_labels, state="readonly", width=44).pack(side="left", padx=4)

    fmt_row = ttk.Frame(f_out)
    fmt_row.pack(fill="x", padx=8, pady=3)
    ttk.Label(fmt_row, text="輸出格式：").pack(side="left")
    out_mode_var = tk.StringVar(value=saved.get("output_mode", "half_sbs"))
    ttk.Combobox(
        fmt_row,
        textvariable=out_mode_var,
        values=["half_sbs", "full_sbs", "anaglyph"],
        state="readonly",
        width=12,
    ).pack(side="left", padx=4)
    click_through_var = tk.BooleanVar(value=saved.get("click_through", False))
    ttk.Checkbutton(fmt_row, text="穿透覆蓋 (實驗性)", variable=click_through_var).pack(side="left", padx=6)
    windowed_var = tk.BooleanVar(value=saved.get("windowed_preview", False))
    ttk.Checkbutton(fmt_row, text="視窗預覽", variable=windowed_var).pack(side="left", padx=4)

    # --- 3. Depth & Pop-out & Auto-Convergence ---
    f_3d = ttk.LabelFrame(root, text="3. Depth 深度與 Pop-out 遠近 / 自動匯聚")
    f_3d.pack(fill="x", **pad)

    auto_depth_var = tk.BooleanVar(value=saved.get("auto_depth", True))
    auto_conv_var = tk.BooleanVar(value=saved.get("auto_convergence", True))
    edge_guard_var = tk.BooleanVar(value=saved.get("window_violation_guard", True))
    sub_guard_var = tk.BooleanVar(value=saved.get("subtitle_guard", True))

    chk_row1 = ttk.Frame(f_3d)
    chk_row1.pack(fill="x", padx=8, pady=2)
    ttk.Checkbutton(chk_row1, text="自動深度 (Auto-Depth)", variable=auto_depth_var).pack(side="left", padx=4)
    ttk.Checkbutton(chk_row1, text="自動匯聚 (Auto-Conv)", variable=auto_conv_var).pack(side="left", padx=4)

    chk_row2 = ttk.Frame(f_3d)
    chk_row2.pack(fill="x", padx=8, pady=2)
    ttk.Checkbutton(chk_row2, text="左右邊框衝突保護", variable=edge_guard_var).pack(side="left", padx=4)
    ttk.Checkbutton(chk_row2, text="字幕／HUD 平面鎖定", variable=sub_guard_var).pack(side="left", padx=4)

    def add_slider(parent, label, var, lo, hi, fmt="{:.2f}"):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=8, pady=2)
        ttk.Label(row, text=label, width=18).pack(side="left")
        val_lbl = ttk.Label(row, text=fmt.format(var.get()), width=6)
        val_lbl.pack(side="right")

        def _on_move(_):
            val_lbl.config(text=fmt.format(var.get()))

        ttk.Scale(row, from_=lo, to=hi, variable=var, command=_on_move).pack(fill="x", expand=True, padx=6)

    strength_var = tk.DoubleVar(value=saved.get("strength", 0.90))
    pop_out_var = tk.DoubleVar(value=saved.get("pop_out_bias", 0.14))
    max_pop_var = tk.DoubleVar(value=saved.get("max_pop_out", 0.50))

    add_slider(f_3d, "Depth 深度調整：", strength_var, 0.0, 1.50)
    add_slider(f_3d, "Pop-out 遠近：", pop_out_var, -0.35, 0.35, "{:+.2f}")
    add_slider(f_3d, "最大出屏上限：", max_pop_var, 0.10, 0.50)

    # --- 4. NPU Models ---
    f_npu = ttk.LabelFrame(root, text="4. AMD XDNA 2 NPU 模型設定")
    f_npu.pack(fill="x", **pad)

    depth_list = _discover_models("da2_small_") or ["models/da2_small_224x392.onnx"]
    stereo_list = _discover_models("mpi_stereo_") or ["models/mpi_stereo_960x540_p13.onnx"]

    d_row = ttk.Frame(f_npu)
    d_row.pack(fill="x", padx=8, pady=2)
    ttk.Label(d_row, text="深度模型：").pack(side="left")
    depth_var = tk.StringVar(value=saved.get("depth_model", depth_list[0]))
    ttk.Combobox(d_row, textvariable=depth_var, values=depth_list, width=44).pack(side="left", padx=4)

    s_row = ttk.Frame(f_npu)
    s_row.pack(fill="x", padx=8, pady=2)
    ttk.Label(s_row, text="立體合成：").pack(side="left")
    stereo_var = tk.StringVar(value=saved.get("stereo_model", stereo_list[0]))
    ttk.Combobox(s_row, textvariable=stereo_var, values=stereo_list, width=44).pack(side="left", padx=4)

    b_row = ttk.Frame(f_npu)
    b_row.pack(fill="x", padx=8, pady=2)
    ttk.Label(b_row, text="推論後端：").pack(side="left")
    backend_var = tk.StringVar(value=saved.get("backend", "npu"))
    ttk.Radiobutton(b_row, text="AMD XDNA 2 NPU (純 NPU)", variable=backend_var, value="npu").pack(side="left", padx=4)
    ttk.Radiobutton(b_row, text="CPU (測試用)", variable=backend_var, value="cpu").pack(side="left", padx=4)
    stride_var = tk.IntVar(value=saved.get("depth_stride", 1))
    ttk.Checkbutton(b_row, text="隔幀深度 (極速)", variable=stride_var, onvalue=2, offvalue=1).pack(side="right")

    # --- 5. Windows Startup & System Tray ---
    f_sys = ttk.LabelFrame(root, text="5. 系統常駐、啟動與熱鍵")
    f_sys.pack(fill="x", **pad)

    startup_var = tk.BooleanVar(value=is_startup_enabled())
    start_min_var = tk.BooleanVar(value=saved.get("start_minimized", True))
    close_tray_var = tk.BooleanVar(value=saved.get("close_to_tray", True))

    def on_startup_toggle():
        ok = set_startup_enabled(startup_var.get())
        if not ok and startup_var.get():
            startup_var.set(False)
            messagebox.showwarning("設定失敗", "無法寫入 Windows 開機啟動登錄檔。")
        persist_now()

    sys_row = ttk.Frame(f_sys)
    sys_row.pack(fill="x", padx=8, pady=4)
    ttk.Checkbutton(sys_row, text="隨 Windows 啟動", variable=startup_var, command=on_startup_toggle).pack(side="left", padx=6)
    ttk.Checkbutton(sys_row, text="啟動最小化至系統匣", variable=start_min_var).pack(side="left", padx=6)
    ttk.Checkbutton(sys_row, text="關閉視窗縮至系統匣", variable=close_tray_var).pack(side="left", padx=6)

    hotkey_hint_lbl = ttk.Label(
        root,
        text="",
        font=("Microsoft JhengHei UI", 8),
        foreground="#555555",
        wraplength=550,
        justify="center",
    )
    hotkey_hint_lbl.pack(pady=(3, 4))

    # --- Session State & Hotkey Management ---
    session_lock = threading.Lock()
    active_stop_event: list[Optional[threading.Event]] = [None]
    is_live = [False]
    toggle_listener_ref: list[Optional[GlobalHotkeyListener]] = [None]

    def persist_now() -> None:
        save_settings(
            {
                "capture_mode": cap_mode_var.get(),
                "window_name": window_var.get().strip(),
                "capture_monitor": mon_labels.index(cap_mon_var.get()) + 1,
                "capture_cursor": cap_cursor_var.get(),
                "output_monitor": mon_labels.index(out_mon_var.get()) + 1,
                "output_mode": out_mode_var.get(),
                "click_through": click_through_var.get(),
                "windowed_preview": windowed_var.get(),
                "auto_depth": auto_depth_var.get(),
                "strength": round(strength_var.get(), 2),
                "auto_convergence": auto_conv_var.get(),
                "pop_out_bias": round(pop_out_var.get(), 2),
                "max_pop_out": round(max_pop_var.get(), 2),
                "window_violation_guard": edge_guard_var.get(),
                "subtitle_guard": sub_guard_var.get(),
                "depth_model": depth_var.get(),
                "stereo_model": stereo_var.get(),
                "backend": backend_var.get(),
                "depth_stride": stride_var.get(),
                "start_minimized": start_min_var.get(),
                "close_to_tray": close_tray_var.get(),
                "hotkeys": dict(hotkeys),
            }
        )

    def stop_live() -> None:
        with session_lock:
            ev = active_stop_event[0]
            if ev is not None:
                ev.set()

    def start_live() -> None:
        with session_lock:
            if is_live[0]:
                return

        persist_now()
        mode_sel = cap_mode_var.get()
        cap_mode = "dxgi" if mode_sel == "dxgi" else "wgc"
        win_name = window_var.get().strip() if mode_sel == "wgc_window" else None
        if mode_sel == "wgc_window" and not win_name:
            root.deiconify()
            messagebox.showwarning("缺少目標視窗", "請選擇一個要轉 3D 的目標視窗，或改選擷取整個螢幕。")
            return

        cap_mon_idx = mon_labels.index(cap_mon_var.get()) + 1
        out_mon_idx = mon_labels.index(out_mon_var.get()) + 1

        cfg = RunConfig(
            capture_mode=cap_mode,
            window_name=win_name,
            capture_monitor=cap_mon_idx,
            capture_cursor=cap_cursor_var.get(),
            output_monitor=out_mon_idx,
            windowed_preview=windowed_var.get(),
            click_through=click_through_var.get(),
            backend=backend_var.get(),
            depth_model=Path(depth_var.get()),
            stereo_model=Path(stereo_var.get()),
            params=Live3DParams(
                auto_depth=auto_depth_var.get(),
                strength=round(strength_var.get(), 2),
                auto_convergence=auto_conv_var.get(),
                pop_out_bias=round(pop_out_var.get(), 2),
                max_pop_out=round(max_pop_var.get(), 2),
                window_violation_guard=edge_guard_var.get(),
                subtitle_guard=sub_guard_var.get(),
                output_mode=out_mode_var.get(),
                depth_stride=stride_var.get(),
            ),
            hotkeys=dict(hotkeys),
        )

        ev = threading.Event()
        with session_lock:
            is_live[0] = True
            active_stop_event[0] = ev

        tray.set_active(True)
        root.withdraw()

        def _runner():
            try:
                run_live_session(cfg, stop_event=ev, register_toggle_hotkey=False)
            except Exception as exc:
                root.after(0, lambda e=exc: (root.deiconify(), messagebox.showerror("執行錯誤", str(e))))
            finally:
                with session_lock:
                    is_live[0] = False
                    active_stop_event[0] = None
                tray.set_active(False)
                if not close_tray_var.get():
                    root.after(0, root.deiconify)

        threading.Thread(target=_runner, daemon=True).start()

    def toggle_live() -> None:
        if is_live[0]:
            stop_live()
        else:
            root.after(0, start_live)

    def bind_toggle_hotkey() -> None:
        if toggle_listener_ref[0] is not None:
            toggle_listener_ref[0].stop()
        hk = hotkeys.get("toggle_live", "Alt+G")
        listener = GlobalHotkeyListener(callback=toggle_live, hotkey=hk, hotkey_id=1)
        listener.start()
        toggle_listener_ref[0] = listener

    def refresh_hotkey_ui() -> None:
        tk_key = hotkeys.get("toggle_live") or "未設定"
        title_lbl.config(text=f"Live 2D → 3D (純 AMD XDNA 2 NPU / 全域熱鍵 {tk_key})")
        start_btn.config(text=f"啟動 Live 3D ({tk_key})")
        hotkey_hint_lbl.config(
            text=(
                f"開始／離開：{tk_key} | 深度：{hotkeys['depth_up']}/{hotkeys['depth_down']} "
                f"(自動 {hotkeys['toggle_auto_depth']}) | Pop-out：{hotkeys['pop_out_farther']}/{hotkeys['pop_out_closer']} "
                f"(自動匯聚 {hotkeys['toggle_auto_conv']})"
            )
        )
        tray.set_toggle_hotkey(tk_key)

    def open_hotkeys():
        def _apply(new_map: Dict[str, str]):
            hotkeys.clear()
            hotkeys.update(new_map)
            persist_now()
            bind_toggle_hotkey()
            refresh_hotkey_ui()

        _open_hotkey_dialog(root, hotkeys, _apply)

    def show_window() -> None:
        root.after(0, lambda: (root.deiconify(), root.lift(), root.focus_force()))

    def quit_app() -> None:
        persist_now()
        stop_live()
        if toggle_listener_ref[0] is not None:
            toggle_listener_ref[0].stop()
        tray.stop()
        root.after(0, root.destroy)

    def on_close_button() -> None:
        persist_now()
        if close_tray_var.get():
            root.withdraw()
        else:
            quit_app()

    btn_row = ttk.Frame(root)
    btn_row.pack(pady=6)
    start_btn = ttk.Button(btn_row, text="啟動 Live 3D", command=start_live)
    start_btn.pack(side="left", ipadx=14, ipady=5, padx=5)
    ttk.Button(btn_row, text="自訂全部熱鍵...", command=open_hotkeys).pack(side="left", ipadx=10, ipady=5, padx=5)
    ttk.Button(btn_row, text="縮至系統匣", command=on_close_button).pack(side="left", ipadx=8, ipady=5, padx=5)

    tray = SystemTrayController(
        on_toggle_live=toggle_live,
        on_show_window=show_window,
        on_quit=quit_app,
        is_running_fn=lambda: is_live[0],
        toggle_hotkey=hotkeys.get("toggle_live", "Alt+G"),
    )
    tray.start()
    bind_toggle_hotkey()
    refresh_hotkey_ui()

    root.protocol("WM_DELETE_WINDOW", on_close_button)

    if start_minimized or saved.get("start_minimized", False):
        root.withdraw()

    root.mainloop()
