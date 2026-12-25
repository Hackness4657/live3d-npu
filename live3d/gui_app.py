"""Consumer-Grade Modern Windows 11 Dark GUI for Live 3D NPU (CustomTkinter).

Features:
  - Sleek dark-mode Windows 11 sidebar layout with 4 tabs:
      1. 顯示與來源  (One-click ZIMO M1 / XREAL Aura presets, WGC window picker, monitors)
      2. 3D 景深調校 (Live Depth + Auto-Depth, Pop-out distance + Auto-Convergence sliders)
      3. 熱鍵設定    (Interactive one-click recorder for all 14 global hotkeys)
      4. 系統與模型  (Start with Windows, Tray options, One-click NPU model build wizard)
  - Real-time parameter sync: moving sliders updates an active Live 3D session immediately!
  - Full system tray integration + global toggle hotkey (default Alt+G).
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from tkinter import messagebox
from typing import Dict, List, Optional

import customtkinter as ctk

from live3d.hotkeys import ACTION_SPECS, DEFAULT_HOTKEYS, merge_hotkeys, tk_event_to_hotkey
from live3d.npu_pipeline import Live3DParams
from live3d.runtime_paths import (
    get_app_data_dir,
    get_data_path,
    get_resource_path,
    register_ryzen_ai_dll_dirs,
)
from live3d.win32_display import (
    GlobalHotkeyListener,
    MonitorInfo,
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

# Design Palette (Consumer Dark Theme)
BG_APP = "#0F172A"
BG_SIDEBAR = "#111C33"
BG_CARD = "#1E293B"
ACCENT = "#0EA5E9"
ACCENT_HOVER = "#0284C7"
SUCCESS = "#10B981"
DANGER = "#EF4444"
DANGER_HOVER = "#DC2626"
TEXT_MUTED = "#94A3B8"
FONT_FAMILY = "Microsoft JhengHei UI"


def _discover_models(prefix: str) -> List[str]:
    found: List[str] = []
    seen: set[str] = set()
    for base in (get_app_data_dir() / "models", Path("models")):
        if not base.exists():
            continue
        for p in sorted(base.glob(f"{prefix}*.onnx")):
            if p.name.endswith("_ctx.onnx"):
                continue
            s = str(p)
            if p.name not in seen:
                seen.add(p.name)
                found.append(s)
    return found


def _model_status_text(path_str: str) -> tuple[str, str]:
    p = Path(path_str)
    if not p.exists():
        alt = get_data_path(path_str)
        if alt.exists():
            p = alt
    if not p.exists():
        return ("尚未建置", "#F59E0B")
    ctx = p.with_name(f"{p.stem}_ctx.onnx")
    if ctx.exists():
        return ("NPU 已預編譯 (秒開)", SUCCESS)
    return ("ONNX 就緒 (首次啟動編譯)", ACCENT)


class Live3DConsumerApp(ctk.CTk):
    """Main Consumer Desktop Application Window."""

    def __init__(self, start_minimized: bool = False) -> None:
        register_ryzen_ai_dll_dirs()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.saved = load_settings()
        self.hotkeys: Dict[str, str] = merge_hotkeys(self.saved.get("hotkeys"))

        self.title("Live 3D NPU — AMD XDNA 2 即時 2D 轉 3D")
        self.geometry("860x640")
        self.minsize(820, 600)
        self.configure(fg_color=BG_APP)

        # Apply branded .ico if present
        ico = get_resource_path("assets/app.ico")
        if ico.exists() and sys.platform == "win32":
            try:
                self.iconbitmap(str(ico))
            except Exception:
                pass

        # Runtime state
        self._session_lock = threading.Lock()
        self._stop_event: Optional[threading.Event] = None
        self._is_live = False
        self._toggle_listener: Optional[GlobalHotkeyListener] = None
        self._recording_action: Optional[str] = None
        self._hk_buttons: Dict[str, ctk.CTkButton] = {}

        # Live shared parameters object (sliders mutate this directly so changes apply live!)
        self.live_params = Live3DParams(
            auto_depth=self.saved.get("auto_depth", True),
            strength=float(self.saved.get("strength", 0.90)),
            auto_convergence=self.saved.get("auto_convergence", True),
            pop_out_bias=float(self.saved.get("pop_out_bias", 0.14)),
            max_pop_out=float(self.saved.get("max_pop_out", 0.50)),
            window_violation_guard=self.saved.get("window_violation_guard", True),
            subtitle_guard=self.saved.get("subtitle_guard", True),
            show_osd=self.saved.get("show_osd", True),
            stereo_cursor=self.saved.get("stereo_cursor", True),
            output_mode=self.saved.get("output_mode", "half_sbs"),
            depth_stride=int(self.saved.get("depth_stride", 1)),
        )

        self.monitors: List[MonitorInfo] = list_monitors()
        self.mon_labels: List[str] = [m.label for m in self.monitors]

        # Build UI
        self._init_vars()
        self._build_layout()
        self._show_tab("home")

        # System tray & global toggle hotkey
        self.tray = SystemTrayController(
            on_toggle_live=self.toggle_live,
            on_show_window=self.show_window,
            on_quit=self.quit_app,
            is_running_fn=lambda: self._is_live,
            toggle_hotkey=self.hotkeys.get("toggle_live", "Alt+G"),
        )
        self.tray.start()
        self._rebind_toggle_hotkey()
        self._refresh_cta_labels()

        self.protocol("WM_DELETE_WINDOW", self._on_close_button)
        self.bind("<KeyPress>", self._on_global_key_record)

        if start_minimized or self.saved.get("start_minimized", False):
            self.withdraw()

    # ================= Variables =================
    def _safe_mon(self, idx_1based: int) -> str:
        i = max(1, min(int(idx_1based), len(self.mon_labels))) - 1
        return self.mon_labels[i]

    def _init_vars(self) -> None:
        s = self.saved
        self.cap_mode_var = ctk.StringVar(value=s.get("capture_mode", "wgc_window"))
        self.window_var = ctk.StringVar(value=s.get("window_name", ""))
        self.cap_mon_var = ctk.StringVar(value=self._safe_mon(s.get("capture_monitor", 1)))
        self.out_mon_var = ctk.StringVar(value=self._safe_mon(s.get("output_monitor", len(self.monitors))))
        self.out_mode_var = ctk.StringVar(value=self.live_params.output_mode)

        self.cap_cursor_var = ctk.BooleanVar(value=s.get("capture_cursor", False))
        self.stereo_cursor_var = ctk.BooleanVar(value=self.live_params.stereo_cursor)
        self.click_through_var = ctk.BooleanVar(value=s.get("click_through", False))
        self.windowed_var = ctk.BooleanVar(value=s.get("windowed_preview", False))

        self.auto_depth_var = ctk.BooleanVar(value=self.live_params.auto_depth)
        self.strength_var = ctk.DoubleVar(value=self.live_params.strength)
        self.auto_conv_var = ctk.BooleanVar(value=self.live_params.auto_convergence)
        self.pop_out_var = ctk.DoubleVar(value=self.live_params.pop_out_bias)
        self.max_pop_var = ctk.DoubleVar(value=self.live_params.max_pop_out)
        self.edge_guard_var = ctk.BooleanVar(value=self.live_params.window_violation_guard)
        self.sub_guard_var = ctk.BooleanVar(value=self.live_params.subtitle_guard)
        self.osd_var = ctk.BooleanVar(value=self.live_params.show_osd)

        depth_default = str(get_app_data_dir() / "models" / "da2_small_224x392.onnx")
        stereo_default = str(get_app_data_dir() / "models" / "mpi_stereo_960x540_p13.onnx")
        d_list = _discover_models("da2_small_") or [depth_default]
        st_list = _discover_models("mpi_stereo_") or [stereo_default]

        self.depth_model_var = ctk.StringVar(value=s.get("depth_model", d_list[0]))
        self.stereo_model_var = ctk.StringVar(value=s.get("stereo_model", st_list[0]))
        self.backend_var = ctk.StringVar(value=s.get("backend", "npu"))
        self.stride_var = ctk.BooleanVar(value=(self.live_params.depth_stride == 2))

        self.startup_var = ctk.BooleanVar(value=is_startup_enabled())
        self.start_min_var = ctk.BooleanVar(value=s.get("start_minimized", True))
        self.close_tray_var = ctk.BooleanVar(value=s.get("close_to_tray", True))

    # ================= Layout =================
    def _build_layout(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- Sidebar ---
        sidebar = ctk.CTkFrame(self, width=220, corner_radius=0, fg_color=BG_SIDEBAR)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="Live 3D NPU",
            font=(FONT_FAMILY, 22, "bold"),
            text_color="#F8FAFC",
        ).pack(padx=20, pady=(24, 2), anchor="w")

        ctk.CTkLabel(
            sidebar,
            text="AMD XDNA 2 純 NPU 引擎",
            font=(FONT_FAMILY, 11),
            text_color=ACCENT,
        ).pack(padx=20, pady=(0, 14), anchor="w")

        # Live status pill
        self.status_badge = ctk.CTkLabel(
            sidebar,
            text="● 待命中 (0% GPU)",
            font=(FONT_FAMILY, 12, "bold"),
            fg_color="#1E293B",
            text_color=TEXT_MUTED,
            corner_radius=12,
            height=30,
        )
        self.status_badge.pack(fill="x", padx=18, pady=(0, 16))

        # Navigation buttons
        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("home", "📺  顯示與擷取"),
            ("tuning", "🎚️  3D 景深與匯聚"),
            ("hotkeys", "⌨️  自訂全部熱鍵"),
            ("system", "⚙️  系統與 NPU 模型"),
        ]
        for key, text in nav_items:
            btn = ctk.CTkButton(
                sidebar,
                text=text,
                anchor="w",
                height=40,
                corner_radius=10,
                font=(FONT_FAMILY, 13, "bold"),
                fg_color="transparent",
                hover_color="#1E293B",
                command=lambda k=key: self._show_tab(k),
            )
            btn.pack(fill="x", padx=14, pady=3)
            self._nav_buttons[key] = btn

        # Bottom CTA area
        spacer = ctk.CTkFrame(sidebar, fg_color="transparent")
        spacer.pack(fill="both", expand=True)

        self.cta_btn = ctk.CTkButton(
            sidebar,
            text="啟動 Live 3D (Alt+G)",
            height=46,
            corner_radius=12,
            font=(FONT_FAMILY, 14, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self.toggle_live,
        )
        self.cta_btn.pack(fill="x", padx=16, pady=(6, 8))

        ctk.CTkButton(
            sidebar,
            text="縮小至系統匣",
            height=32,
            corner_radius=8,
            font=(FONT_FAMILY, 11),
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=TEXT_MUTED,
            command=self._on_close_button,
        ).pack(fill="x", padx=16, pady=(0, 18))

        # --- Content Container ---
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=20, pady=18)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._tabs: Dict[str, ctk.CTkScrollableFrame] = {}
        for key in ("home", "tuning", "hotkeys", "system"):
            frame = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
            frame.grid(row=0, column=0, sticky="nsew")
            frame.grid_columnconfigure(0, weight=1)
            self._tabs[key] = frame

        self._build_home_tab(self._tabs["home"])
        self._build_tuning_tab(self._tabs["tuning"])
        self._build_hotkeys_tab(self._tabs["hotkeys"])
        self._build_system_tab(self._tabs["system"])

    def _card(self, parent, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=14)
        card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            card,
            text=title,
            font=(FONT_FAMILY, 14, "bold"),
            text_color="#F1F5F9",
        ).pack(anchor="w", padx=16, pady=(12, 6))
        return card

    def _show_tab(self, name: str) -> None:
        self._recording_action = None
        self._refresh_hotkey_buttons()
        for k, frame in self._tabs.items():
            if k == name:
                frame.tkraise()
                self._nav_buttons[k].configure(fg_color="#1E293B", text_color="#FFFFFF")
            else:
                self._nav_buttons[k].configure(fg_color="transparent", text_color=TEXT_MUTED)
        if name == "system":
            self._refresh_model_status()

    # ================= Tab 1: Home (Device & Capture) =================
    def _build_home_tab(self, parent) -> None:
        # Quick Device Presets
        c_dev = self._card(parent, "快速裝置預設（一鍵切換輸出格式與比例）")
        preset_row = ctk.CTkFrame(c_dev, fg_color="transparent")
        preset_row.pack(fill="x", padx=14, pady=(2, 14))

        ctk.CTkButton(
            preset_row,
            text="ZONDISION ZIMO M1\n27\" 4K 裸眼 (Half-SBS 16:9)",
            height=54,
            corner_radius=10,
            font=(FONT_FAMILY, 12, "bold"),
            fg_color="#0369A1",
            hover_color="#0284C7",
            command=lambda: self._apply_device_preset("zimo_m1"),
        ).pack(side="left", fill="x", expand=True, padx=4)

        ctk.CTkButton(
            preset_row,
            text="XREAL Aura\nUSB4 直連 (Full-SBS 16:10)",
            height=54,
            corner_radius=10,
            font=(FONT_FAMILY, 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: self._apply_device_preset("aura"),
        ).pack(side="left", fill="x", expand=True, padx=4)

        ctk.CTkButton(
            preset_row,
            text="紅藍 3D 預覽\n免 3D 裝置快速測試",
            height=54,
            corner_radius=10,
            font=(FONT_FAMILY, 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: self._apply_device_preset("anaglyph"),
        ).pack(side="left", fill="x", expand=True, padx=4)

        # Capture Card
        c_cap = self._card(parent, "畫面擷取來源（預設 WGC）")

        mode_seg = ctk.CTkSegmentedButton(
            c_cap,
            values=["WGC 指定視窗", "WGC 整個螢幕", "DXGI 整個螢幕"],
            font=(FONT_FAMILY, 12, "bold"),
            command=self._on_cap_mode_seg,
        )
        mode_map_rev = {
            "wgc_window": "WGC 指定視窗",
            "wgc_monitor": "WGC 整個螢幕",
            "dxgi": "DXGI 整個螢幕",
        }
        mode_seg.set(mode_map_rev.get(self.cap_mode_var.get(), "WGC 指定視窗"))
        mode_seg.pack(fill="x", padx=16, pady=(2, 10))

        # Target Window Picker
        win_row = ctk.CTkFrame(c_cap, fg_color="transparent")
        win_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(win_row, text="目標視窗", width=74, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        self.win_combo = ctk.CTkComboBox(
            win_row, variable=self.window_var, values=[""], font=(FONT_FAMILY, 12)
        )
        self.win_combo.pack(side="left", fill="x", expand=True, padx=(4, 8))
        ctk.CTkButton(
            win_row, text="重整", width=66, font=(FONT_FAMILY, 12), command=self._refresh_windows
        ).pack(side="left")
        self._refresh_windows()

        # Source Monitor Picker
        smon_row = ctk.CTkFrame(c_cap, fg_color="transparent")
        smon_row.pack(fill="x", padx=16, pady=(4, 14))
        ctk.CTkLabel(smon_row, text="來源螢幕", width=74, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkComboBox(
            smon_row,
            variable=self.cap_mon_var,
            values=self.mon_labels,
            state="readonly",
            font=(FONT_FAMILY, 12),
        ).pack(side="left", fill="x", expand=True, padx=4)

        # Output Display Card
        c_out = self._card(parent, "3D 輸出顯示與游標防重影")

        omon_row = ctk.CTkFrame(c_out, fg_color="transparent")
        omon_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(omon_row, text="輸出螢幕", width=74, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkComboBox(
            omon_row,
            variable=self.out_mon_var,
            values=self.mon_labels,
            state="readonly",
            font=(FONT_FAMILY, 12),
        ).pack(side="left", fill="x", expand=True, padx=4)

        fmt_row = ctk.CTkFrame(c_out, fg_color="transparent")
        fmt_row.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(fmt_row, text="立體格式", width=74, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkOptionMenu(
            fmt_row,
            variable=self.out_mode_var,
            values=["half_sbs", "full_sbs", "anaglyph"],
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(side="left", padx=4)
        ctk.CTkSwitch(
            fmt_row, text="視窗預覽模式", variable=self.windowed_var, font=(FONT_FAMILY, 12)
        ).pack(side="right", padx=6)

        sw_row = ctk.CTkFrame(c_out, fg_color="transparent")
        sw_row.pack(fill="x", padx=16, pady=(6, 14))
        ctk.CTkSwitch(
            sw_row,
            text="雙眼立體游標 (防 ZIMO M1 雙游標)",
            variable=self.stereo_cursor_var,
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", pady=3)
        ctk.CTkSwitch(
            sw_row,
            text="擷取來源游標 (雙螢幕：掌機螢幕→ZIMO M1 推薦)",
            variable=self.cap_cursor_var,
            font=(FONT_FAMILY, 12),
        ).pack(anchor="w", pady=3)
        ctk.CTkSwitch(
            sw_row,
            text="穿透覆蓋 Click-Through (實驗性，預設關閉)",
            variable=self.click_through_var,
            font=(FONT_FAMILY, 12),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=3)

    def _on_cap_mode_seg(self, value: str) -> None:
        m = {
            "WGC 指定視窗": "wgc_window",
            "WGC 整個螢幕": "wgc_monitor",
            "DXGI 整個螢幕": "dxgi",
        }
        self.cap_mode_var.set(m.get(value, "wgc_window"))

    def _refresh_windows(self) -> None:
        wins = list_visible_windows()
        self.win_combo.configure(values=wins or [""])
        if wins and not self.window_var.get():
            self.window_var.set(wins[0])

    def _apply_device_preset(self, preset: str) -> None:
        models_dir = get_app_data_dir() / "models"
        if preset == "zimo_m1":
            self.out_mode_var.set("half_sbs")
            self.windowed_var.set(False)
            self.click_through_var.set(False)
            self.stereo_cursor_var.set(True)
            self.depth_model_var.set(str(models_dir / "da2_small_224x392.onnx"))
            self.stereo_model_var.set(str(models_dir / "mpi_stereo_960x540_p13.onnx"))
            # Auto-select 4K monitor if connected
            for lbl in self.mon_labels:
                if "3840x2160" in lbl:
                    self.out_mon_var.set(lbl)
                    break
        elif preset == "aura":
            self.out_mode_var.set("full_sbs")
            self.windowed_var.set(False)
            self.click_through_var.set(False)
            self.depth_model_var.set(str(models_dir / "da2_small_224x364.onnx"))
            self.stereo_model_var.set(str(models_dir / "mpi_stereo_960x600_p13.onnx"))
            for lbl in self.mon_labels:
                if "3840x1200" in lbl or "3840x1080" in lbl:
                    self.out_mon_var.set(lbl)
                    break
        elif preset == "anaglyph":
            self.out_mode_var.set("anaglyph")
            self.windowed_var.set(True)

        self._sync_live_params()
        self._persist_settings()
        self._refresh_model_status()

    # ================= Tab 2: 3D Tuning (Depth & Pop-out) =================
    def _build_tuning_tab(self, parent) -> None:
        c_depth = self._card(parent, "Depth 深度控制（自動深度 ＋ 手動微調）")
        ctk.CTkSwitch(
            c_depth,
            text="啟用自動深度 (Auto-Depth：依場景景深與運鏡速度自動平衡)",
            variable=self.auto_depth_var,
            font=(FONT_FAMILY, 12, "bold"),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(4, 8))
        self._add_slider(c_depth, "Depth 深度強度", self.strength_var, 0.0, 1.50, "{:.2f}")

        c_pop = self._card(parent, "Pop-out 遠近與自動匯聚（Auto-Convergence）")
        ctk.CTkSwitch(
            c_pop,
            text="啟用自動匯聚 (Auto-Convergence：自動鎖定畫面視覺焦點)",
            variable=self.auto_conv_var,
            font=(FONT_FAMILY, 12, "bold"),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(4, 8))
        self._add_slider(
            c_pop, "Pop-out 遠近 (-退遠 / +浮出)", self.pop_out_var, -0.35, 0.35, "{:+.2f}"
        )
        self._add_slider(c_pop, "最大出屏安全上限 (Cap)", self.max_pop_var, 0.10, 0.50, "{:.2f}")

        c_comf = self._card(parent, "觀影舒適度與保護")
        ctk.CTkSwitch(
            c_comf,
            text="左右邊框衝突保護 (Window Violation Guard)",
            variable=self.edge_guard_var,
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_comf,
            text="底部字幕／遊戲 HUD 平面鎖定",
            variable=self.sub_guard_var,
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_comf,
            text="顯示頂部 NPU 狀態列 (HUD)",
            variable=self.osd_var,
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(4, 12))

        ctk.CTkButton(
            c_comf,
            text="重設為舒適預設值",
            fg_color="#334155",
            hover_color="#475569",
            font=(FONT_FAMILY, 12),
            command=self._reset_3d_defaults,
        ).pack(anchor="e", padx=16, pady=(0, 12))

    def _add_slider(self, parent, label: str, var: ctk.DoubleVar, lo: float, hi: float, fmt: str) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(2, 10))
        top = ctk.CTkFrame(row, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, font=(FONT_FAMILY, 12)).pack(side="left")
        val_lbl = ctk.CTkLabel(top, text=fmt.format(var.get()), font=(FONT_FAMILY, 12, "bold"), text_color=ACCENT)
        val_lbl.pack(side="right")

        def _changed(v: float):
            val_lbl.configure(text=fmt.format(float(v)))
            self._sync_live_params()

        ctk.CTkSlider(row, from_=lo, to=hi, variable=var, command=_changed).pack(fill="x", pady=(4, 0))

    def _sync_live_params(self, *_args) -> None:
        p = self.live_params
        p.auto_depth = bool(self.auto_depth_var.get())
        p.strength = round(float(self.strength_var.get()), 2)
        p.auto_convergence = bool(self.auto_conv_var.get())
        p.pop_out_bias = round(float(self.pop_out_var.get()), 2)
        p.max_pop_out = round(float(self.max_pop_var.get()), 2)
        p.window_violation_guard = bool(self.edge_guard_var.get())
        p.subtitle_guard = bool(self.sub_guard_var.get())
        p.show_osd = bool(self.osd_var.get())
        p.stereo_cursor = bool(self.stereo_cursor_var.get())
        p.output_mode = self.out_mode_var.get()
        p.depth_stride = 2 if self.stride_var.get() else 1

    def _reset_3d_defaults(self) -> None:
        self.auto_depth_var.set(True)
        self.strength_var.set(0.90)
        self.auto_conv_var.set(True)
        self.pop_out_var.set(0.14)
        self.max_pop_var.set(0.50)
        self.edge_guard_var.set(True)
        self.sub_guard_var.set(True)
        self._sync_live_params()

    # ================= Tab 3: Customizable Hotkeys =================
    def _build_hotkeys_tab(self, parent) -> None:
        card = self._card(parent, "全域熱鍵設定（點擊按鍵後直接按下想要的組合鍵）")
        ctk.CTkLabel(
            card,
            text="全部 14 個動作皆支援自訂全域熱鍵；建議搭配 Alt / Ctrl / Shift 避免與遊戲按鍵衝突（按 ESC 取消該次錄製）。",
            font=(FONT_FAMILY, 11),
            text_color=TEXT_MUTED,
            wraplength=540,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 10))

        for act, label, _default in ACTION_SPECS:
            row = ctk.CTkFrame(card, fg_color="#0F172A", corner_radius=8)
            row.pack(fill="x", padx=14, pady=3)
            ctk.CTkLabel(row, text=label, font=(FONT_FAMILY, 12), anchor="w").pack(
                side="left", padx=12, pady=7, fill="x", expand=True
            )
            btn = ctk.CTkButton(
                row,
                text="",
                width=124,
                height=28,
                corner_radius=7,
                font=(FONT_FAMILY, 12, "bold"),
                fg_color="#1E293B",
                hover_color="#334155",
                command=lambda a=act: self._begin_record_hotkey(a),
            )
            btn.pack(side="left", padx=4, pady=5)
            self._hk_buttons[act] = btn

            ctk.CTkButton(
                row,
                text="清除",
                width=48,
                height=28,
                corner_radius=7,
                font=(FONT_FAMILY, 11),
                fg_color="#334155",
                hover_color="#475569",
                command=lambda a=act: self._clear_hotkey(a),
            ).pack(side="left", padx=(2, 8), pady=5)

        ctk.CTkButton(
            card,
            text="全部恢復預設熱鍵 (開始／離開：Alt+G)",
            fg_color="#334155",
            hover_color="#475569",
            font=(FONT_FAMILY, 12),
            command=self._reset_hotkeys,
        ).pack(anchor="e", padx=14, pady=12)

        self._refresh_hotkey_buttons()

    def _refresh_hotkey_buttons(self) -> None:
        for act, _, _ in ACTION_SPECS:
            btn = self._hk_buttons.get(act)
            if not btn:
                continue
            if self._recording_action == act:
                btn.configure(text="請按下組合鍵...", fg_color=ACCENT)
            else:
                val = self.hotkeys.get(act, "")
                btn.configure(text=val if val else "（未設定）", fg_color="#1E293B")

    def _begin_record_hotkey(self, action: str) -> None:
        self._recording_action = action
        self._refresh_hotkey_buttons()
        self.focus_force()

    def _clear_hotkey(self, action: str) -> None:
        if action == "toggle_live":
            messagebox.showwarning("提醒", "「開始 / 離開 Live 3D」不可清空，請至少保留一組熱鍵。")
            return
        self._recording_action = None
        self.hotkeys[action] = ""
        self._persist_settings()
        self._refresh_hotkey_buttons()

    def _reset_hotkeys(self) -> None:
        self._recording_action = None
        self.hotkeys.clear()
        self.hotkeys.update(DEFAULT_HOTKEYS)
        self._persist_settings()
        self._rebind_toggle_hotkey()
        self._refresh_hotkey_buttons()
        self._refresh_cta_labels()

    def _on_global_key_record(self, event) -> Optional[str]:
        act = self._recording_action
        if act is None:
            return None
        if event.keysym == "Escape":
            self._recording_action = None
            self._refresh_hotkey_buttons()
            return "break"

        hk = tk_event_to_hotkey(event)
        if hk is None:
            return "break"

        for other_act, other_label, _ in ACTION_SPECS:
            if other_act != act and self.hotkeys.get(other_act, "").lower() == hk.lower():
                if not messagebox.askyesno(
                    "熱鍵衝突",
                    f"熱鍵 `{hk}` 已指派給「{other_label}」。\n要覆蓋並清除原動作的熱鍵嗎？",
                ):
                    self._recording_action = None
                    self._refresh_hotkey_buttons()
                    return "break"
                self.hotkeys[other_act] = ""

        self.hotkeys[act] = hk
        self._recording_action = None
        self._persist_settings()
        if act == "toggle_live":
            self._rebind_toggle_hotkey()
            self._refresh_cta_labels()
        self._refresh_hotkey_buttons()
        return "break"

    # ================= Tab 4: System & NPU Model Setup =================
    def _build_system_tab(self, parent) -> None:
        c_sys = self._card(parent, "Windows 系統常駐與啟動")
        ctk.CTkSwitch(
            c_sys,
            text="隨 Windows 開機自動啟動 (HKCU Run，免管理員權限)",
            variable=self.startup_var,
            font=(FONT_FAMILY, 12),
            command=self._on_startup_toggle,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_sys,
            text="啟動時自動最小化至系統匣 (背景等待熱鍵喚醒)",
            variable=self.start_min_var,
            font=(FONT_FAMILY, 12),
            command=self._persist_settings,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_sys,
            text="關閉視窗時縮小至系統匣 (由系統匣右鍵可完整結束)",
            variable=self.close_tray_var,
            font=(FONT_FAMILY, 12),
            command=self._persist_settings,
        ).pack(anchor="w", padx=16, pady=(4, 14))

        c_npu = self._card(parent, "AMD XDNA 2 NPU 模型與一鍵初始化")

        b_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        b_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(b_row, text="推論引擎：", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkRadioButton(
            b_row, text="AMD XDNA 2 NPU (純 NPU)", variable=self.backend_var, value="npu", font=(FONT_FAMILY, 12)
        ).pack(side="left", padx=8)
        ctk.CTkRadioButton(
            b_row, text="CPU (測試)", variable=self.backend_var, value="cpu", font=(FONT_FAMILY, 12)
        ).pack(side="left", padx=8)
        ctk.CTkSwitch(
            b_row,
            text="隔幀深度 (極速)",
            variable=self.stride_var,
            font=(FONT_FAMILY, 12),
            command=self._sync_live_params,
        ).pack(side="right")

        # Model Status Rows
        self.depth_status_lbl = ctk.CTkLabel(c_npu, text="", font=(FONT_FAMILY, 11, "bold"))
        self.stereo_status_lbl = ctk.CTkLabel(c_npu, text="", font=(FONT_FAMILY, 11, "bold"))

        d_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        d_row.pack(fill="x", padx=16, pady=3)
        ctk.CTkLabel(d_row, text="深度模型", width=70, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkEntry(d_row, textvariable=self.depth_model_var, font=(FONT_FAMILY, 11)).pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.depth_status_lbl.pack(in_=d_row, side="right")

        s_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        s_row.pack(fill="x", padx=16, pady=3)
        ctk.CTkLabel(s_row, text="立體合成", width=70, anchor="w", font=(FONT_FAMILY, 12)).pack(side="left")
        ctk.CTkEntry(s_row, textvariable=self.stereo_model_var, font=(FONT_FAMILY, 11)).pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.stereo_status_lbl.pack(in_=s_row, side="right")

        # One-click Model Setup buttons
        wiz_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        wiz_row.pack(fill="x", padx=16, pady=(10, 6))
        self.btn_build_zimo = ctk.CTkButton(
            wiz_row,
            text="一鍵匯出＋編譯 ZIMO M1 模型",
            height=36,
            font=(FONT_FAMILY, 12, "bold"),
            command=lambda: self._run_model_builder("zimo_m1"),
        )
        self.btn_build_zimo.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_build_aura = ctk.CTkButton(
            wiz_row,
            text="一鍵匯出＋編譯 XREAL Aura 模型",
            height=36,
            font=(FONT_FAMILY, 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: self._run_model_builder("balanced"),
        )
        self.btn_build_aura.pack(side="left", fill="x", expand=True, padx=(6, 0))

        self.build_log = ctk.CTkLabel(
            c_npu,
            text=f"資料目錄：{get_app_data_dir()}",
            font=(FONT_FAMILY, 11),
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self.build_log.pack(fill="x", padx=16, pady=(4, 6))

        ctk.CTkButton(
            c_npu,
            text="開啟資料與 NPU 報告資料夾",
            height=30,
            fg_color="#334155",
            hover_color="#475569",
            font=(FONT_FAMILY, 11),
            command=self._open_data_folder,
        ).pack(anchor="e", padx=16, pady=(0, 12))

        self._refresh_model_status()

    def _refresh_model_status(self) -> None:
        t1, c1 = _model_status_text(self.depth_model_var.get())
        t2, c2 = _model_status_text(self.stereo_model_var.get())
        self.depth_status_lbl.configure(text=t1, text_color=c1)
        self.stereo_status_lbl.configure(text=t2, text_color=c2)

    def _open_data_folder(self) -> None:
        folder = get_app_data_dir()
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]

    def _run_model_builder(self, preset: str) -> None:
        self.btn_build_zimo.configure(state="disabled")
        self.btn_build_aura.configure(state="disabled")
        self.build_log.configure(text=f"正在匯出並編譯 {preset} 模型到 AMD XDNA 2 NPU（首次約 1–3 分鐘）...", text_color=ACCENT)

        def _worker():
            try:
                from export_model import PRESETS, export_depth_onnx, export_stereo_onnx, precompile_npu

                p = PRESETS[preset]
                models_dir = get_app_data_dir() / "models"
                cache_dir = get_app_data_dir() / "npu_cache"
                depth_path = models_dir / f"da2_small_{p['depth_h']}x{p['depth_w']}.onnx"
                stereo_path = models_dir / f"mpi_stereo_{p['synth_w']}x{p['synth_h']}_p{p['planes']}.onnx"

                if not depth_path.exists():
                    export_depth_onnx("depth-anything/Depth-Anything-V2-Small-hf", p["depth_h"], p["depth_w"], depth_path)
                if not stereo_path.exists():
                    export_stereo_onnx(
                        p["synth_h"], p["synth_w"], p["depth_h"], p["depth_w"], p["planes"], p["max_shift"], stereo_path
                    )

                if self.backend_var.get() == "npu":
                    precompile_npu(depth_path, get_resource_path("vai_ep_config.json"), cache_dir, f"{depth_path.stem}_bf16")
                    precompile_npu(stereo_path, get_resource_path("vai_ep_config_cnn.json"), cache_dir, f"{stereo_path.stem}_bf16")

                def _done():
                    self.depth_model_var.set(str(depth_path))
                    self.stereo_model_var.set(str(stereo_path))
                    self._refresh_model_status()
                    self._persist_settings()
                    self.build_log.configure(text=f"✅ {preset} 模型已就緒！按下 {self.hotkeys['toggle_live']} 即可開始。", text_color=SUCCESS)

                self.after(0, _done)
            except Exception as exc:
                self.after(0, lambda e=exc: self.build_log.configure(text=f"❌ 建置失敗：{e}", text_color=DANGER))
            finally:
                self.after(
                    0,
                    lambda: (
                        self.btn_build_zimo.configure(state="normal"),
                        self.btn_build_aura.configure(state="normal"),
                    ),
                )

        threading.Thread(target=_worker, daemon=True).start()

    # ================= Runtime & System Control =================
    def _on_startup_toggle(self) -> None:
        ok = set_startup_enabled(self.startup_var.get())
        if not ok and self.startup_var.get():
            self.startup_var.set(False)
            messagebox.showwarning("設定失敗", "無法寫入 Windows 開機啟動登錄檔。")
        self._persist_settings()

    def _persist_settings(self) -> None:
        self._sync_live_params()
        save_settings(
            {
                "capture_mode": self.cap_mode_var.get(),
                "window_name": self.window_var.get().strip(),
                "capture_monitor": self.mon_labels.index(self.cap_mon_var.get()) + 1,
                "capture_cursor": self.cap_cursor_var.get(),
                "output_monitor": self.mon_labels.index(self.out_mon_var.get()) + 1,
                "output_mode": self.out_mode_var.get(),
                "stereo_cursor": self.stereo_cursor_var.get(),
                "click_through": self.click_through_var.get(),
                "windowed_preview": self.windowed_var.get(),
                "auto_depth": self.auto_depth_var.get(),
                "strength": round(self.strength_var.get(), 2),
                "auto_convergence": self.auto_conv_var.get(),
                "pop_out_bias": round(self.pop_out_var.get(), 2),
                "max_pop_out": round(self.max_pop_var.get(), 2),
                "window_violation_guard": self.edge_guard_var.get(),
                "subtitle_guard": self.sub_guard_var.get(),
                "show_osd": self.osd_var.get(),
                "depth_model": self.depth_model_var.get(),
                "stereo_model": self.stereo_model_var.get(),
                "backend": self.backend_var.get(),
                "depth_stride": 2 if self.stride_var.get() else 1,
                "start_minimized": self.start_min_var.get(),
                "close_to_tray": self.close_tray_var.get(),
                "hotkeys": dict(self.hotkeys),
            }
        )

    def _rebind_toggle_hotkey(self) -> None:
        if self._toggle_listener is not None:
            self._toggle_listener.stop()
        hk = self.hotkeys.get("toggle_live", "Alt+G")
        self._toggle_listener = GlobalHotkeyListener(callback=self.toggle_live, hotkey=hk, hotkey_id=1)
        self._toggle_listener.start()

    def _refresh_cta_labels(self) -> None:
        hk = self.hotkeys.get("toggle_live") or "未設定"
        if self._is_live:
            self.cta_btn.configure(text=f"停止 Live 3D ({hk})", fg_color=DANGER, hover_color=DANGER_HOVER)
            self.status_badge.configure(text="● 3D 執行中 (純 NPU)", text_color=SUCCESS)
        else:
            self.cta_btn.configure(text=f"啟動 Live 3D ({hk})", fg_color=ACCENT, hover_color=ACCENT_HOVER)
            self.status_badge.configure(text="● 待命中 (0% GPU)", text_color=TEXT_MUTED)
        if hasattr(self, "tray"):
            self.tray.set_toggle_hotkey(hk)

    def stop_live(self) -> None:
        with self._session_lock:
            if self._stop_event is not None:
                self._stop_event.set()

    def start_live(self) -> None:
        from live3d.launcher import RunConfig, run_live_session

        with self._session_lock:
            if self._is_live:
                return

        self._persist_settings()
        mode_sel = self.cap_mode_var.get()
        cap_mode = "dxgi" if mode_sel == "dxgi" else "wgc"
        win_name = self.window_var.get().strip() if mode_sel == "wgc_window" else None
        if mode_sel == "wgc_window" and not win_name:
            self.show_window()
            messagebox.showwarning("缺少目標視窗", "請先在「顯示與擷取」選擇一個目標視窗，或切換成擷取整個螢幕。")
            return

        depth_p = get_data_path(self.depth_model_var.get())
        stereo_p = get_data_path(self.stereo_model_var.get())
        if not depth_p.exists() or not stereo_p.exists():
            self.show_window()
            self._show_tab("system")
            messagebox.showinfo(
                "尚未建立 NPU 模型",
                "首次使用請先在「系統與 NPU 模型」頁面點擊「一鍵匯出＋編譯模型」，完成後即可立即啟動 Live 3D！",
            )
            return

        cfg = RunConfig(
            capture_mode=cap_mode,
            window_name=win_name,
            capture_monitor=self.mon_labels.index(self.cap_mon_var.get()) + 1,
            capture_cursor=self.cap_cursor_var.get(),
            output_monitor=self.mon_labels.index(self.out_mon_var.get()) + 1,
            windowed_preview=self.windowed_var.get(),
            click_through=self.click_through_var.get(),
            backend=self.backend_var.get(),
            depth_model=depth_p,
            stereo_model=stereo_p,
            params=self.live_params,
            hotkeys=dict(self.hotkeys),
        )

        ev = threading.Event()
        with self._session_lock:
            self._is_live = True
            self._stop_event = ev

        self.tray.set_active(True)
        self._refresh_cta_labels()
        self.withdraw()

        def _runner():
            try:
                run_live_session(cfg, stop_event=ev, register_toggle_hotkey=False)
            except Exception as exc:
                self.after(0, lambda e=exc: (self.show_window(), messagebox.showerror("執行錯誤", str(e))))
            finally:
                with self._session_lock:
                    self._is_live = False
                    self._stop_event = None
                self.tray.set_active(False)
                self.after(0, self._refresh_cta_labels)
                if not self.close_tray_var.get():
                    self.after(0, self.show_window)

        threading.Thread(target=_runner, daemon=True).start()

    def toggle_live(self) -> None:
        if self._is_live:
            self.stop_live()
        else:
            self.after(0, self.start_live)

    def show_window(self) -> None:
        self.after(0, lambda: (self.deiconify(), self.lift(), self.focus_force()))

    def quit_app(self) -> None:
        self._persist_settings()
        self.stop_live()
        if self._toggle_listener is not None:
            self._toggle_listener.stop()
        self.tray.stop()
        self.after(0, self.destroy)

    def _on_close_button(self) -> None:
        self._persist_settings()
        if self.close_tray_var.get():
            self.withdraw()
        else:
            self.quit_app()


def launch_modern_gui(start_minimized: bool = False) -> None:
    app = Live3DConsumerApp(start_minimized=start_minimized)
    app.mainloop()
