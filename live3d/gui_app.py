"""Flagship Multi-Language Consumer Windows 11 Dark GUI for Live 3D NPU (CustomTkinter).

Highlights:
  - Instant Zero-Restart Multi-Language UI (Auto OS Detection + 繁體中文 / English / 日本語 /
    한국어 / 简体中文 / Español / Deutsch) with native CJK & Latin Windows typography.
  - Universal Dual-Vendor Pure-NPU support: AMD Ryzen AI (XDNA / XDNA 2) & Intel Core Ultra
    (Intel® AI Boost NPU) with live hardware diagnostics & 1-click NPU benchmark/cache warmup.
  - "Windows is meant to be used in 3D": defaults to Spatial 3D Desktop (`wgc_monitor`) +
    Auto-Follow Active Window (`wgc_active`), UI Text Clarity Guard, 120Hz Depth-Snapped
    3D Spatial Cursor, 3 instant Scene Profiles, and all 17 customizable global hotkeys.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from tkinter import messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk

from live3d.hotkeys import (
    ACTION_SPECS,
    DEFAULT_HOTKEYS,
    get_action_label,
    merge_hotkeys,
    tk_event_to_hotkey,
)
from live3d.i18n import (
    SUPPORTED_LANGUAGES,
    get_language_pref,
    get_ui_font,
    set_language,
    tr,
)
from live3d.npu_pipeline import Live3DParams
from live3d.runtime_paths import (
    get_app_data_dir,
    get_data_path,
    get_resource_path,
    register_npu_dll_dirs,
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

# Consumer Windows 11 Slate & Cyan Palette
BG_APP = "#0B1120"
BG_SIDEBAR = "#0F172A"
BG_CARD = "#1E293B"
BG_SUBCARD = "#0F172A"
ACCENT = "#0EA5E9"
ACCENT_HOVER = "#0284C7"
SUCCESS = "#10B981"
WARNING = "#F59E0B"
DANGER = "#EF4444"
DANGER_HOVER = "#DC2626"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

# Quality preset -> relative model path
QUALITY_MODEL_MAP: Dict[str, Tuple[str, str]] = {
    "desktop_hd": ("models/da2_small_168x294.onnx", "models/mpi_stereo_1280x720_p13.onnx"),
    "zimo_m1": ("models/midas_small_224x384.onnx", "models/mpi_stereo_960x540_p13.onnx"),
    "aura": ("models/midas_small_224x384.onnx", "models/mpi_stereo_960x600_p13.onnx"),
    "fast": ("models/midas_small_224x384.onnx", "models/mpi_stereo_640x360_p11.onnx"),
}


def _model_status_badge(path_str: str) -> Tuple[str, str]:
    p = get_data_path(path_str)
    if not p.exists():
        raw = Path(path_str)
        if raw.exists():
            p = raw
        else:
            return (tr("model_missing"), WARNING)

    cache_dir = get_app_data_dir() / "npu_cache"
    ctx_beside = p.with_name(f"{p.stem}_ctx.onnx")
    meta_v230 = cache_dir / f"{p.stem}_bf16_v230_probe.meta.json"
    has_v230_ctx = cache_dir.exists() and any(cache_dir.glob(f"{p.stem}_bf16_v230*_ctx.onnx"))
    ov_cache = cache_dir / "openvino_npu"
    has_ov_blob = ov_cache.exists() and any(ov_cache.glob("*.blob"))
    if ctx_beside.exists() or meta_v230.exists() or has_v230_ctx or has_ov_blob:
        return (tr("model_precompiled"), SUCCESS)
    return (tr("model_ready"), ACCENT)


class Live3DConsumerApp(ctk.CTk):
    """Multi-language Consumer Desktop Application Window."""

    def __init__(self, start_minimized: bool = False, instance_guard=None) -> None:
        register_npu_dll_dirs()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.saved = load_settings()
        set_language(self.saved.get("language", "auto"))
        self.hotkeys: Dict[str, str] = merge_hotkeys(self.saved.get("hotkeys"))

        self.title(tr("app_window_title"))
        self.geometry("940x680")
        self.minsize(880, 620)
        self.configure(fg_color=BG_APP)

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
        self._slider_val_labels: List[Tuple[ctk.CTkLabel, ctk.DoubleVar, str]] = []
        self._profile_btns: Dict[str, ctk.CTkButton] = {}
        self._active_tab: str = "home"
        self._root_container: Optional[ctk.CTkFrame] = None
        self._last_diag_text: str = ""

        # Shared live parameters (mutating updates active 3D session in real time)
        osd_default = self.saved.get("osd_mode")
        if not osd_default:
            osd_default = "toast" if self.saved.get("show_osd", True) else "off"

        self.live_params = Live3DParams(
            scene_profile=self.saved.get("scene_profile", "desktop"),
            auto_depth=self.saved.get("auto_depth", True),
            strength=float(self.saved.get("strength", 0.65)),
            auto_convergence=self.saved.get("auto_convergence", True),
            pop_out_bias=float(self.saved.get("pop_out_bias", 0.08)),
            max_pop_out=float(self.saved.get("max_pop_out", 0.36)),
            window_violation_guard=self.saved.get("window_violation_guard", True),
            ui_text_protection=self.saved.get("ui_text_protection", True),
            subtitle_guard=self.saved.get("subtitle_guard", True),
            osd_mode=osd_default,
            stereo_cursor=self.saved.get("stereo_cursor", True),
            cursor_cloak=self.saved.get("cursor_cloak", False),
            output_mode=self.saved.get("output_mode", "half_sbs"),
            depth_stride=int(self.saved.get("depth_stride", 1)),
        )

        self.monitors: List[MonitorInfo] = list_monitors()
        self.mon_labels: List[str] = [m.label for m in self.monitors]

        self._init_vars()
        self._build_layout()
        self._show_tab("home")

        # System Tray & Global Start/Stop Hotkey
        self.tray = SystemTrayController(
            on_toggle_live=self.toggle_live,
            on_show_window=self.show_window,
            on_quit=self.quit_app,
            is_running_fn=lambda: self._is_live,
            toggle_hotkey=self.hotkeys.get("toggle_live", "Alt+G"),
            get_profile_fn=lambda: self.live_params.scene_profile,
            on_select_profile=lambda prof: self.after(0, lambda p=prof: self._apply_scene_profile(p)),
        )
        self.tray.start()
        self._rebind_toggle_hotkey()
        self._refresh_cta_labels()

        if instance_guard is not None and hasattr(instance_guard, "set_on_second_instance"):
            instance_guard.set_on_second_instance(self.show_window)

        self.protocol("WM_DELETE_WINDOW", self._on_close_button)
        self.bind("<KeyPress>", self._on_global_key_record)

        # Kick off non-blocking background NPU hardware scan
        self.after(250, self._refresh_npu_diagnostics_async)

        if start_minimized or self.saved.get("start_minimized", False):
            self.withdraw()

    # ================= Variables =================
    def _safe_mon(self, idx_1based: int) -> str:
        i = max(1, min(int(idx_1based), len(self.mon_labels))) - 1
        return self.mon_labels[i]

    def _infer_quality_key(self, stereo_path: str) -> str:
        low = stereo_path.lower()
        if "1280x720" in low:
            return "desktop_hd"
        if "960x600" in low:
            return "aura"
        if "640x360" in low:
            return "fast"
        return "zimo_m1"

    def _init_vars(self) -> None:
        s = self.saved
        # Default out-of-the-box to wgc_monitor (Full Spatial 3D Desktop!)
        raw_cap = s.get("capture_mode", "wgc_monitor")
        if raw_cap == "wgc":
            raw_cap = "wgc_window" if s.get("window_name") else "wgc_monitor"

        self.lang_code_var = ctk.StringVar(value=s.get("language", get_language_pref()))
        self.cap_mode_var = ctk.StringVar(value=raw_cap)
        self.window_var = ctk.StringVar(value=s.get("window_name", ""))
        self.cap_mon_var = ctk.StringVar(value=self._safe_mon(s.get("capture_monitor", 1)))
        self.out_mon_var = ctk.StringVar(value=self._safe_mon(s.get("output_monitor", len(self.monitors))))
        self.out_mode_var = ctk.StringVar(value=self.live_params.output_mode)

        self.cap_cursor_var = ctk.BooleanVar(value=s.get("capture_cursor", False))
        self.stereo_cursor_var = ctk.BooleanVar(value=self.live_params.stereo_cursor)
        self.click_through_var = ctk.BooleanVar(value=s.get("click_through", False))
        self.cursor_cloak_var = ctk.BooleanVar(value=self.live_params.cursor_cloak)
        self.windowed_var = ctk.BooleanVar(value=s.get("windowed_preview", False))

        self.auto_depth_var = ctk.BooleanVar(value=self.live_params.auto_depth)
        self.strength_var = ctk.DoubleVar(value=self.live_params.strength)
        self.auto_conv_var = ctk.BooleanVar(value=self.live_params.auto_convergence)
        self.pop_out_var = ctk.DoubleVar(value=self.live_params.pop_out_bias)
        self.max_pop_var = ctk.DoubleVar(value=self.live_params.max_pop_out)
        self.ui_text_guard_var = ctk.BooleanVar(value=self.live_params.ui_text_protection)
        self.edge_guard_var = ctk.BooleanVar(value=self.live_params.window_violation_guard)
        self.sub_guard_var = ctk.BooleanVar(value=self.live_params.subtitle_guard)
        self.osd_mode_var = ctk.StringVar(value=self.live_params.osd_mode)

        default_d, default_s = QUALITY_MODEL_MAP["zimo_m1"]
        saved_s = s.get("stereo_model", default_s)
        inferred_q = self._infer_quality_key(saved_s)
        saved_d = s.get("depth_model", default_d)
        if int(s.get("schema_version", 0) or 0) < 230:
            # Seamlessly upgrade v2.1.x / v2.2.0 users to v2.3.0 Pure-CNN 60Hz NPU depth (or 168x294 ViT on desktop_hd)
            saved_d = QUALITY_MODEL_MAP.get(inferred_q, QUALITY_MODEL_MAP["zimo_m1"])[0]
            if self.live_params.scene_profile == "gaming":
                self.live_params.depth_stride = 1
                self.live_params.ui_text_protection = True
                self.ui_text_guard_var.set(True)
        if not get_data_path(saved_d).exists():
            saved_d = QUALITY_MODEL_MAP.get(inferred_q, QUALITY_MODEL_MAP["zimo_m1"])[0]

        self.depth_model_var = ctk.StringVar(value=saved_d)
        self.stereo_model_var = ctk.StringVar(value=saved_s)
        self.quality_var = ctk.StringVar(value=inferred_q)
        self.backend_var = ctk.StringVar(value=s.get("backend", "npu"))
        self.stride_var = ctk.BooleanVar(value=(self.live_params.depth_stride == 2))

        self.startup_var = ctk.BooleanVar(value=is_startup_enabled())
        self.start_min_var = ctk.BooleanVar(value=s.get("start_minimized", True))
        self.close_tray_var = ctk.BooleanVar(value=s.get("close_to_tray", True))

    # ================= Dynamic Layout & Instant Language Switch =================
    def _on_language_selected(self, display_name: str) -> None:
        code_map = {label: code for code, label in SUPPORTED_LANGUAGES}
        chosen = code_map.get(display_name, "auto")
        self.lang_code_var.set(chosen)
        set_language(chosen)
        self.title(tr("app_window_title"))
        self._persist_settings()

        # Zero-restart in-place UI rebuild preserving active tab & running session
        cur_tab = self._active_tab
        self._build_layout()
        self._show_tab(cur_tab)
        self._refresh_cta_labels()
        if self._last_diag_text:
            self._refresh_npu_diagnostics_async()

    def _build_layout(self) -> None:
        if self._root_container is not None:
            self._root_container.destroy()

        self._hk_buttons.clear()
        self._slider_val_labels.clear()
        self._profile_btns.clear()
        font_name = get_ui_font()

        root_box = ctk.CTkFrame(self, fg_color=BG_APP, corner_radius=0)
        root_box.pack(fill="both", expand=True)
        root_box.grid_columnconfigure(1, weight=1)
        root_box.grid_rowconfigure(0, weight=1)
        self._root_container = root_box

        # --- Sidebar ---
        sidebar = ctk.CTkFrame(root_box, width=238, corner_radius=0, fg_color=BG_SIDEBAR)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="Live 3D NPU",
            font=(font_name, 22, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(padx=20, pady=(22, 2), anchor="w")

        ctk.CTkLabel(
            sidebar,
            text=tr("app_subtitle"),
            font=(font_name, 11),
            text_color=ACCENT,
        ).pack(padx=20, pady=(0, 12), anchor="w")

        self.status_badge = ctk.CTkLabel(
            sidebar,
            text=tr("status_standby"),
            font=(font_name, 12, "bold"),
            fg_color=BG_CARD,
            text_color=TEXT_MUTED,
            corner_radius=12,
            height=30,
        )
        self.status_badge.pack(fill="x", padx=18, pady=(0, 14))

        # Navigation buttons
        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("home", tr("nav_home")),
            ("tuning", tr("nav_tuning")),
            ("hotkeys", tr("nav_hotkeys")),
            ("system", tr("nav_system")),
        ]
        for key, text in nav_items:
            btn = ctk.CTkButton(
                sidebar,
                text=text,
                anchor="w",
                height=40,
                corner_radius=10,
                font=(font_name, 13, "bold"),
                fg_color="transparent",
                hover_color=BG_CARD,
                command=lambda k=key: self._show_tab(k),
            )
            btn.pack(fill="x", padx=14, pady=3)
            self._nav_buttons[key] = btn

        spacer = ctk.CTkFrame(sidebar, fg_color="transparent")
        spacer.pack(fill="both", expand=True)

        # Live Language Switcher in Sidebar
        lang_box = ctk.CTkFrame(sidebar, fg_color="transparent")
        lang_box.pack(fill="x", padx=16, pady=(4, 8))
        ctk.CTkLabel(
            lang_box,
            text=tr("lbl_language"),
            font=(font_name, 11),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(0, 3))

        code_to_disp = dict(SUPPORTED_LANGUAGES)
        lang_values = [disp for _, disp in SUPPORTED_LANGUAGES]
        cur_disp = code_to_disp.get(self.lang_code_var.get(), SUPPORTED_LANGUAGES[0][1])
        lang_menu = ctk.CTkOptionMenu(
            lang_box,
            values=lang_values,
            height=30,
            corner_radius=8,
            fg_color=BG_CARD,
            button_color="#334155",
            button_hover_color="#475569",
            font=(font_name, 12),
            command=self._on_language_selected,
        )
        lang_menu.set(cur_disp)
        lang_menu.pack(fill="x")

        # Main CTA
        self.cta_btn = ctk.CTkButton(
            sidebar,
            text=tr("btn_start_live", hk="Alt+G"),
            height=46,
            corner_radius=12,
            font=(font_name, 14, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self.toggle_live,
        )
        self.cta_btn.pack(fill="x", padx=16, pady=(6, 7))

        ctk.CTkButton(
            sidebar,
            text=tr("btn_minimize_tray"),
            height=30,
            corner_radius=8,
            font=(font_name, 11),
            fg_color=BG_CARD,
            hover_color="#334155",
            text_color=TEXT_MUTED,
            command=self._on_close_button,
        ).pack(fill="x", padx=16, pady=(0, 16))

        # --- Content Area ---
        self.content = ctk.CTkFrame(root_box, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=20, pady=16)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._tabs: Dict[str, ctk.CTkScrollableFrame] = {}
        for key in ("home", "tuning", "hotkeys", "system"):
            frame = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
            frame.grid_columnconfigure(0, weight=1)
            self._tabs[key] = frame

        self._build_home_tab(self._tabs["home"], font_name)
        self._build_tuning_tab(self._tabs["tuning"], font_name)
        self._build_hotkeys_tab(self._tabs["hotkeys"], font_name)
        self._build_system_tab(self._tabs["system"], font_name)

    def _card(self, parent, title: str, font_name: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=14)
        card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            card,
            text=title,
            font=(font_name, 13, "bold"),
            text_color="#F1F5F9",
        ).pack(anchor="w", padx=16, pady=(12, 6))
        return card

    def _show_tab(self, name: str) -> None:
        self._active_tab = name
        self._recording_action = None
        self._refresh_hotkey_buttons()
        for k, frame in self._tabs.items():
            if k == name:
                frame.grid(row=0, column=0, sticky="nsew")
                self._nav_buttons[k].configure(fg_color=BG_CARD, text_color="#FFFFFF")
            else:
                frame.grid_remove()
                self._nav_buttons[k].configure(fg_color="transparent", text_color=TEXT_MUTED)
        if name == "system":
            self._refresh_model_status()

    # ================= Tab 1: Spatial Desktop & Display =================
    def _build_home_tab(self, parent, font_name: str) -> None:
        # 1. Quick 3D Display Presets
        c_dev = self._card(parent, tr("card_device_presets"), font_name)
        preset_row = ctk.CTkFrame(c_dev, fg_color="transparent")
        preset_row.pack(fill="x", padx=14, pady=(2, 12))

        for p_key, label_key, color in (
            ("zimo_m1", "preset_zimo", "#0369A1"),
            ("aura", "preset_aura", "#334155"),
            ("anaglyph", "preset_anaglyph", "#334155"),
        ):
            ctk.CTkButton(
                preset_row,
                text=tr(label_key),
                height=52,
                corner_radius=10,
                font=(font_name, 12, "bold"),
                fg_color=color,
                hover_color=ACCENT_HOVER if p_key == "zimo_m1" else "#475569",
                command=lambda pk=p_key: self._apply_device_preset(pk),
            ).pack(side="left", fill="x", expand=True, padx=4)

        # 2. 3D Scene Profiles (Windows 3D Desktop / Cinema / Gaming)
        c_prof = self._card(parent, tr("card_scene_profile"), font_name)
        prof_row = ctk.CTkFrame(c_prof, fg_color="transparent")
        prof_row.pack(fill="x", padx=14, pady=(2, 12))

        for prof_id in ("desktop", "cinema", "gaming"):
            btn = ctk.CTkButton(
                prof_row,
                text=tr(f"profile_{prof_id}"),
                height=38,
                corner_radius=10,
                font=(font_name, 12, "bold"),
                command=lambda pid=prof_id: self._apply_scene_profile(pid),
            )
            btn.pack(side="left", fill="x", expand=True, padx=4)
            self._profile_btns[prof_id] = btn
        self._refresh_profile_buttons()

        # 3. Windows 3D Spatial Capture Source
        c_cap = self._card(parent, tr("card_capture_source"), font_name)

        cap_pairs = [
            ("wgc_monitor", tr("cap_mode_desktop")),
            ("wgc_active", tr("cap_mode_active")),
            ("wgc_window", tr("cap_mode_window")),
            ("dxgi", tr("cap_mode_dxgi")),
        ]
        self._cap_disp_to_key = {disp: k for k, disp in cap_pairs}
        cap_key_to_disp = {k: disp for k, disp in cap_pairs}

        mode_seg = ctk.CTkSegmentedButton(
            c_cap,
            values=[disp for _, disp in cap_pairs],
            font=(font_name, 12, "bold"),
            command=self._on_cap_mode_seg,
        )
        mode_seg.set(cap_key_to_disp.get(self.cap_mode_var.get(), cap_pairs[0][1]))
        mode_seg.pack(fill="x", padx=16, pady=(2, 10))

        win_row = ctk.CTkFrame(c_cap, fg_color="transparent")
        win_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(
            win_row, text=tr("lbl_target_window"), width=88, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        self.win_combo = ctk.CTkComboBox(
            win_row, variable=self.window_var, values=[""], font=(font_name, 12)
        )
        self.win_combo.pack(side="left", fill="x", expand=True, padx=(4, 8))
        ctk.CTkButton(
            win_row, text=tr("btn_refresh"), width=74, font=(font_name, 12), command=self._refresh_windows
        ).pack(side="left")
        self._refresh_windows()

        smon_row = ctk.CTkFrame(c_cap, fg_color="transparent")
        smon_row.pack(fill="x", padx=16, pady=(4, 12))
        ctk.CTkLabel(
            smon_row, text=tr("lbl_source_monitor"), width=88, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        ctk.CTkComboBox(
            smon_row,
            variable=self.cap_mon_var,
            values=self.mon_labels,
            state="readonly",
            font=(font_name, 12),
        ).pack(side="left", fill="x", expand=True, padx=4)

        # 4. Output Display & Spatial Cursor
        c_out = self._card(parent, tr("card_output_cursor"), font_name)

        omon_row = ctk.CTkFrame(c_out, fg_color="transparent")
        omon_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(
            omon_row, text=tr("lbl_output_monitor"), width=88, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        ctk.CTkComboBox(
            omon_row,
            variable=self.out_mon_var,
            values=self.mon_labels,
            state="readonly",
            font=(font_name, 12),
        ).pack(side="left", fill="x", expand=True, padx=4)

        fmt_row = ctk.CTkFrame(c_out, fg_color="transparent")
        fmt_row.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(
            fmt_row, text=tr("lbl_stereo_format"), width=88, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        ctk.CTkOptionMenu(
            fmt_row,
            variable=self.out_mode_var,
            values=["half_sbs", "full_sbs", "anaglyph"],
            font=(font_name, 12),
            command=self._sync_live_params,
        ).pack(side="left", padx=4)
        ctk.CTkSwitch(
            fmt_row,
            text=tr("sw_windowed_preview"),
            variable=self.windowed_var,
            font=(font_name, 12),
        ).pack(side="right", padx=6)

        sw_row = ctk.CTkFrame(c_out, fg_color="transparent")
        sw_row.pack(fill="x", padx=16, pady=(4, 12))
        ctk.CTkSwitch(
            sw_row,
            text=tr("sw_stereo_cursor"),
            variable=self.stereo_cursor_var,
            font=(font_name, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", pady=3)
        ctk.CTkSwitch(
            sw_row,
            text=tr("sw_capture_cursor"),
            variable=self.cap_cursor_var,
            font=(font_name, 12),
        ).pack(anchor="w", pady=3)
        ctk.CTkSwitch(
            sw_row,
            text=tr("sw_click_through"),
            variable=self.click_through_var,
            font=(font_name, 12),
            text_color=TEXT_MUTED,
            command=self._on_click_through_toggle,
        ).pack(anchor="w", pady=3)
        ctk.CTkSwitch(
            sw_row,
            text=tr("sw_cursor_cloak"),
            variable=self.cursor_cloak_var,
            font=(font_name, 12),
            text_color=TEXT_MUTED,
            command=self._sync_live_params,
        ).pack(anchor="w", pady=3)

    def _on_click_through_toggle(self) -> None:
        self._sync_live_params()
        self._persist_settings()

    def _refresh_profile_buttons(self) -> None:
        cur = self.live_params.scene_profile
        for pid, btn in self._profile_btns.items():
            if pid == cur:
                btn.configure(fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#FFFFFF")
            else:
                btn.configure(fg_color="#334155", hover_color="#475569", text_color="#E2E8F0")

    def _apply_scene_profile(self, profile_id: str) -> None:
        self.live_params.apply_profile(profile_id)
        self._pull_from_live_params()
        self._persist_settings()
        if hasattr(self, "tray"):
            self.tray.refresh()

    def _on_cap_mode_seg(self, disp_value: str) -> None:
        self.cap_mode_var.set(self._cap_disp_to_key.get(disp_value, "wgc_monitor"))
        self._persist_settings()

    def _refresh_windows(self) -> None:
        wins = list_visible_windows()
        self.win_combo.configure(values=wins or [""])
        if wins and not self.window_var.get():
            self.window_var.set(wins[0])

    def _apply_device_preset(self, preset: str) -> None:
        if preset == "zimo_m1":
            self.out_mode_var.set("half_sbs")
            self.windowed_var.set(False)
            self.stereo_cursor_var.set(True)
            self._set_quality_preset("zimo_m1")
            for lbl in self.mon_labels:
                if "3840x2160" in lbl:
                    self.out_mon_var.set(lbl)
                    break
        elif preset == "aura":
            self.out_mode_var.set("full_sbs")
            self.windowed_var.set(False)
            self.stereo_cursor_var.set(True)
            self._set_quality_preset("aura")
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

    # ================= Tab 2: 3D Depth, Pop-Out & Text Clarity =================
    def _build_tuning_tab(self, parent, font_name: str) -> None:
        c_depth = self._card(parent, tr("card_depth_ctrl"), font_name)
        ctk.CTkSwitch(
            c_depth,
            text=tr("sw_auto_depth"),
            variable=self.auto_depth_var,
            font=(font_name, 12, "bold"),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(4, 8))
        self._add_slider(c_depth, tr("sl_depth_strength"), self.strength_var, 0.0, 1.50, "{:.2f}", font_name)

        c_pop = self._card(parent, tr("card_popout_ctrl"), font_name)
        ctk.CTkSwitch(
            c_pop,
            text=tr("sw_auto_conv"),
            variable=self.auto_conv_var,
            font=(font_name, 12, "bold"),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(4, 8))
        self._add_slider(
            c_pop, tr("sl_popout_bias"), self.pop_out_var, -0.35, 0.35, "{:+.2f}", font_name
        )
        self._add_slider(c_pop, tr("sl_max_popout"), self.max_pop_var, 0.10, 0.50, "{:.2f}", font_name)

        c_comf = self._card(parent, tr("card_comfort"), font_name)
        ctk.CTkSwitch(
            c_comf,
            text=tr("sw_ui_text_guard"),
            variable=self.ui_text_guard_var,
            font=(font_name, 12, "bold"),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_comf,
            text=tr("sw_edge_guard"),
            variable=self.edge_guard_var,
            font=(font_name, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_comf,
            text=tr("sw_subtitle_guard"),
            variable=self.sub_guard_var,
            font=(font_name, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=4)

        osd_row = ctk.CTkFrame(c_comf, fg_color="transparent")
        osd_row.pack(fill="x", padx=16, pady=(8, 10))
        ctk.CTkLabel(osd_row, text=tr("lbl_osd_mode"), font=(font_name, 12)).pack(side="left")

        osd_pairs = [
            ("toast", tr("osd_toast")),
            ("always", tr("osd_always")),
            ("off", tr("osd_off")),
        ]
        self._osd_disp_to_key = {disp: k for k, disp in osd_pairs}
        osd_key_to_disp = {k: disp for k, disp in osd_pairs}
        self._osd_seg = ctk.CTkSegmentedButton(
            osd_row,
            values=[disp for _, disp in osd_pairs],
            font=(font_name, 12),
            command=self._on_osd_seg,
        )
        self._osd_seg.set(osd_key_to_disp.get(self.osd_mode_var.get(), osd_pairs[0][1]))
        self._osd_seg.pack(side="right")

        ctk.CTkButton(
            c_comf,
            text=tr("btn_reset_3d"),
            fg_color="#334155",
            hover_color="#475569",
            font=(font_name, 12),
            command=lambda: self._apply_scene_profile("desktop"),
        ).pack(anchor="e", padx=16, pady=(0, 12))

    def _on_osd_seg(self, disp_val: str) -> None:
        self.osd_mode_var.set(self._osd_disp_to_key.get(disp_val, "toast"))
        self._sync_live_params()

    def _add_slider(
        self,
        parent,
        label: str,
        var: ctk.DoubleVar,
        lo: float,
        hi: float,
        fmt: str,
        font_name: str,
    ) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(2, 10))
        top = ctk.CTkFrame(row, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, font=(font_name, 12)).pack(side="left")
        val_lbl = ctk.CTkLabel(top, text=fmt.format(var.get()), font=(font_name, 12, "bold"), text_color=ACCENT)
        val_lbl.pack(side="right")
        self._slider_val_labels.append((val_lbl, var, fmt))

        def _changed(v: float):
            val_lbl.configure(text=fmt.format(float(v)))
            self._sync_live_params()

        ctk.CTkSlider(row, from_=lo, to=hi, variable=var, command=_changed).pack(fill="x", pady=(4, 0))

    def _pull_from_live_params(self) -> None:
        """Sync UI variables back when hotkeys or scene profiles mutate `self.live_params`."""
        p = self.live_params
        self.auto_depth_var.set(p.auto_depth)
        self.strength_var.set(p.strength)
        self.auto_conv_var.set(p.auto_convergence)
        self.pop_out_var.set(p.pop_out_bias)
        self.max_pop_var.set(p.max_pop_out)
        self.ui_text_guard_var.set(p.ui_text_protection)
        self.edge_guard_var.set(p.window_violation_guard)
        self.sub_guard_var.set(p.subtitle_guard)
        self.osd_mode_var.set(p.osd_mode)
        self.cursor_cloak_var.set(p.cursor_cloak)
        self.click_through_var.set(p.click_through)
        self.stride_var.set(p.depth_stride >= 2)
        for lbl, var, fmt in self._slider_val_labels:
            try:
                lbl.configure(text=fmt.format(float(var.get())))
            except Exception:
                pass
        self._refresh_profile_buttons()

    def _sync_live_params(self, *_args) -> None:
        p = self.live_params
        p.auto_depth = bool(self.auto_depth_var.get())
        p.strength = round(float(self.strength_var.get()), 2)
        p.auto_convergence = bool(self.auto_conv_var.get())
        p.pop_out_bias = round(float(self.pop_out_var.get()), 2)
        p.max_pop_out = round(float(self.max_pop_var.get()), 2)
        p.ui_text_protection = bool(self.ui_text_guard_var.get())
        p.window_violation_guard = bool(self.edge_guard_var.get())
        p.subtitle_guard = bool(self.sub_guard_var.get())
        p.osd_mode = self.osd_mode_var.get()
        p.stereo_cursor = bool(self.stereo_cursor_var.get())
        p.cursor_cloak = bool(self.cursor_cloak_var.get())
        p.click_through = bool(self.click_through_var.get())
        p.output_mode = self.out_mode_var.get()
        p.depth_stride = 2 if self.stride_var.get() else 1

    # ================= Tab 3: All 17 Customizable Global Hotkeys =================
    def _build_hotkeys_tab(self, parent, font_name: str) -> None:
        card = self._card(parent, tr("card_hotkeys"), font_name)
        ctk.CTkLabel(
            card,
            text=tr("hotkeys_desc"),
            font=(font_name, 11),
            text_color=TEXT_MUTED,
            wraplength=600,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 10))

        for act, _fallback, _default in ACTION_SPECS:
            row = ctk.CTkFrame(card, fg_color=BG_SUBCARD, corner_radius=8)
            row.pack(fill="x", padx=14, pady=3)
            ctk.CTkLabel(
                row, text=get_action_label(act), font=(font_name, 12), anchor="w"
            ).pack(side="left", padx=12, pady=7, fill="x", expand=True)

            btn = ctk.CTkButton(
                row,
                text="",
                width=132,
                height=28,
                corner_radius=7,
                font=(font_name, 12, "bold"),
                fg_color=BG_CARD,
                hover_color="#334155",
                command=lambda a=act: self._begin_record_hotkey(a),
            )
            btn.pack(side="left", padx=4, pady=5)
            self._hk_buttons[act] = btn

            ctk.CTkButton(
                row,
                text=tr("btn_clear"),
                width=56,
                height=28,
                corner_radius=7,
                font=(font_name, 11),
                fg_color="#334155",
                hover_color="#475569",
                command=lambda a=act: self._clear_hotkey(a),
            ).pack(side="left", padx=(2, 8), pady=5)

        ctk.CTkButton(
            card,
            text=tr("btn_reset_hotkeys"),
            fg_color="#334155",
            hover_color="#475569",
            font=(font_name, 12),
            command=self._reset_hotkeys,
        ).pack(anchor="e", padx=14, pady=12)

        self._refresh_hotkey_buttons()

    def _refresh_hotkey_buttons(self) -> None:
        for act, _, _ in ACTION_SPECS:
            btn = self._hk_buttons.get(act)
            if not btn:
                continue
            if self._recording_action == act:
                btn.configure(text=tr("hk_press_combo"), fg_color=ACCENT)
            else:
                val = self.hotkeys.get(act, "")
                btn.configure(text=val if val else f"({tr('not_set')})", fg_color=BG_CARD)

    def _begin_record_hotkey(self, action: str) -> None:
        self._recording_action = action
        self._refresh_hotkey_buttons()
        self.focus_force()

    def _clear_hotkey(self, action: str) -> None:
        if action == "toggle_live":
            messagebox.showwarning(tr("dlg_notice"), tr("dlg_hk_keep_toggle"))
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

        for other_act, _, _ in ACTION_SPECS:
            if other_act != act and self.hotkeys.get(other_act, "").lower() == hk.lower():
                if not messagebox.askyesno(
                    tr("dlg_hk_conflict_title"),
                    tr("dlg_hk_conflict_msg", hk=hk, other=get_action_label(other_act)),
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

    # ================= Tab 4: System, Dual-Vendor NPU Engine & Diagnostics =================
    def _build_system_tab(self, parent, font_name: str) -> None:
        # 1. Windows Startup & Tray
        c_sys = self._card(parent, tr("card_win_startup"), font_name)
        ctk.CTkSwitch(
            c_sys,
            text=tr("sw_start_with_windows"),
            variable=self.startup_var,
            font=(font_name, 12),
            command=self._on_startup_toggle,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_sys,
            text=tr("sw_start_minimized"),
            variable=self.start_min_var,
            font=(font_name, 12),
            command=self._persist_settings,
        ).pack(anchor="w", padx=16, pady=4)
        ctk.CTkSwitch(
            c_sys,
            text=tr("sw_close_to_tray"),
            variable=self.close_tray_var,
            font=(font_name, 12),
            command=self._persist_settings,
        ).pack(anchor="w", padx=16, pady=(4, 12))

        # 2. Universal Dual-Vendor Pure-NPU Engine (AMD XDNA & Intel AI Boost)
        c_npu = self._card(parent, tr("card_npu_engine"), font_name)

        backend_pairs = [
            ("npu", tr("backend_auto_npu")),
            ("amd_npu", tr("backend_amd_npu")),
            ("intel_npu", tr("backend_intel_npu")),
            ("cpu", tr("backend_cpu")),
        ]
        self._backend_disp_to_key = {disp: k for k, disp in backend_pairs}
        backend_key_to_disp = {k: disp for k, disp in backend_pairs}

        b_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        b_row.pack(fill="x", padx=16, pady=(2, 8))
        ctk.CTkLabel(
            b_row, text=tr("lbl_backend"), width=96, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        b_seg = ctk.CTkSegmentedButton(
            b_row,
            values=[disp for _, disp in backend_pairs],
            font=(font_name, 12, "bold"),
            command=self._on_backend_seg,
        )
        b_seg.set(backend_key_to_disp.get(self.backend_var.get(), backend_pairs[0][1]))
        b_seg.pack(side="left", fill="x", expand=True)

        # Quality / Resolution Preset Selector
        qual_pairs = [
            ("desktop_hd", tr("quality_desktop_hd")),
            ("zimo_m1", tr("quality_zimo")),
            ("aura", tr("quality_aura")),
            ("fast", tr("quality_fast")),
        ]
        self._qual_disp_to_key = {disp: k for k, disp in qual_pairs}
        qual_key_to_disp = {k: disp for k, disp in qual_pairs}

        q_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        q_row.pack(fill="x", padx=16, pady=4)
        ctk.CTkLabel(
            q_row, text=tr("lbl_quality_preset"), width=96, anchor="w", font=(font_name, 12)
        ).pack(side="left")
        self._qual_menu = ctk.CTkOptionMenu(
            q_row,
            values=[disp for _, disp in qual_pairs],
            font=(font_name, 12),
            command=self._on_quality_selected,
        )
        self._qual_menu.set(qual_key_to_disp.get(self.quality_var.get(), qual_pairs[1][1]))
        self._qual_menu.pack(side="left", fill="x", expand=True)

        ctk.CTkSwitch(
            c_npu,
            text=tr("sw_depth_stride"),
            variable=self.stride_var,
            font=(font_name, 12),
            command=self._sync_live_params,
        ).pack(anchor="w", padx=16, pady=(6, 8))

        d_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        d_row.pack(fill="x", padx=16, pady=2)
        ctk.CTkLabel(d_row, text=tr("lbl_depth_model"), width=92, anchor="w", font=(font_name, 12)).pack(
            side="left"
        )
        ctk.CTkEntry(d_row, textvariable=self.depth_model_var, font=(font_name, 11)).pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.depth_status_lbl = ctk.CTkLabel(d_row, text="", font=(font_name, 11, "bold"))
        self.depth_status_lbl.pack(side="right", padx=(4, 0))

        s_row = ctk.CTkFrame(c_npu, fg_color="transparent")
        s_row.pack(fill="x", padx=16, pady=(2, 12))
        ctk.CTkLabel(s_row, text=tr("lbl_stereo_model"), width=92, anchor="w", font=(font_name, 12)).pack(
            side="left"
        )
        ctk.CTkEntry(s_row, textvariable=self.stereo_model_var, font=(font_name, 11)).pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.stereo_status_lbl = ctk.CTkLabel(s_row, text="", font=(font_name, 11, "bold"))
        self.stereo_status_lbl.pack(side="right", padx=(4, 0))

        # 3. Live Dual-Vendor NPU Hardware Diagnostics & 1-Click Benchmark
        c_diag = self._card(parent, tr("card_npu_diag"), font_name)

        self.diag_box = ctk.CTkTextbox(
            c_diag,
            height=155,
            corner_radius=10,
            fg_color=BG_SUBCARD,
            text_color="#E2E8F0",
            font=(font_name, 12),
        )
        self.diag_box.pack(fill="x", padx=16, pady=(2, 8))
        self._set_diag_textbox(self._last_diag_text or tr("diag_scanning"))

        self.bench_lbl = ctk.CTkLabel(
            c_diag,
            text="",
            font=(font_name, 12, "bold"),
            text_color=ACCENT,
            anchor="w",
            wraplength=620,
            justify="left",
        )
        self.bench_lbl.pack(fill="x", padx=16, pady=(0, 6))

        act_row1 = ctk.CTkFrame(c_diag, fg_color="transparent")
        act_row1.pack(fill="x", padx=16, pady=(2, 6))

        self.btn_warmup = ctk.CTkButton(
            act_row1,
            text=tr("btn_warmup_benchmark"),
            height=36,
            font=(font_name, 12, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._run_npu_benchmark_async,
        )
        self.btn_warmup.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_enable_npu = ctk.CTkButton(
            act_row1,
            text=tr("btn_enable_winml"),
            height=36,
            font=(font_name, 12, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            command=self._enable_windows_npu_async,
        )
        self.btn_enable_npu.pack(side="left", fill="x", expand=True, padx=(6, 0))

        act_row2 = ctk.CTkFrame(c_diag, fg_color="transparent")
        act_row2.pack(fill="x", padx=16, pady=(0, 12))

        ctk.CTkButton(
            act_row2,
            text=tr("btn_refresh_diag"),
            height=32,
            font=(font_name, 11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._refresh_npu_diagnostics_async,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))

        ctk.CTkButton(
            act_row2,
            text=tr("btn_open_data_dir"),
            height=32,
            font=(font_name, 11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_data_folder,
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

        self._refresh_model_status()

    def _on_backend_seg(self, disp_val: str) -> None:
        self.backend_var.set(self._backend_disp_to_key.get(disp_val, "npu"))
        self._persist_settings()

    def _set_quality_preset(self, q_key: str) -> None:
        d_rel, s_rel = QUALITY_MODEL_MAP.get(q_key, QUALITY_MODEL_MAP["zimo_m1"])
        self.quality_var.set(q_key)
        self.depth_model_var.set(d_rel)
        self.stereo_model_var.set(s_rel)
        self._refresh_model_status()

    def _on_quality_selected(self, disp_val: str) -> None:
        q_key = self._qual_disp_to_key.get(disp_val, "zimo_m1")
        self._set_quality_preset(q_key)
        self._persist_settings()

    def _set_diag_textbox(self, text: str) -> None:
        self._last_diag_text = text
        if hasattr(self, "diag_box") and self.diag_box.winfo_exists():
            self.diag_box.configure(state="normal")
            self.diag_box.delete("1.0", "end")
            self.diag_box.insert("1.0", text)
            self.diag_box.configure(state="disabled")

    def _refresh_npu_diagnostics_async(self) -> None:
        self._set_diag_textbox(tr("diag_scanning"))

        def _worker():
            try:
                from live3d.npu_provider import collect_npu_diagnostics

                d = collect_npu_diagnostics()
                amd_state = "✅ Ready" if d.vitisai_ready else ("Detected" if d.amd_hw_detected else "—")
                intel_state = "✅ Ready" if d.intel_npu_ready else ("Detected" if d.intel_hw_detected else "—")
                report = (
                    f"{d.notes}\n\n"
                    f"• AMD Ryzen AI NPU : {d.amd_npu_name} (Driver: {d.amd_driver_version}) [{amd_state} | {d.vitisai_source}]\n"
                    f"• Intel AI Boost NPU: {d.intel_npu_name} (Driver: {d.intel_driver_version}) [{intel_state} | {d.intel_npu_source}]\n"
                    f"• ONNX Runtime {d.ort_version} | OpenVINO: {d.openvino_version} | Providers: {', '.join(d.available_providers)}"
                )
            except Exception as exc:
                report = f"Diagnostics error: {exc}"
            self.after(0, lambda r=report: self._set_diag_textbox(r))

        threading.Thread(target=_worker, daemon=True).start()

    def _run_npu_benchmark_async(self) -> None:
        depth_p = get_data_path(self.depth_model_var.get())
        stereo_p = get_data_path(self.stereo_model_var.get())
        if not depth_p.exists() or not stereo_p.exists():
            messagebox.showwarning(tr("dlg_notice"), f"{tr('model_missing')}: {depth_p.name} / {stereo_p.name}")
            return

        self.btn_warmup.configure(state="disabled")
        self.bench_lbl.configure(text=tr("bench_running"), text_color=ACCENT)
        backend = self.backend_var.get()

        def _worker():
            try:
                from live3d.npu_provider import benchmark_and_warmup_npu

                prov, d_ms, s_ms, fps = benchmark_and_warmup_npu(
                    depth_model=depth_p,
                    stereo_model=stereo_p,
                    backend=backend,
                )
                msg = tr(
                    "bench_result",
                    provider=prov,
                    d_ms=d_ms,
                    s_ms=s_ms,
                    tot_ms=s_ms,
                    fps=fps,
                )
                color = WARNING if "CPU Fallback" in prov else SUCCESS
            except Exception as exc:
                msg = f"❌ {exc}"
                color = DANGER

            def _done():
                if hasattr(self, "bench_lbl") and self.bench_lbl.winfo_exists():
                    self.bench_lbl.configure(text=msg, text_color=color)
                if hasattr(self, "btn_warmup") and self.btn_warmup.winfo_exists():
                    self.btn_warmup.configure(state="normal")
                self._refresh_model_status()

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _enable_windows_npu_async(self) -> None:
        self.btn_enable_npu.configure(state="disabled")
        self.bench_lbl.configure(text=tr("diag_scanning"), text_color=ACCENT)

        def _worker():
            from live3d.npu_provider import install_windows_npu_runtime_interactive

            ok, msg = install_windows_npu_runtime_interactive()

            def _done():
                if hasattr(self, "btn_enable_npu") and self.btn_enable_npu.winfo_exists():
                    self.btn_enable_npu.configure(state="normal")
                if hasattr(self, "bench_lbl") and self.bench_lbl.winfo_exists():
                    self.bench_lbl.configure(text=msg, text_color=SUCCESS if ok else WARNING)
                self._refresh_npu_diagnostics_async()

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_model_status(self) -> None:
        if not hasattr(self, "depth_status_lbl") or not self.depth_status_lbl.winfo_exists():
            return
        t1, c1 = _model_status_badge(self.depth_model_var.get())
        t2, c2 = _model_status_badge(self.stereo_model_var.get())
        self.depth_status_lbl.configure(text=t1, text_color=c1)
        self.stereo_status_lbl.configure(text=t2, text_color=c2)

    def _open_data_folder(self) -> None:
        folder = get_app_data_dir()
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]

    # ================= Runtime & System Control =================
    def _on_startup_toggle(self) -> None:
        ok = set_startup_enabled(self.startup_var.get())
        if not ok and self.startup_var.get():
            self.startup_var.set(False)
            messagebox.showwarning(tr("dlg_notice"), tr("dlg_startup_fail"))
        self._persist_settings()

    def _persist_settings(self) -> None:
        self._sync_live_params()
        cap_idx = (
            self.mon_labels.index(self.cap_mon_var.get()) + 1
            if self.cap_mon_var.get() in self.mon_labels
            else 1
        )
        out_idx = (
            self.mon_labels.index(self.out_mon_var.get()) + 1
            if self.out_mon_var.get() in self.mon_labels
            else len(self.monitors)
        )
        save_settings(
            {
                "schema_version": 230,
                "language": self.lang_code_var.get(),
                "scene_profile": self.live_params.scene_profile,
                "capture_mode": self.cap_mode_var.get(),
                "window_name": self.window_var.get().strip(),
                "capture_monitor": cap_idx,
                "capture_cursor": self.cap_cursor_var.get(),
                "output_monitor": out_idx,
                "output_mode": self.out_mode_var.get(),
                "stereo_cursor": self.stereo_cursor_var.get(),
                "cursor_cloak": self.cursor_cloak_var.get(),
                "click_through": self.click_through_var.get(),
                "windowed_preview": self.windowed_var.get(),
                "auto_depth": self.auto_depth_var.get(),
                "strength": round(self.strength_var.get(), 2),
                "auto_convergence": self.auto_conv_var.get(),
                "pop_out_bias": round(self.pop_out_var.get(), 2),
                "max_pop_out": round(self.max_pop_var.get(), 2),
                "ui_text_protection": self.ui_text_guard_var.get(),
                "window_violation_guard": self.edge_guard_var.get(),
                "subtitle_guard": self.sub_guard_var.get(),
                "osd_mode": self.osd_mode_var.get(),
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
        hk = self.hotkeys.get("toggle_live") or tr("not_set")
        if self._is_live:
            self.cta_btn.configure(
                text=tr("btn_stop_live", hk=hk), fg_color=DANGER, hover_color=DANGER_HOVER
            )
            self.status_badge.configure(text=tr("status_running"), text_color=SUCCESS)
        else:
            self.cta_btn.configure(
                text=tr("btn_start_live", hk=hk), fg_color=ACCENT, hover_color=ACCENT_HOVER
            )
            self.status_badge.configure(text=tr("status_standby"), text_color=TEXT_MUTED)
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
        cap_mode = self.cap_mode_var.get()
        win_name = self.window_var.get().strip() if cap_mode == "wgc_window" else None
        if cap_mode == "wgc_window" and not win_name:
            self.show_window()
            messagebox.showwarning(tr("dlg_notice"), tr("dlg_missing_window"))
            return

        depth_p = get_data_path(self.depth_model_var.get())
        stereo_p = get_data_path(self.stereo_model_var.get())
        if not depth_p.exists() or not stereo_p.exists():
            self.show_window()
            self._show_tab("system")
            messagebox.showwarning(
                tr("dlg_notice"),
                f"{tr('model_missing')}: {depth_p.name} / {stereo_p.name}",
            )
            return

        cap_idx = (
            self.mon_labels.index(self.cap_mon_var.get()) + 1
            if self.cap_mon_var.get() in self.mon_labels
            else 1
        )
        out_idx = (
            self.mon_labels.index(self.out_mon_var.get()) + 1
            if self.out_mon_var.get() in self.mon_labels
            else len(self.monitors)
        )

        cfg = RunConfig(
            capture_mode=cap_mode,
            window_name=win_name,
            capture_monitor=cap_idx,
            capture_cursor=self.cap_cursor_var.get(),
            output_monitor=out_idx,
            windowed_preview=self.windowed_var.get(),
            click_through=self.click_through_var.get(),
            backend=self.backend_var.get(),
            depth_model=depth_p,
            stereo_model=stereo_p,
            params=self.live_params,
            hotkeys=dict(self.hotkeys),
            on_params_mutated=lambda: self.after(0, self._pull_from_live_params),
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
                self.after(0, lambda e=exc: (self.show_window(), messagebox.showerror(tr("dlg_error"), str(e))))
            finally:
                with self._session_lock:
                    self._is_live = False
                    self._stop_event = None
                self.tray.set_active(False)
                self.after(0, self._refresh_cta_labels)
                self.after(0, self._refresh_model_status)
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


def launch_modern_gui(start_minimized: bool = False, instance_guard=None) -> None:
    app = Live3DConsumerApp(start_minimized=start_minimized, instance_guard=instance_guard)
    app.mainloop()
