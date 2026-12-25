"""Customizable Hotkey Registry, Parser, and Tkinter Key-Recorder Helpers.

Every action in Live 3D Aura can be customized by the user in the GUI (press any
key combination to bind) or in `settings.json`.

Design notes:
  - Default bindings use `Alt + <Key>` so they work GLOBALLY even inside fullscreen
    games / browsers without colliding with WASD movement, arrow keys, or typing.
  - `toggle_live` (default `Alt+G`) stays registered globally while the app is running
    (including in the system tray).
  - All other tuning hotkeys are registered globally ONLY while Live 3D is active and
    unregistered automatically when Live 3D exits.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# Win32 RegisterHotKey modifier flags
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

# Ordered list of (action_id, Traditional Chinese display label, default hotkey)
ACTION_SPECS: List[Tuple[str, str, str]] = [
    ("toggle_live", "開始 / 離開 Live 3D (全域)", "Alt+G"),
    ("depth_up", "增加 Depth 深度", "Alt+Up"),
    ("depth_down", "減少 Depth 深度", "Alt+Down"),
    ("toggle_auto_depth", "切換自動深度 (Auto-Depth)", "Alt+Z"),
    ("pop_out_closer", "Pop-out 往前浮出 (更近)", "Alt+Right"),
    ("pop_out_farther", "Pop-out 往內退遠 (更深)", "Alt+Left"),
    ("max_pop_up", "提高最大出屏上限", "Alt+]"),
    ("max_pop_down", "降低最大出屏上限", "Alt+["),
    ("toggle_auto_conv", "切換自動匯聚 (Auto-Conv)", "Alt+A"),
    ("toggle_edge_guard", "切換左右邊框衝突保護", "Alt+W"),
    ("toggle_subtitle_guard", "切換字幕／HUD 平面鎖定", "Alt+S"),
    ("toggle_debug_depth", "切換深度圖除錯預覽", "Alt+D"),
    ("toggle_osd", "顯示／隱藏狀態列 (HUD)", "Alt+H"),
    ("reset_params", "重設所有 3D 參數", "Alt+R"),
]

DEFAULT_HOTKEYS: Dict[str, str] = {action: key for action, _, key in ACTION_SPECS}

# Canonical key name -> Win32 Virtual-Key code
KEY_TO_VK: Dict[str, int] = {
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c): c for c in range(ord("0"), ord("9") + 1)},
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    "Up": 0x26,
    "Down": 0x28,
    "Left": 0x25,
    "Right": 0x27,
    "Space": 0x20,
    "Tab": 0x09,
    "Enter": 0x0D,
    "Backspace": 0x08,
    "Insert": 0x2D,
    "Delete": 0x2E,
    "Home": 0x24,
    "End": 0x23,
    "PageUp": 0x21,
    "PageDown": 0x22,
    "[": 0xDB,
    "]": 0xDD,
    "-": 0xBD,
    "=": 0xBB,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "\\": 0xDC,
    "`": 0xC0,
    "Num0": 0x60,
    "Num1": 0x61,
    "Num2": 0x62,
    "Num3": 0x63,
    "Num4": 0x64,
    "Num5": 0x65,
    "Num6": 0x66,
    "Num7": 0x67,
    "Num8": 0x68,
    "Num9": 0x69,
    "Num+": 0x6B,
    "Num-": 0x6D,
    "Num*": 0x6A,
    "Num/": 0x6F,
}

# Case-insensitive lookup helper
_KEY_ALIAS: Dict[str, str] = {k.lower(): k for k in KEY_TO_VK}
_KEY_ALIAS.update(
    {
        "bracketleft": "[",
        "bracketright": "]",
        "minus": "-",
        "equal": "=",
        "plus": "=",
        "semicolon": ";",
        "apostrophe": "'",
        "comma": ",",
        "period": ".",
        "slash": "/",
        "backslash": "\\",
        "grave": "`",
        "return": "Enter",
        "prior": "PageUp",
        "next": "PageDown",
        "kp_0": "Num0",
        "kp_1": "Num1",
        "kp_2": "Num2",
        "kp_3": "Num3",
        "kp_4": "Num4",
        "kp_5": "Num5",
        "kp_6": "Num6",
        "kp_7": "Num7",
        "kp_8": "Num8",
        "kp_9": "Num9",
        "kp_add": "Num+",
        "kp_subtract": "Num-",
        "kp_multiply": "Num*",
        "kp_divide": "Num/",
    }
)

_MOD_MAP: Dict[str, Tuple[str, int]] = {
    "ctrl": ("Ctrl", MOD_CONTROL),
    "control": ("Ctrl", MOD_CONTROL),
    "alt": ("Alt", MOD_ALT),
    "shift": ("Shift", MOD_SHIFT),
    "win": ("Win", MOD_WIN),
    "super": ("Win", MOD_WIN),
}

_MOD_ORDER = {"Ctrl": 0, "Alt": 1, "Shift": 2, "Win": 3}

# Bare modifier keysyms in Tkinter to ignore while waiting for the main key
_TK_MODIFIER_KEYSYMS = {
    "Control_L",
    "Control_R",
    "Alt_L",
    "Alt_R",
    "Shift_L",
    "Shift_R",
    "Super_L",
    "Super_R",
    "Win_L",
    "Win_R",
    "Meta_L",
    "Meta_R",
}


def merge_hotkeys(saved: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Merge user-saved hotkey map with defaults so all actions always have valid entries."""
    merged = dict(DEFAULT_HOTKEYS)
    if saved:
        for action in merged:
            if action in saved and isinstance(saved[action], str):
                merged[action] = saved[action].strip()
    return merged


def parse_hotkey(hotkey_str: str) -> Optional[Tuple[int, int, str]]:
    """Parse a hotkey string (e.g. 'Ctrl+Alt+Up') into `(win32_modifiers, vk_code, canonical_str)`.

    Returns None if the string is empty or invalid.
    """
    raw = (hotkey_str or "").strip()
    if not raw:
        return None

    # Handle literal '+' key like 'Alt+Num+' cleanly
    tokens: List[str] = []
    if raw.endswith("++"):
        tokens = [t for t in raw[:-1].split("+") if t]
        tokens.append("=")
    else:
        tokens = [t.strip() for t in raw.split("+") if t.strip()]

    if not tokens:
        return None

    mods_mask = MOD_NOREPEAT
    mod_names: List[str] = []
    main_key: Optional[str] = None

    for tok in tokens:
        low = tok.lower()
        if low in _MOD_MAP:
            canon_mod, bit = _MOD_MAP[low]
            if canon_mod not in mod_names:
                mod_names.append(canon_mod)
            mods_mask |= bit
        elif low in _KEY_ALIAS:
            main_key = _KEY_ALIAS[low]
        else:
            return None

    if main_key is None:
        return None

    mod_names.sort(key=lambda m: _MOD_ORDER[m])
    canonical = "+".join([*mod_names, main_key])
    return mods_mask, KEY_TO_VK[main_key], canonical


def tk_event_to_hotkey(event) -> Optional[str]:
    """Convert a Tkinter KeyPress event into a canonical hotkey string (or None if modifier-only)."""
    keysym = getattr(event, "keysym", "")
    if not keysym or keysym in _TK_MODIFIER_KEYSYMS or keysym == "Escape":
        return None

    canon_key = _KEY_ALIAS.get(keysym.lower())
    if canon_key is None:
        return None

    state = int(getattr(event, "state", 0))
    mods: List[str] = []
    # Tkinter modifier bitmasks on Windows: Shift=0x0001, Ctrl=0x0004, Alt=0x20000 (or 0x0008 on X11)
    if state & 0x0004:
        mods.append("Ctrl")
    if (state & 0x20000) or (state & 0x0008):
        mods.append("Alt")
    if state & 0x0001:
        mods.append("Shift")

    mods.sort(key=lambda m: _MOD_ORDER[m])
    return "+".join([*mods, canon_key])
