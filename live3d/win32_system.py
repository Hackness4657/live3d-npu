"""Windows Startup Registry, JSON Settings Persistence, and System Tray Controller."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from live3d.runtime_paths import get_app_data_dir, is_frozen

STARTUP_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_APP_NAME = "Live3DAuraNPU"


def get_settings_path() -> Path:
    return get_app_data_dir() / "settings.json"


def is_startup_enabled() -> bool:
    """Return True if Live 3D NPU is registered in HKCU Run."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP_REG_PATH, 0, winreg.KEY_READ) as key:
            winreg.QueryValueEx(key, STARTUP_APP_NAME)
            return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def set_startup_enabled(enable: bool, main_script: Optional[Path] = None) -> bool:
    """Enable or disable auto-start with Windows (HKCU Run, no admin rights required).

    When running as a packaged `.exe`, registers `"Live3D-NPU.exe" --minimized`.
    When running from Python source, uses `pythonw.exe` to avoid flashing a console window.
    """
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, STARTUP_REG_PATH, 0, winreg.KEY_SET_VALUE
        ) as key:
            if enable:
                exe = Path(sys.executable).resolve()
                if is_frozen():
                    cmd = f'"{exe}" --minimized'
                else:
                    script = (
                        main_script or (Path(__file__).resolve().parent.parent / "main.py")
                    ).resolve()
                    pythonw = exe.with_name("pythonw.exe")
                    launcher_exe = pythonw if pythonw.exists() else exe
                    cmd = f'"{launcher_exe}" "{script}" --minimized'
                winreg.SetValueEx(key, STARTUP_APP_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, STARTUP_APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError as exc:
        print(f"[Startup] Registry update failed: {exc}")
        return False


def load_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted user settings from JSON."""
    target = path or get_settings_path()
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(data: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Save user settings to JSON."""
    target = path or get_settings_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[Settings] Could not save {target}: {exc}")


def _create_tray_icon_image(active: bool = False):
    """Programmatically draw a crisp 64x64 3D-glasses icon (no external .ico file required)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded background badge
    bg = (24, 160, 110, 255) if active else (36, 42, 56, 255)
    draw.rounded_rectangle((4, 4, 60, 60), radius=14, fill=bg, outline=(120, 220, 255, 255), width=2)

    # Stylized AR glasses silhouette (left/right lenses)
    draw.rounded_rectangle((10, 22, 29, 42), radius=5, fill=(235, 75, 95, 255), outline=(255, 255, 255, 255), width=2)
    draw.rounded_rectangle((35, 22, 54, 42), radius=5, fill=(65, 195, 245, 255), outline=(255, 255, 255, 255), width=2)
    draw.line((29, 29, 35, 29), fill=(255, 255, 255, 255), width=3)
    return img


class SystemTrayController:
    """Windows System Tray icon with live Start/Stop, Open UI, and Quit actions."""

    def __init__(
        self,
        on_toggle_live: Callable[[], None],
        on_show_window: Callable[[], None],
        on_quit: Callable[[], None],
        is_running_fn: Callable[[], bool],
        toggle_hotkey: str = "Alt+G",
    ) -> None:
        self._on_toggle_live = on_toggle_live
        self._on_show_window = on_show_window
        self._on_quit = on_quit
        self._is_running_fn = is_running_fn
        self._toggle_hotkey = toggle_hotkey or "未設定"
        self._icon = None
        self._thread: Optional[threading.Thread] = None

    def set_toggle_hotkey(self, hotkey: str) -> None:
        self._toggle_hotkey = hotkey or "未設定"
        if self._icon is not None:
            try:
                self.set_active(self._is_running_fn())
            except Exception:
                pass

    def start(self) -> None:
        if self._icon is not None:
            return
        try:
            import pystray
        except ImportError:
            print("[Tray] pystray/pillow not installed; system tray disabled.")
            return

        menu = pystray.Menu(
            pystray.MenuItem(
                lambda _: (
                    f"停止 Live 3D ({self._toggle_hotkey})"
                    if self._is_running_fn()
                    else f"啟動 Live 3D ({self._toggle_hotkey})"
                ),
                lambda icon, item: self._on_toggle_live(),
            ),
            pystray.MenuItem(
                "開啟設定視窗",
                lambda icon, item: self._on_show_window(),
                default=True,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("結束程式 (Quit)", lambda icon, item: self._on_quit()),
        )

        self._icon = pystray.Icon(
            "Live3DAuraNPU",
            _create_tray_icon_image(active=False),
            f"Live 3D Aura (Pure NPU) — {self._toggle_hotkey} 開始/停止",
            menu,
        )
        self._thread = threading.Thread(target=self._icon.run, daemon=True)
        self._thread.start()

    def set_active(self, active: bool) -> None:
        if self._icon is None:
            return
        try:
            self._icon.icon = _create_tray_icon_image(active=active)
            self._icon.title = (
                f"Live 3D Aura (執行中) — {self._toggle_hotkey} 離開"
                if active
                else f"Live 3D Aura (待命) — {self._toggle_hotkey} 啟動"
            )
            self._icon.update_menu()
        except Exception:
            pass

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
