"""Windows Single-Instance Guard, Startup Registry, Settings, and Localized System Tray."""
from __future__ import annotations

import ctypes
import json
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from live3d.i18n import add_language_listener, remove_language_listener, tr
from live3d.runtime_paths import get_app_data_dir, is_frozen

STARTUP_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_APP_NAME = "Live3DAuraNPU"

_MUTEX_NAME = "Local\\Live3DAuraNPU_SingleInstanceMutex"
_EVENT_NAME = "Local\\Live3DAuraNPU_ShowWindowEvent"


class SingleInstanceGuard:
    """Ensures only one consumer GUI/Tray instance runs; second launch brings existing UI forward."""

    def __init__(self) -> None:
        self._mutex = None
        self._event = None
        self._watching = False
        self._thread: Optional[threading.Thread] = None

    def try_acquire_primary(self, on_second_instance: Optional[Callable[[], None]] = None) -> bool:
        """Return True if this is the primary instance; False if another instance was awakened."""
        if sys.platform != "win32":
            return True

        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateEventW.restype = wintypes.HANDLE
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.SetEvent.argtypes = [wintypes.HANDLE]
        kernel32.SetEvent.restype = wintypes.BOOL
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        ERROR_ALREADY_EXISTS = 183

        self._event = kernel32.CreateEventW(None, False, False, _EVENT_NAME)
        self._mutex = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
        last_err = kernel32.GetLastError()

        if last_err == ERROR_ALREADY_EXISTS:
            if self._event:
                kernel32.SetEvent(self._event)
                kernel32.CloseHandle(self._event)
                self._event = None
            if self._mutex:
                kernel32.CloseHandle(self._mutex)
                self._mutex = None
            return False

        if on_second_instance is not None:
            self.set_on_second_instance(on_second_instance)
        return True

    def set_on_second_instance(self, callback: Callable[[], None]) -> None:
        """Attach or update the callback invoked when a second `.exe` launch is detected."""
        if sys.platform != "win32" or not self._event or self._watching:
            return
        self._watching = True
        self._thread = threading.Thread(
            target=self._watch_event_loop, args=(callback,), daemon=True
        )
        self._thread.start()

    def _watch_event_loop(self, callback: Callable[[], None]) -> None:
        kernel32 = ctypes.windll.kernel32
        WAIT_OBJECT_0 = 0x00000000
        while self._watching and self._event:
            res = kernel32.WaitForSingleObject(self._event, 400)
            if res == WAIT_OBJECT_0 and self._watching:
                try:
                    callback()
                except Exception:
                    pass

    def release(self) -> None:
        self._watching = False
        if sys.platform != "win32":
            return
        kernel32 = ctypes.windll.kernel32
        if self._event:
            try:
                kernel32.SetEvent(self._event)
                kernel32.CloseHandle(self._event)
            except Exception:
                pass
            self._event = None
        if self._mutex:
            try:
                kernel32.CloseHandle(self._mutex)
            except Exception:
                pass
            self._mutex = None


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
    except (FileNotFoundError, OSError):
        return False


def set_startup_enabled(enable: bool, main_script: Optional[Path] = None) -> bool:
    """Enable or disable auto-start with Windows (HKCU Run, no admin rights required)."""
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
    """Programmatically draw a crisp 64x64 3D-glasses icon."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bg = (16, 185, 129, 255) if active else (30, 41, 59, 255)
    draw.rounded_rectangle((4, 4, 60, 60), radius=14, fill=bg, outline=(56, 189, 248, 255), width=2)

    draw.rounded_rectangle((10, 22, 29, 42), radius=5, fill=(239, 68, 68, 255), outline=(255, 255, 255, 255), width=2)
    draw.rounded_rectangle((35, 22, 54, 42), radius=5, fill=(14, 165, 233, 255), outline=(255, 255, 255, 255), width=2)
    draw.line((29, 29, 35, 29), fill=(255, 255, 255, 255), width=3)
    return img


class SystemTrayController:
    """Multi-language Windows System Tray icon with Start/Stop, Scene Profiles, Open UI, and Quit."""

    def __init__(
        self,
        on_toggle_live: Callable[[], None],
        on_show_window: Callable[[], None],
        on_quit: Callable[[], None],
        is_running_fn: Callable[[], bool],
        toggle_hotkey: str = "Alt+G",
        get_profile_fn: Optional[Callable[[], str]] = None,
        on_select_profile: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._on_toggle_live = on_toggle_live
        self._on_show_window = on_show_window
        self._on_quit = on_quit
        self._is_running_fn = is_running_fn
        self._toggle_hotkey = toggle_hotkey or tr("not_set")
        self._get_profile_fn = get_profile_fn or (lambda: "desktop")
        self._on_select_profile = on_select_profile
        self._icon = None
        self._thread: Optional[threading.Thread] = None
        add_language_listener(self._on_lang_changed)

    def _on_lang_changed(self, _lang: str) -> None:
        self.refresh()

    def set_toggle_hotkey(self, hotkey: str) -> None:
        self._toggle_hotkey = hotkey or tr("not_set")
        self.refresh()

    def refresh(self) -> None:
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

        items = [
            pystray.MenuItem(
                lambda _: (
                    tr("tray_stop", hk=self._toggle_hotkey)
                    if self._is_running_fn()
                    else tr("tray_start", hk=self._toggle_hotkey)
                ),
                lambda icon, item: self._on_toggle_live(),
            ),
            pystray.MenuItem(
                lambda _: tr("tray_open_ui"),
                lambda icon, item: self._on_show_window(),
                default=True,
            ),
        ]

        if self._on_select_profile is not None:
            prof_cb = self._on_select_profile
            profile_submenu = pystray.Menu(
                pystray.MenuItem(
                    lambda _: tr("profile_desktop"),
                    lambda icon, item: prof_cb("desktop"),
                    checked=lambda _: self._get_profile_fn() == "desktop",
                    radio=True,
                ),
                pystray.MenuItem(
                    lambda _: tr("profile_cinema"),
                    lambda icon, item: prof_cb("cinema"),
                    checked=lambda _: self._get_profile_fn() == "cinema",
                    radio=True,
                ),
                pystray.MenuItem(
                    lambda _: tr("profile_gaming"),
                    lambda icon, item: prof_cb("gaming"),
                    checked=lambda _: self._get_profile_fn() == "gaming",
                    radio=True,
                ),
            )
            items.append(pystray.MenuItem(lambda _: tr("tray_profiles"), profile_submenu))

        items.extend(
            [
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(lambda _: tr("tray_quit"), lambda icon, item: self._on_quit()),
            ]
        )

        self._icon = pystray.Icon(
            "Live3DAuraNPU",
            _create_tray_icon_image(active=False),
            f"Live 3D NPU — {tr('tray_start', hk=self._toggle_hotkey)}",
            pystray.Menu(*items),
        )
        self._thread = threading.Thread(target=self._icon.run, daemon=True)
        self._thread.start()

    def set_active(self, active: bool) -> None:
        if self._icon is None:
            return
        try:
            self._icon.icon = _create_tray_icon_image(active=active)
            status_txt = (
                tr("tray_stop", hk=self._toggle_hotkey)
                if active
                else tr("tray_start", hk=self._toggle_hotkey)
            )
            self._icon.title = f"Live 3D NPU — {status_txt}"
            self._icon.update_menu()
        except Exception:
            pass

    def stop(self) -> None:
        remove_language_listener(self._on_lang_changed)
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
