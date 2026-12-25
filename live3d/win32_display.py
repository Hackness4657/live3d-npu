"""Zero-GPU Windows Display Presenter & Win32 Monitor/Window Enumeration.

Uses native Win32 GDI (`StretchDIBits`) via ctypes to present NPU-synthesized
Full-SBS frames directly onto the XREAL Aura extended display with 0% GPU compute
usage and zero OpenGL/GLFW dependencies.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np


@dataclass
class MonitorInfo:
    index: int       # 1-based index (matches WGC monitor_index)
    x: int
    y: int
    width: int
    height: int
    is_primary: bool

    @property
    def label(self) -> str:
        tags = []
        if self.is_primary:
            tags.append("Primary")
        if self.width >= 3840 and self.height == 2160:
            tags.append("4K / ZIMO M1 Half-SBS")
        elif self.width >= 3840 and self.height in (1080, 1200):
            tags.append("XREAL Aura Full-SBS")
        suffix = f" ({', '.join(tags)})" if tags else ""
        return f"[{self.index}] {self.width}x{self.height} @ ({self.x},{self.y}){suffix}"


def list_monitors() -> List[MonitorInfo]:
    """Enumerate all connected Windows monitors using Win32 EnumDisplayMonitors."""
    if sys.platform != "win32":
        return [MonitorInfo(index=1, x=0, y=0, width=1920, height=1080, is_primary=True)]

    user32 = ctypes.windll.user32
    # Enable Per-Monitor DPI awareness so resolutions report real physical pixels (e.g. 3840x2160)
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    monitors: List[MonitorInfo] = []
    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )

    def _cb(hmon, hdc, lprect, lparam):
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            monitors.append(
                MonitorInfo(
                    index=len(monitors) + 1,
                    x=r.left,
                    y=r.top,
                    width=r.right - r.left,
                    height=r.bottom - r.top,
                    is_primary=bool(mi.dwFlags & 1),
                )
            )
        return True

    user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(_cb), 0)
    return monitors or [MonitorInfo(index=1, x=0, y=0, width=1920, height=1080, is_primary=True)]


def list_visible_windows() -> List[str]:
    """Enumerate visible top-level window titles on Windows for WGC window picker."""
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32
    titles: List[str] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and title not in ("Program Manager", "Live 3D Aura (Pure NPU)"):
            titles.append(title)
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return list(dict.fromkeys(titles))


class Win32BorderlessPresenter:
    """Zero-GPU borderless fullscreen window on Windows using native GDI StretchDIBits.

    Automatically sets `WDA_EXCLUDEFROMCAPTURE` (Windows 10 2004+ / Windows 11) so the
    3D overlay is invisible to WGC/DXGI capture (enabling single-monitor ZIMO M1 usage
    with zero hall-of-mirrors feedback). Optionally supports `click_through=True` so
    mouse/keyboard input passes directly to the underlying game or browser.
    """

    def __init__(
        self,
        monitor: MonitorInfo,
        title: str = "Live 3D Aura (Pure NPU)",
        windowed_preview: bool = False,
        click_through: bool = False,
        on_key: Optional[Callable[[int], None]] = None,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32BorderlessPresenter only runs on Windows.")

        self.user32 = ctypes.windll.user32
        self.gdi32 = ctypes.windll.gdi32
        self.kernel32 = ctypes.windll.kernel32
        self.on_key = on_key
        self.closed = False

        WS_POPUP = 0x80000000
        WS_VISIBLE = 0x10000000
        WS_OVERLAPPEDWINDOW = 0x00CF0000
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        LWA_ALPHA = 0x00000002
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        WM_DESTROY = 0x0002
        WM_CLOSE = 0x0010
        WM_KEYDOWN = 0x0100
        CS_HREDRAW = 0x0002
        CS_VREDRAW = 0x0001
        COLORONCOLOR = 3

        WNDPROC = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HICON),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        self._bmi = BITMAPINFOHEADER()
        self._bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self._bmi.biPlanes = 1
        self._bmi.biBitCount = 24
        self._bmi.biCompression = 0  # BI_RGB

        def _wnd_proc(hwnd, msg, wparam, lparam):
            if msg == WM_KEYDOWN:
                if self.on_key is not None:
                    self.on_key(int(wparam))
                return 0
            if msg in (WM_CLOSE, WM_DESTROY):
                self.closed = True
                self.user32.PostQuitMessage(0)
                return 0
            return self.user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wnd_proc_ref = WNDPROC(_wnd_proc)
        hinstance = self.kernel32.GetModuleHandleW(None)
        class_name = f"Live3DAuraNPU_{id(self)}"

        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.style = CS_HREDRAW | CS_VREDRAW
        wc.lpfnWndProc = self._wnd_proc_ref
        wc.hInstance = hinstance
        wc.hbrBackground = self.gdi32.GetStockObject(4)  # BLACK_BRUSH
        wc.lpszClassName = class_name
        self.user32.RegisterClassExW(ctypes.byref(wc))

        if windowed_preview:
            style = WS_OVERLAPPEDWINDOW | WS_VISIBLE
            ex_style = 0
            x, y = monitor.x + 80, monitor.y + 80
            w, h = min(1280, monitor.width - 160), min(720, monitor.height - 160)
        else:
            style = WS_POPUP | WS_VISIBLE
            ex_style = WS_EX_TOPMOST
            if click_through:
                ex_style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
            x, y, w, h = monitor.x, monitor.y, monitor.width, monitor.height

        self.hwnd = self.user32.CreateWindowExW(
            ex_style, class_name, title, style, x, y, w, h, 0, 0, hinstance, 0
        )
        if click_through and not windowed_preview:
            self.user32.SetLayeredWindowAttributes(self.hwnd, 0, 255, LWA_ALPHA)
        # Hide this 3D overlay window from WGC / DXGI capture to prevent infinite mirror feedback
        try:
            self.user32.SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

        # In non-click-through fullscreen mode, hide OS single 2D cursor so ZIMO M1 doesn't split it
        self._hid_cursor = False
        if not click_through and not windowed_preview:
            self.user32.ShowCursor(False)
            self._hid_cursor = True

        self._monitor = monitor
        self.hdc = self.user32.GetDC(self.hwnd)
        self.gdi32.SetStretchBltMode(self.hdc, COLORONCOLOR)
        self._msg = wintypes.MSG()
        self._rect = wintypes.RECT()
        self._pt = wintypes.POINT()

    def get_cursor_norm(self) -> Optional[tuple[float, float]]:
        """Return cursor position normalized to (0..1, 0..1) on the output monitor, or None."""
        if self.user32.GetCursorPos(ctypes.byref(self._pt)):
            m = self._monitor
            nx = (self._pt.x - m.x) / max(1, m.width)
            ny = (self._pt.y - m.y) / max(1, m.height)
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                return (nx, ny)
        return None

    def poll_events(self) -> bool:
        """Process pending Win32 messages. Returns False if window should close."""
        PM_REMOVE = 0x0001
        while self.user32.PeekMessageW(ctypes.byref(self._msg), 0, 0, 0, PM_REMOVE):
            if self._msg.message == 0x0012:  # WM_QUIT
                self.closed = True
                return False
            self.user32.TranslateMessage(ctypes.byref(self._msg))
            self.user32.DispatchMessageW(ctypes.byref(self._msg))
        return not self.closed

    def present(self, bgr_uint8: np.ndarray) -> None:
        """Blit BGR uint8 image to window using native GDI StretchDIBits (0% GPU compute)."""
        if self.closed:
            return
        src_h, src_w, _ = bgr_uint8.shape
        # Win32 24-bit DIB requires each scanline to be 4-byte aligned
        stride = src_w * 3
        if stride % 4 != 0:
            pad = 4 - (stride % 4)
            padded = np.pad(bgr_uint8.reshape(src_h, stride), ((0, 0), (0, pad)), mode="constant")
            buf = np.ascontiguousarray(padded)
        else:
            buf = np.ascontiguousarray(bgr_uint8)

        self.user32.GetClientRect(self.hwnd, ctypes.byref(self._rect))
        dst_w = max(1, self._rect.right - self._rect.left)
        dst_h = max(1, self._rect.bottom - self._rect.top)

        self._bmi.biWidth = src_w
        self._bmi.biHeight = -src_h  # negative height = top-down DIB (no vertical flip!)

        SRCCOPY = 0x00CC0020
        DIB_RGB_COLORS = 0
        self.gdi32.StretchDIBits(
            self.hdc,
            0, 0, dst_w, dst_h,
            0, 0, src_w, src_h,
            buf.ctypes.data,
            ctypes.byref(self._bmi),
            DIB_RGB_COLORS,
            SRCCOPY,
        )

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if getattr(self, "_hid_cursor", False):
                self.user32.ShowCursor(True)
                self._hid_cursor = False
            self.user32.ReleaseDC(self.hwnd, self.hdc)
            self.user32.DestroyWindow(self.hwnd)


class MultiGlobalHotkeyListener:
    """System-wide Windows multi-hotkey listener via Win32 RegisterHotKey.

    Registers any set of `{action_name: hotkey_str}` globally so every user-bound
    action works even when keyboard focus is inside a fullscreen game or browser.
    """

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012

    def __init__(
        self,
        bindings: dict[str, str],
        on_action: Callable[[str], None],
        id_offset: int = 1,
    ) -> None:
        self._bindings = dict(bindings)
        self._on_action = on_action
        self._id_offset = id_offset
        self._thread_id: Optional[int] = None
        self._running = False
        self._thread = None
        self.failed_bindings: dict[str, str] = {}

    def start(self) -> None:
        if sys.platform != "win32" or self._running:
            return
        import threading

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        from live3d.hotkeys import parse_hotkey

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        id_to_action: dict[int, str] = {}
        next_id = self._id_offset
        self.failed_bindings = {}

        for action, hk_str in self._bindings.items():
            parsed = parse_hotkey(hk_str)
            if parsed is None:
                continue
            mods, vk, canon = parsed
            ok = user32.RegisterHotKey(None, next_id, mods, vk)
            if ok:
                id_to_action[next_id] = action
                next_id += 1
            else:
                self.failed_bindings[action] = canon
                print(f"[Hotkey] Warning: Could not register '{canon}' for {action} (already in use?).")

        if not id_to_action:
            self._running = False
            return

        msg = wintypes.MSG()
        try:
            while self._running:
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == self.WM_HOTKEY:
                    action = id_to_action.get(int(msg.wParam))
                    if action is not None:
                        try:
                            self._on_action(action)
                        except Exception as exc:
                            print(f"[Hotkey] Action '{action}' error: {exc}")
        finally:
            for hk_id in id_to_action:
                user32.UnregisterHotKey(None, hk_id)
            self._running = False

    def stop(self) -> None:
        if sys.platform != "win32":
            return
        self._running = False
        if self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class GlobalHotkeyListener(MultiGlobalHotkeyListener):
    """Single-hotkey convenience wrapper around MultiGlobalHotkeyListener (default: Alt+G)."""

    def __init__(
        self,
        callback: Callable[[], None],
        hotkey: str = "Alt+G",
        hotkey_id: int = 1,
    ) -> None:
        super().__init__(
            bindings={"toggle_live": hotkey},
            on_action=lambda _act: callback(),
            id_offset=hotkey_id,
        )

