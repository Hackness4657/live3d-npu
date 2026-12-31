"""Zero-GPU Windows Display Presenter, Source-Rect Cursor Mapper & Crash-Safe Cursor Cloak.

Uses native Win32 GDI (`StretchDIBits`) via ctypes to present NPU-synthesized
Half-SBS / Full-SBS frames directly onto ZONDISION ZIMO M1 or XREAL Aura displays
with 0% GPU compute usage, flicker-free `WM_ERASEBKGND`, 1:1 source-capture cursor
mapping, and an optional crash-proof watchdog-protected system cursor cloak.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

# Standard Win32 OCR_* system cursor IDs
_OCR_CURSOR_IDS = (
    32512,  # OCR_NORMAL (Arrow)
    32513,  # OCR_IBEAM
    32514,  # OCR_WAIT
    32515,  # OCR_CROSS
    32516,  # OCR_UP
    32642,  # OCR_SIZENWSE
    32643,  # OCR_SIZENESW
    32644,  # OCR_SIZEWE
    32645,  # OCR_SIZENS
    32646,  # OCR_SIZEALL
    32648,  # OCR_NO
    32649,  # OCR_HAND
    32650,  # OCR_APPSTARTING
)
SPI_SETCURSORS = 0x0057
_LRESULT = ctypes.c_ssize_t
_WIN32_CONFIGURED = False


def _configure_win32_api() -> None:
    """Declare strict 64-bit argtypes/restype for every Win32 ctypes call.

    Without explicit argtypes/restype, ctypes defaults ints to 32-bit c_int, which
    causes `OverflowError: int too long to convert` whenever a 64-bit pointer or
    handle (e.g. numpy buffer address > 4GB passed to StretchDIBits) is used on x64 Windows.
    """
    global _WIN32_CONFIGURED
    if _WIN32_CONFIGURED or sys.platform != "win32":
        return
    _WIN32_CONFIGURED = True

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32

    # --- kernel32 ---
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    # --- gdi32 ---
    gdi32.GetStockObject.argtypes = [ctypes.c_int]
    gdi32.GetStockObject.restype = wintypes.HGDIOBJ
    gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.SetStretchBltMode.restype = ctypes.c_int
    gdi32.StretchDIBits.argtypes = [
        wintypes.HDC,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.LPCVOID,
        wintypes.LPCVOID,
        wintypes.UINT,
        wintypes.DWORD,
    ]
    gdi32.StretchDIBits.restype = ctypes.c_int
    gdi32.SetDIBitsToDevice.argtypes = [
        wintypes.HDC,
        ctypes.c_int, ctypes.c_int, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT,
        wintypes.LPCVOID,
        wintypes.LPCVOID,
        wintypes.UINT,
    ]
    gdi32.SetDIBitsToDevice.restype = ctypes.c_int
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        wintypes.LPCVOID,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int, ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL

    # --- user32 ---
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.DefWindowProcW.restype = _LRESULT
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.SetLayeredWindowAttributes.argtypes = [
        wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD
    ]
    user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    try:
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    except AttributeError:
        pass
    user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.ShowCursor.argtypes = [wintypes.BOOL]
    user32.ShowCursor.restype = ctypes.c_int
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT
    ]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT
    ]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = _LRESULT
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.PostQuitMessage.restype = None
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL
    user32.SystemParametersInfoW.argtypes = [
        wintypes.UINT, wintypes.UINT, wintypes.LPVOID, wintypes.UINT
    ]
    user32.SystemParametersInfoW.restype = wintypes.BOOL
    user32.CreateCursor.argtypes = [
        wintypes.HINSTANCE, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.LPCVOID, wintypes.LPCVOID,
    ]
    user32.CreateCursor.restype = wintypes.HANDLE
    user32.CopyIcon.argtypes = [wintypes.HANDLE]
    user32.CopyIcon.restype = wintypes.HANDLE
    user32.SetSystemCursor.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    user32.SetSystemCursor.restype = wintypes.BOOL
    user32.DestroyCursor.argtypes = [wintypes.HANDLE]
    user32.DestroyCursor.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.UpdateWindow.argtypes = [wintypes.HWND]
    user32.UpdateWindow.restype = wintypes.BOOL
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.RegisterClassExW.argtypes = [ctypes.c_void_p]
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    user32.UnregisterClassW.restype = wintypes.BOOL
    if hasattr(user32, "GetWindowLongPtrW"):
        user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    if hasattr(user32, "SetWindowLongPtrW"):
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG
    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    user32.SetWindowLongW.restype = wintypes.LONG


_configure_win32_api()


def restore_system_cursors() -> None:
    """Immediately restore all Windows system cursors from the active OS cursor scheme."""
    if sys.platform != "win32":
        return
    _configure_win32_api()
    try:
        ctypes.windll.user32.SystemParametersInfoW(SPI_SETCURSORS, 0, None, 0)
    except Exception:
        pass


def run_cursor_watchdog_cli(parent_pid: int) -> int:
    """Watchdog subprocess (`--cursor-watchdog <pid>`): restores OS cursors if parent crashes."""
    if sys.platform != "win32" or parent_pid <= 0:
        return 0
    _configure_win32_api()
    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(parent_pid))
    if handle:
        try:
            kernel32.WaitForSingleObject(handle, INFINITE)
        finally:
            kernel32.CloseHandle(handle)
    restore_system_cursors()
    return 0


class SystemCursorCloak:
    """Crash-safe Windows 2D hardware cursor hider for single-monitor Click-Through 3D mode.

    On glasses-free Half-SBS monitors like ZIMO M1, Windows' native 2D hardware cursor sits
    above a click-through window and gets optically split into 2 cursors. When enabled by the
    user, this replaces standard OS cursors with a 16x16 transparent cursor while spawning an
    out-of-process watchdog that calls `SPI_SETCURSORS` if the app ever terminates unexpectedly.
    """

    def __init__(self) -> None:
        self._active = False
        self._watchdog_started = False

    @property
    def active(self) -> bool:
        return self._active

    def _ensure_watchdog(self) -> None:
        if self._watchdog_started or sys.platform != "win32":
            return
        from live3d.runtime_paths import is_frozen

        pid_str = str(os.getpid())
        if is_frozen():
            cmd = [sys.executable, "--cursor-watchdog", pid_str]
        else:
            main_py = Path(__file__).resolve().parent.parent / "main.py"
            cmd = [sys.executable, str(main_py), "--cursor-watchdog", pid_str]
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen(cmd, creationflags=flags, close_fds=True)
            self._watchdog_started = True
        except Exception as exc:
            print(f"[CursorCloak] Watchdog spawn note: {exc}")

    def enable(self) -> None:
        if sys.platform != "win32" or self._active:
            return
        self._ensure_watchdog()
        user32 = ctypes.windll.user32
        # 16x16 monochrome transparent cursor: AND mask = all 1s (0xFF), XOR mask = all 0s (0x00)
        and_mask = (ctypes.c_ubyte * 32)(*([0xFF] * 32))
        xor_mask = (ctypes.c_ubyte * 32)(*([0x00] * 32))
        hcur = user32.CreateCursor(0, 0, 0, 16, 16, ctypes.byref(and_mask), ctypes.byref(xor_mask))
        if not hcur:
            return
        try:
            for cid in _OCR_CURSOR_IDS:
                copy_h = user32.CopyIcon(hcur)
                if copy_h:
                    user32.SetSystemCursor(copy_h, cid)
            self._active = True
            atexit.register(restore_system_cursors)
        finally:
            user32.DestroyCursor(hcur)

    def disable(self) -> None:
        if not self._active:
            return
        self._active = False
        restore_system_cursors()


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
    own_pid = os.getpid()
    titles: List[str] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == own_pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and title not in ("Program Manager", "Windows Input Experience"):
            titles.append(title)
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return list(dict.fromkeys(titles))


class Win32BorderlessPresenter:
    """Zero-GPU borderless fullscreen window on Windows using native GDI StretchDIBits."""

    def __init__(
        self,
        monitor: MonitorInfo,
        title: str = "Live 3D Aura (Pure NPU)",
        windowed_preview: bool = False,
        click_through: bool = False,
        output_mode: str = "half_sbs",
        on_key: Optional[Callable[[int], None]] = None,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32BorderlessPresenter only runs on Windows.")

        self.user32 = ctypes.windll.user32
        self.gdi32 = ctypes.windll.gdi32
        self.kernel32 = ctypes.windll.kernel32
        self.on_key = on_key
        self.closed = False
        self._windowed_preview = bool(windowed_preview)
        self._click_through = bool(click_through) and not self._windowed_preview
        self._class_name = f"Live3DAuraNPU_{id(self)}"
        self._hinstance = self.kernel32.GetModuleHandleW(None)

        WS_POPUP = 0x80000000
        WS_VISIBLE = 0x10000000
        WS_OVERLAPPEDWINDOW = 0x00CF0000
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        WM_DESTROY = 0x0002
        WM_CLOSE = 0x0010
        WM_ERASEBKGND = 0x0014
        WM_MOUSEACTIVATE = 0x0021
        WM_NCHITTEST = 0x0084
        WM_KEYDOWN = 0x0100
        HTTRANSPARENT = -1
        MA_NOACTIVATE = 3
        SW_SHOWNOACTIVATE = 4
        SW_SHOW = 5
        CS_HREDRAW = 0x0002
        CS_VREDRAW = 0x0001
        CS_OWNDC = 0x0020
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
        self._bmi.biBitCount = 32
        self._bmi.biCompression = 0  # BI_RGB

        def _wnd_proc(hwnd, msg, wparam, lparam):
            if msg == WM_ERASEBKGND:
                return 1  # Suppress GDI background erase flicker
            if self._click_through:
                if msg == WM_NCHITTEST:
                    return HTTRANSPARENT  # Guarantee kernel hit-testing passes straight through
                if msg == WM_MOUSEACTIVATE:
                    return MA_NOACTIVATE  # Never steal focus from game/desktop underneath
            if msg == WM_KEYDOWN:
                if self.on_key is not None:
                    self.on_key(int(wparam))
                return 0
            if msg in (WM_CLOSE, WM_DESTROY):
                self.closed = True
                return 0
            return self.user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wnd_proc_ref = WNDPROC(_wnd_proc)
        hinstance = self._hinstance
        class_name = self._class_name

        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC
        wc.lpfnWndProc = self._wnd_proc_ref
        wc.hInstance = hinstance
        wc.hbrBackground = self.gdi32.GetStockObject(4)  # BLACK_BRUSH
        wc.lpszClassName = class_name
        self.user32.RegisterClassExW(ctypes.byref(wc))

        if self._windowed_preview:
            style = WS_OVERLAPPEDWINDOW | WS_VISIBLE
            ex_style = 0
            x, y = monitor.x + 80, monitor.y + 80
            if output_mode == "full_sbs":
                w = min(1440, max(640, monitor.width - 160))
                h = int(round(w * 10 / 32))
            else:
                w = min(1280, max(640, monitor.width - 160))
                h = int(round(w * 9 / 16))
        else:
            # Create borderless fullscreen window hidden first, apply layered/click-through styles
            # and SetLayeredWindowAttributes BEFORE showing with SW_SHOWNOACTIVATE so Windows 11 DWM
            # registers the transparent hit-test state cleanly without ever stealing foreground focus.
            style = WS_POPUP
            ex_style = WS_EX_TOPMOST | WS_EX_TOOLWINDOW
            if self._click_through:
                ex_style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
            x, y, w, h = monitor.x, monitor.y, monitor.width, monitor.height

        self.hwnd = self.user32.CreateWindowExW(
            ex_style, class_name, title, style, x, y, w, h, None, None, hinstance, None
        )
        if not self.hwnd:
            raise RuntimeError("CreateWindowExW failed to create 3D presenter window.")

        # Hide this 3D overlay window from WGC / DXGI capture to prevent mirror feedback
        try:
            self.user32.SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

        self._monitor = monitor
        self._hid_cursor = False
        if not self._windowed_preview:
            self.set_click_through(self._click_through)
            self.user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE if self._click_through else SW_SHOW)
            self.user32.UpdateWindow(self.hwnd)
            if self._click_through:
                ok_ct, _ = self.verify_click_through_active()
                if not ok_ct:
                    # Automatic fallback to alpha=254 if a Windows build requires non-255 LWA
                    self.user32.SetLayeredWindowAttributes(self.hwnd, 0, 254, 0x00000002)
            else:
                self.user32.ShowCursor(False)
                self._hid_cursor = True

        self.hdc = self.user32.GetDC(self.hwnd)
        self.gdi32.SetStretchBltMode(self.hdc, COLORONCOLOR)
        self._mem_dc = self.gdi32.CreateCompatibleDC(self.hdc)
        self._dib_hbmp = None
        self._dib_old_obj = None
        self._dib_bits_ptr: Optional[int] = None
        self._dib_w: int = 0
        self._dib_h: int = 0
        self._msg = wintypes.MSG()
        self._rect = wintypes.RECT()
        self._pt = wintypes.POINT()

    def _get_ex_style(self) -> int:
        GWL_EXSTYLE = -20
        fn = getattr(self.user32, "GetWindowLongPtrW", self.user32.GetWindowLongW)
        return int(fn(self.hwnd, GWL_EXSTYLE))

    def _set_ex_style(self, value: int) -> None:
        GWL_EXSTYLE = -20
        fn = getattr(self.user32, "SetWindowLongPtrW", self.user32.SetWindowLongW)
        fn(self.hwnd, GWL_EXSTYLE, value)

    def set_click_through(self, enabled: bool) -> None:
        """Apply or remove Windows 11 click-through styles live on the 3D presenter window."""
        if self.closed or self._windowed_preview:
            return
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        LWA_ALPHA = 0x00000002
        HWND_TOPMOST = ctypes.c_void_p(-1)
        SWP_NOSIZE = 0x0001
        SWP_NOMOVE = 0x0002
        SWP_NOACTIVATE = 0x0010
        SWP_FRAMECHANGED = 0x0020
        SWP_NOOWNERZORDER = 0x0200

        self._click_through = bool(enabled)
        cur = self._get_ex_style()
        ct_mask = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
        if self._click_through:
            new_ex = cur | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | ct_mask
            self._set_ex_style(new_ex)
            # Use opaque alpha=255 so Windows 11 DWM skips full-4K translucent alpha blending
            # against the game underneath, while preserving WS_EX_LAYERED | WS_EX_TRANSPARENT!
            lwa_alpha = 255
            lwa_ok = self.user32.SetLayeredWindowAttributes(self.hwnd, 0, lwa_alpha, LWA_ALPHA)
            if self.user32.IsWindowVisible(self.hwnd):
                ok_ct, _ = self.verify_click_through_active()
                if not ok_ct:
                    lwa_alpha = 254
                    lwa_ok = self.user32.SetLayeredWindowAttributes(self.hwnd, 0, lwa_alpha, LWA_ALPHA)
            if self._hid_cursor:
                self.user32.ShowCursor(True)
                self._hid_cursor = False
            verified = self._get_ex_style()
            print(
                f"[Display] Click-Through ON | ExStyle=0x{verified:08X} "
                f"(Layered={bool(verified & WS_EX_LAYERED)}, Transparent={bool(verified & WS_EX_TRANSPARENT)}, "
                f"NoActivate={bool(verified & WS_EX_NOACTIVATE)}, LWA={bool(lwa_ok)} alpha={lwa_alpha})"
            )
        else:
            new_ex = (cur & ~ct_mask) | WS_EX_TOPMOST | WS_EX_TOOLWINDOW
            self._set_ex_style(new_ex)
            if not self._hid_cursor:
                self.user32.ShowCursor(False)
                self._hid_cursor = True
            print(f"[Display] Click-Through OFF | ExStyle=0x{self._get_ex_style():08X}")

        self.user32.SetWindowPos(
            self.hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
        )

    def verify_click_through_active(self) -> Tuple[bool, int]:
        """Verify OS extended styles and kernel WindowFromPoint pass clicks through this window."""
        if self.closed:
            return False, 0
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        ex = self._get_ex_style()
        styles_ok = bool((ex & WS_EX_LAYERED) and (ex & WS_EX_TRANSPARENT))
        cx = self._monitor.x + self._monitor.width // 2
        cy = self._monitor.y + self._monitor.height // 2
        pt = wintypes.POINT(cx, cy)
        hit_hwnd = self.user32.WindowFromPoint(pt)
        hit_passes = int(hit_hwnd or 0) != int(self.hwnd or 0)
        return (styles_ok and hit_passes), ex

    def reassert_topmost(self) -> None:
        """Keep overlay above taskbar / Start menu popups in single-screen click-through mode."""
        if self.closed or not self._click_through:
            return
        HWND_TOPMOST = ctypes.c_void_p(-1)
        SWP_NOSIZE = 0x0001
        SWP_NOMOVE = 0x0002
        SWP_NOACTIVATE = 0x0010
        SWP_NOOWNERZORDER = 0x0200
        SWP_NOSENDCHANGING = 0x0400
        try:
            self.user32.SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_NOSENDCHANGING,
            )
        except Exception:
            pass

    def get_cursor_norm(self) -> Optional[Tuple[float, float]]:
        """Return cursor position normalized to (0..1, 0..1) on the output monitor, or None."""
        if self.user32.GetCursorPos(ctypes.byref(self._pt)):
            m = self._monitor
            nx = (self._pt.x - m.x) / max(1, m.width)
            ny = (self._pt.y - m.y) / max(1, m.height)
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                return (nx, ny)
        return None

    def get_cursor_norm_in_rect(
        self, capture_rect: Optional[Tuple[int, int, int, int]]
    ) -> Optional[Tuple[float, float]]:
        """Map physical OS cursor coordinates against the captured source window/monitor rect."""
        if not self.user32.GetCursorPos(ctypes.byref(self._pt)):
            return None
        if capture_rect is not None:
            rx, ry, rw, rh = capture_rect
            if rw > 0 and rh > 0:
                nx = (self._pt.x - rx) / rw
                ny = (self._pt.y - ry) / rh
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    return (nx, ny)
        # Fallback if cursor is currently resting on the output monitor
        return self.get_cursor_norm()

    def poll_events(self) -> bool:
        """Process pending Win32 messages. Returns False if window should close."""
        PM_REMOVE = 0x0001
        while self.user32.PeekMessageW(ctypes.byref(self._msg), None, 0, 0, PM_REMOVE):
            if self._msg.message == 0x0012:  # WM_QUIT
                self.closed = True
                return False
            self.user32.TranslateMessage(ctypes.byref(self._msg))
            self.user32.DispatchMessageW(ctypes.byref(self._msg))
        return not self.closed

    def _release_dib_section(self) -> None:
        if getattr(self, "_dib_hbmp", None):
            try:
                if getattr(self, "_mem_dc", None) and getattr(self, "_dib_old_obj", None):
                    self.gdi32.SelectObject(self._mem_dc, self._dib_old_obj)
                self.gdi32.DeleteObject(self._dib_hbmp)
            except Exception:
                pass
            self._dib_hbmp = None
            self._dib_old_obj = None
            self._dib_bits_ptr = None
            self._dib_w = 0
            self._dib_h = 0

    def _ensure_dib_section(self, w: int, h: int) -> bool:
        """Allocate/reuse a kernel-mapped 32bpp top-down CreateDIBSection for fast BitBlt(SRCCOPY)."""
        if self._dib_hbmp and self._dib_w == w and self._dib_h == h and self._dib_bits_ptr:
            return True
        if not self._mem_dc:
            return False
        self._release_dib_section()
        self._bmi.biBitCount = 32
        self._bmi.biWidth = w
        self._bmi.biHeight = -h  # negative = top-down DIB
        self._bmi.biSizeImage = w * h * 4
        bits_ptr = ctypes.c_void_p()
        DIB_RGB_COLORS = 0
        hbmp = self.gdi32.CreateDIBSection(
            self._mem_dc,
            ctypes.byref(self._bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            return False
        old_obj = self.gdi32.SelectObject(self._mem_dc, hbmp)
        self._dib_hbmp = hbmp
        self._dib_old_obj = old_obj
        self._dib_bits_ptr = int(bits_ptr.value)
        self._dib_w = w
        self._dib_h = h
        return True

    def present(self, img_uint8: np.ndarray) -> None:
        """Blit 32-bit BGRA or 24-bit BGR uint8 image to window using persistent CreateDIBSection + BitBlt (0% GPU)."""
        if self.closed:
            return
        self.user32.GetClientRect(self.hwnd, ctypes.byref(self._rect))
        dst_w = max(1, self._rect.right - self._rect.left)
        dst_h = max(1, self._rect.bottom - self._rect.top)

        src_h, src_w, channels = img_uint8.shape
        if src_w != dst_w or src_h != dst_h:
            import cv2

            scaled = getattr(self, "_scaled_buf", None)
            if (
                scaled is None
                or scaled.shape[0] != dst_h
                or scaled.shape[1] != dst_w
                or scaled.shape[2] != channels
            ):
                scaled = np.empty((dst_h, dst_w, channels), dtype=np.uint8)
                self._scaled_buf = scaled
            cv2.resize(img_uint8, (dst_w, dst_h), dst=scaled, interpolation=cv2.INTER_LINEAR)
            img_uint8 = scaled
            src_h, src_w = dst_h, dst_w

        if channels == 4:
            buf = img_uint8 if img_uint8.flags.c_contiguous else np.ascontiguousarray(img_uint8)
            if self._ensure_dib_section(src_w, src_h):
                # Copy into kernel-mapped 32bpp DIBSection + native BitBlt(SRCCOPY) (skips SetDIBitsToDevice marshal!)
                SRCCOPY = 0x00CC0020
                ctypes.memmove(self._dib_bits_ptr, buf.ctypes.data, src_w * src_h * 4)
                self.gdi32.BitBlt(self.hdc, 0, 0, src_w, src_h, self._mem_dc, 0, 0, SRCCOPY)
                return
            self._bmi.biBitCount = 32
        else:
            stride = src_w * 3
            if stride % 4 != 0:
                pad = 4 - (stride % 4)
                padded = np.pad(img_uint8.reshape(src_h, stride), ((0, 0), (0, pad)), mode="constant")
                buf = np.ascontiguousarray(padded)
            else:
                buf = img_uint8 if img_uint8.flags.c_contiguous else np.ascontiguousarray(img_uint8)
            self._bmi.biBitCount = 24

        self._bmi.biWidth = src_w
        self._bmi.biHeight = -src_h  # negative height = top-down DIB
        self._bmi.biSizeImage = src_w * src_h * (4 if channels == 4 else 3)

        DIB_RGB_COLORS = 0
        self.gdi32.SetDIBitsToDevice(
            self.hdc,
            0, 0, src_w, src_h,
            0, 0, 0, src_h,
            ctypes.c_void_p(buf.ctypes.data),
            ctypes.byref(self._bmi),
            DIB_RGB_COLORS,
        )

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if getattr(self, "_hid_cursor", False):
                self.user32.ShowCursor(True)
                self._hid_cursor = False
            self._release_dib_section()
            if getattr(self, "_mem_dc", None):
                try:
                    self.gdi32.DeleteDC(self._mem_dc)
                except Exception:
                    pass
                self._mem_dc = None
            self.user32.ReleaseDC(self.hwnd, self.hdc)
            self.user32.DestroyWindow(self.hwnd)
            try:
                self.user32.UnregisterClassW(self._class_name, self._hinstance)
            except Exception:
                pass


class MultiGlobalHotkeyListener:
    """System-wide Windows multi-hotkey listener via Win32 RegisterHotKey."""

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
