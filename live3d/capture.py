"""Windows screen / window capture backends for Spatial 3D Desktop & Live Apps.

Supported capture modes:
  1. `wgc_monitor` ("全桌面空間 3D Spatial Desktop"): captures the entire Windows desktop
     via WGC so Start Menu, Taskbar, File Explorer, browsers, and games all live in 3D.
  2. `wgc_active` ("自動跟隨當前視窗 Auto-Follow Active Window"): automatically tracks
     whichever app window the user Alt-Tabs or clicks into!
  3. `wgc_window` / `wgc` ("指定單一視窗"): locks onto a chosen window (supports partial
     substring matching and tracks live window movement/resizing for 1:1 cursor mapping).
  4. `dxgi` ("DXGI 低延遲整螢幕"): Desktop Duplication fallback.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from ctypes import wintypes
from typing import Optional, Tuple

import cv2
import numpy as np

Rect = Tuple[int, int, int, int]  # (left, top, width, height) in virtual screen pixels

_IGNORED_WINDOW_TITLES = {
    "",
    "Program Manager",
    "Live 3D Aura (Pure NPU)",
    "Live 3D NPU — AMD XDNA 2 即時 2D 轉 3D",
    "Windows Input Experience",
    "Microsoft Text Input Application",
}

_DESKTOP_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


_CAPTURE_WIN32_INIT = False


def _ensure_capture_win32_types() -> None:
    global _CAPTURE_WIN32_INIT
    if _CAPTURE_WIN32_INIT or sys.platform != "win32":
        return
    _CAPTURE_WIN32_INIT = True
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    try:
        dwmapi = ctypes.windll.dwmapi
        dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD
        ]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
    except Exception:
        pass


_ensure_capture_win32_types()


def _get_window_rect_win32(hwnd: int) -> Optional[Rect]:
    if sys.platform != "win32" or not hwnd:
        return None
    _ensure_capture_win32_types()
    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    # Prefer DWM extended frame bounds (excludes invisible Windows 11 drop-shadow borders!)
    try:
        DWMWA_EXTENDED_FRAME_BOUNDS = 9
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if hr == 0:
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w > 0 and h > 0:
                return (rect.left, rect.top, w, h)
    except Exception:
        pass

    if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w > 0 and h > 0:
            return (rect.left, rect.top, w, h)
    return None


def resolve_window_by_query(query: str) -> Optional[Tuple[int, str]]:
    """Resolve an exact or partial window title query into `(hwnd, exact_title)`."""
    if sys.platform != "win32" or not query:
        return None

    user32 = ctypes.windll.user32
    own_pid = os.getpid()
    q_low = query.strip().lower()
    exact_hit: Optional[Tuple[int, str]] = None
    partial_hit: Optional[Tuple[int, str]] = None

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        nonlocal exact_hit, partial_hit
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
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
        if not title or title in _IGNORED_WINDOW_TITLES:
            return True
        t_low = title.lower()
        if t_low == q_low:
            exact_hit = (int(hwnd), title)
            return False
        if q_low in t_low and partial_hit is None:
            partial_hit = (int(hwnd), title)
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return exact_hit or partial_hit


def get_foreground_capturable_window() -> Optional[Tuple[int, str]]:
    """Return `(hwnd, exact_title)` of the user's active foreground app window, or None if Desktop."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None

    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if pid.value == os.getpid():
        return None

    cls_buf = ctypes.create_unicode_buffer(64)
    user32.GetClassNameW(hwnd, cls_buf, 64)
    if cls_buf.value in _DESKTOP_CLASSES:
        return None

    rect = _get_window_rect_win32(int(hwnd))
    if rect is None or rect[2] < 200 or rect[3] < 150:
        return None

    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return None
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.strip()
    if not title or title in _IGNORED_WINDOW_TITLES:
        return None
    return (int(hwnd), title)


def _get_monitor_rect_1based(monitor_index: int) -> Rect:
    from live3d.win32_display import list_monitors

    mons = list_monitors()
    idx = max(1, min(int(monitor_index or 1), len(mons))) - 1
    m = mons[idx]
    return (m.x, m.y, m.width, m.height)


class BaseCapture(ABC):
    @abstractmethod
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return latest captured frame as contiguous HxWx4 BGRA (or HxWx3 BGR) uint8 array, or None."""

    @abstractmethod
    def get_capture_rect(self) -> Optional[Rect]:
        """Return virtual screen `(left, top, width, height)` of captured region for 3D cursor mapping."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing and release OS resources."""


class WGCCapture(BaseCapture):
    """Windows Graphics Capture (WinRT) via `windows-capture` with zero-conversion 32-bit BGRA & direct push."""

    def __init__(
        self,
        window_name: Optional[str] = None,
        monitor_index: Optional[int] = 1,
        cursor_capture: bool = False,
        draw_border: bool = False,
        on_frame=None,
    ) -> None:
        from windows_capture import Frame, InternalCaptureControl, WindowsCapture

        self._lock = threading.Lock()
        self._latest_bgra: Optional[np.ndarray] = None
        self._cap_ring: list[np.ndarray] = []
        self._cap_ring_idx: int = 0
        self._control: Optional[InternalCaptureControl] = None
        self._closed = False
        self._hwnd: Optional[int] = None
        self._monitor_rect: Rect = _get_monitor_rect_1based(monitor_index or 1)
        self._on_frame = on_frame

        resolved_title = None
        if window_name:
            hit = resolve_window_by_query(window_name)
            if hit is not None:
                self._hwnd, resolved_title = hit
            else:
                resolved_title = window_name

        self._is_window_mode = bool(resolved_title)
        self._capture = WindowsCapture(
            cursor_capture=cursor_capture,
            draw_border=draw_border,
            window_name=resolved_title if self._is_window_mode else None,
            monitor_index=None if self._is_window_mode else (monitor_index or 1),
        )

        @self._capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl) -> None:
            self._control = capture_control
            fb = frame.frame_buffer
            # Pre-allocated 5-slot 4K BGRA ring: zero per-frame 33MB VirtualAlloc / page-fault stutter!
            if not self._cap_ring or self._cap_ring[0].shape != fb.shape:
                self._cap_ring = [np.empty(fb.shape, dtype=np.uint8) for _ in range(5)]
                self._cap_ring_idx = 0
            slot = self._cap_ring[self._cap_ring_idx]
            self._cap_ring_idx = (self._cap_ring_idx + 1) % len(self._cap_ring)
            np.copyto(slot, fb)
            with self._lock:
                self._latest_bgra = slot
            cb = self._on_frame
            if cb is not None:
                try:
                    cb(slot)
                except Exception:
                    pass

        @self._capture.event
        def on_closed() -> None:
            self._closed = True

        self._capture.start_free_threaded()

    @property
    def closed(self) -> bool:
        return self._closed

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_bgra

    def get_capture_rect(self) -> Optional[Rect]:
        if self._is_window_mode and self._hwnd:
            r = _get_window_rect_win32(self._hwnd)
            if r is not None:
                return r
        return self._monitor_rect

    def stop(self) -> None:
        self._closed = True
        self._on_frame = None
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass


class AutoFollowWindowCapture(BaseCapture):
    """Automatically follows whichever Windows application window the user focuses (`Alt+Tab`/click).

    Falls back smoothly to capturing `fallback_monitor_index` when the user clicks the Desktop
    or Start Menu, making all of Windows feel seamlessly native in 3D.
    """

    def __init__(
        self,
        fallback_monitor_index: int = 1,
        cursor_capture: bool = False,
        draw_border: bool = False,
        on_frame=None,
    ) -> None:
        self._fallback_mon = fallback_monitor_index
        self._cursor_capture = cursor_capture
        self._draw_border = draw_border
        self._on_frame = on_frame

        self._lock = threading.Lock()
        self._active_cap: Optional[WGCCapture] = None
        self._current_target_key: Optional[str] = None
        self._last_good_frame: Optional[np.ndarray] = None
        self._last_good_rect: Optional[Rect] = _get_monitor_rect_1based(fallback_monitor_index)
        self._running = True

        self._switch_target()
        self._watcher = threading.Thread(target=self._watch_loop, daemon=True)
        self._watcher.start()

    def _forward_frame(self, bgra: np.ndarray) -> None:
        self._last_good_frame = bgra
        cb = self._on_frame
        if cb is not None:
            try:
                cb(bgra)
            except Exception:
                pass

    def _switch_target(self) -> None:
        fg = get_foreground_capturable_window()
        if fg is not None:
            hwnd, title = fg
            key = f"win:{hwnd}:{title}"
        else:
            hwnd, title = None, None
            key = f"mon:{self._fallback_mon}"

        with self._lock:
            if key == self._current_target_key and self._active_cap and not self._active_cap.closed:
                return
            old_cap = self._active_cap

        try:
            new_cap = WGCCapture(
                window_name=title,
                monitor_index=self._fallback_mon,
                cursor_capture=self._cursor_capture,
                draw_border=self._draw_border,
                on_frame=self._forward_frame,
            )
            if hwnd is not None:
                new_cap._hwnd = hwnd
        except Exception:
            # Fallback to desktop monitor capture if transient window cannot be captured
            key = f"mon:{self._fallback_mon}"
            new_cap = WGCCapture(
                window_name=None,
                monitor_index=self._fallback_mon,
                cursor_capture=self._cursor_capture,
                draw_border=self._draw_border,
                on_frame=self._forward_frame,
            )

        with self._lock:
            self._active_cap = new_cap
            self._current_target_key = key

        if old_cap is not None:
            old_cap.stop()

    def _watch_loop(self) -> None:
        while self._running:
            try:
                self._switch_target()
            except Exception:
                pass
            time.sleep(0.30)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            cap = self._active_cap
        if cap is not None:
            f = cap.get_latest_frame()
            if f is not None:
                self._last_good_frame = f
                r = cap.get_capture_rect()
                if r is not None:
                    self._last_good_rect = r
                return f
        return self._last_good_frame

    def get_capture_rect(self) -> Optional[Rect]:
        with self._lock:
            cap = self._active_cap
        if cap is not None:
            r = cap.get_capture_rect()
            if r is not None:
                return r
        return self._last_good_rect

    def stop(self) -> None:
        self._running = False
        self._on_frame = None
        with self._lock:
            cap = self._active_cap
            self._active_cap = None
        if cap is not None:
            cap.stop()


class DXGICapture(BaseCapture):
    """DXGI Desktop Duplication fallback via `dxcam` (full monitor only)."""

    def __init__(self, monitor_index_0based: int = 0, target_fps: int = 60) -> None:
        import dxcam

        self._monitor_rect = _get_monitor_rect_1based(monitor_index_0based + 1)
        try:
            self._cam = dxcam.create(output_idx=monitor_index_0based, output_color="BGRA")
        except Exception:
            self._cam = dxcam.create(output_idx=monitor_index_0based, output_color="BGR")
        self._cam.start(target_fps=target_fps, video_mode=True)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        return self._cam.get_latest_frame()

    def get_capture_rect(self) -> Optional[Rect]:
        return self._monitor_rect

    def stop(self) -> None:
        try:
            self._cam.stop()
        except Exception:
            pass


def create_capture(
    mode: str = "wgc_monitor",
    window_name: Optional[str] = None,
    monitor_index: int = 1,
    target_fps: int = 60,
    cursor_capture: bool = False,
    draw_border: bool = False,
    on_frame=None,
) -> BaseCapture:
    """Create a capture source (`wgc_monitor`, `wgc_active`, `wgc_window`/`wgc`, or `dxgi`)."""
    mode = mode.lower().strip()
    if mode == "wgc_active":
        return AutoFollowWindowCapture(
            fallback_monitor_index=monitor_index,
            cursor_capture=cursor_capture,
            draw_border=draw_border,
            on_frame=on_frame,
        )
    if mode in ("wgc", "wgc_window", "wgc_monitor"):
        use_win = window_name if (mode != "wgc_monitor" and window_name) else None
        return WGCCapture(
            window_name=use_win,
            monitor_index=monitor_index,
            cursor_capture=cursor_capture,
            draw_border=draw_border,
            on_frame=on_frame,
        )
    if mode == "dxgi":
        dxgi_idx = max(0, monitor_index - 1) if monitor_index >= 1 else 0
        return DXGICapture(monitor_index_0based=dxgi_idx, target_fps=target_fps)
    raise ValueError(f"Unsupported capture mode: {mode}.")


def wait_for_first_frame(cap: BaseCapture, timeout_sec: float = 10.0) -> np.ndarray:
    """Block until the first captured frame arrives or raise TimeoutError."""
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        frame = cap.get_latest_frame()
        if frame is not None:
            return frame
        time.sleep(0.01)
    raise TimeoutError(
        "等待畫面擷取逾時。請確認目標視窗未最小化，且未受瀏覽器硬體 DRM 保護（可於瀏覽器關閉硬體加速）。"
    )
