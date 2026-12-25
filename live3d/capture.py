"""Windows screen / window capture backends (WGC primary, DXGI optional).

WGC (Windows Graphics Capture) via `windows-capture` is the default because it:
  - Captures a specific window cleanly (YouTube, MPV, games) without desktop clutter
  - Hides the mouse cursor (`cursor_capture=False`) so cursor movement won't distort depth
  - Hides the yellow capture border on Windows 11 (`draw_border=False`)
  - Handles window resizing and HDR gracefully without DXGI ACCESS_LOST crashes
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np


class BaseCapture(ABC):
    @abstractmethod
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return latest captured frame as HxWx3 RGB uint8 array, or None."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing and release OS resources."""


class WGCCapture(BaseCapture):
    """Windows Graphics Capture (WinRT) via `windows-capture`."""

    def __init__(
        self,
        window_name: Optional[str] = None,
        monitor_index: Optional[int] = 1,
        cursor_capture: bool = False,
        draw_border: bool = False,
    ) -> None:
        from windows_capture import Frame, InternalCaptureControl, WindowsCapture

        self._lock = threading.Lock()
        self._latest_rgb: Optional[np.ndarray] = None
        self._control: Optional[InternalCaptureControl] = None
        self._closed = False
        self._frame_count = 0

        self._capture = WindowsCapture(
            cursor_capture=cursor_capture,
            draw_border=draw_border,
            window_name=window_name if window_name else None,
            monitor_index=None if window_name else (monitor_index or 1),
        )

        @self._capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl) -> None:
            self._control = capture_control
            # Copy & convert BGRA -> RGB immediately inside callback for thread safety
            bgra = frame.frame_buffer
            rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
            with self._lock:
                self._latest_rgb = rgb
                self._frame_count += 1

        @self._capture.event
        def on_closed() -> None:
            self._closed = True

        self._capture.start_free_threaded()

    @property
    def closed(self) -> bool:
        return self._closed

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_rgb

    def stop(self) -> None:
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass


class DXGICapture(BaseCapture):
    """DXGI Desktop Duplication fallback via `dxcam` (full monitor only)."""

    def __init__(self, monitor_index: int = 0, target_fps: int = 60) -> None:
        import dxcam

        self._cam = dxcam.create(output_idx=monitor_index, output_color="RGB")
        self._cam.start(target_fps=target_fps, video_mode=True)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        return self._cam.get_latest_frame()

    def stop(self) -> None:
        try:
            self._cam.stop()
        except Exception:
            pass


def create_capture(
    mode: str = "wgc",
    window_name: Optional[str] = None,
    monitor_index: int = 1,
    target_fps: int = 60,
    cursor_capture: bool = False,
    draw_border: bool = False,
) -> BaseCapture:
    """Create a capture source.

    Args:
        mode: "wgc" (default) or "dxgi"
        window_name: Partial/exact window title for WGC single-window capture
        monitor_index: 1-based monitor index for WGC, or 0-based for DXGI
    """
    mode = mode.lower()
    if mode == "wgc":
        return WGCCapture(
            window_name=window_name,
            monitor_index=monitor_index,
            cursor_capture=cursor_capture,
            draw_border=draw_border,
        )
    if mode == "dxgi":
        dxgi_idx = max(0, monitor_index - 1) if monitor_index >= 1 else 0
        return DXGICapture(monitor_index=dxgi_idx, target_fps=target_fps)
    raise ValueError(f"Unsupported capture mode: {mode}. Use 'wgc' or 'dxgi'.")


def wait_for_first_frame(cap: BaseCapture, timeout_sec: float = 10.0) -> np.ndarray:
    """Block until the first captured frame arrives or raise TimeoutError."""
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        frame = cap.get_latest_frame()
        if frame is not None:
            return frame
        time.sleep(0.01)
    raise TimeoutError(
        "Timed out waiting for capture frames. Make sure the target window is visible "
        "(not minimized) and not protected by hardware DRM."
    )
