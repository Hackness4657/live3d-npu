"""Runtime path helpers supporting both source execution and PyInstaller frozen `.exe`.

Consumer Windows hygiene:
  - Read-only bundled files (`vai_ep_config*.json`, `assets/app.ico`) are loaded from
    `sys._MEIPASS` (when frozen) or the repository root (when running from source).
  - Writable user files (`settings.json`, `models/`, `npu_cache/`) are stored in
    `%LOCALAPPDATA%\\Live3D-NPU` when installed under a read-only folder (e.g. Program Files),
    or beside the executable / project root in portable/dev mode.
  - Registers AMD Ryzen AI NPU runtime DLL directories when present so a consumer `.exe`
    automatically discovers `VitisAIExecutionProvider` on Ryzen AI PCs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Directory containing read-only bundled resources (config JSONs, icons)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_app_data_dir() -> Path:
    """Writable directory for settings.json, exported ONNX models, and NPU caches."""
    if not is_frozen():
        return Path(__file__).resolve().parent.parent

    exe_dir = Path(sys.executable).resolve().parent
    # Portable mode: if `portable.txt` exists next to the .exe and folder is writable
    if (exe_dir / "portable.txt").exists():
        try:
            probe = exe_dir / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return exe_dir
        except OSError:
            pass

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        target = Path(local_app_data) / "Live3D-NPU"
    else:
        target = Path.home() / ".live3d-npu"
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_resource_path(relative: str) -> Path:
    """Resolve a bundled read-only resource path."""
    return get_bundle_dir() / relative


def get_data_path(relative: str) -> Path:
    """Resolve a writable user-data path (falls back to exe folder or bundled _internal copy)."""
    p = get_app_data_dir() / relative
    if p.exists():
        return p
    if is_frozen():
        beside_exe = Path(sys.executable).resolve().parent / relative
        if beside_exe.exists():
            return beside_exe
    bundled = get_bundle_dir() / relative
    if bundled.exists():
        return bundled
    return p


def register_npu_dll_dirs() -> None:
    """Ensure Windows DLL loader can locate AMD Ryzen AI VitisAI & Intel OpenVINO NPU binaries."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    candidates = []
    if is_frozen():
        bundle = get_bundle_dir()
        candidates.extend(
            [
                bundle,
                bundle / "ryzen_ai_dlls",
                bundle / "openvino" / "libs",
            ]
        )

    rai_root = os.environ.get("RYZEN_AI_INSTALLATION_PATH")
    if rai_root:
        root = Path(rai_root)
        candidates.extend(
            [
                root / "voe-4.0-win_amd64",
                root / "deployment",
                root / "bin",
            ]
        )

    for c in candidates:
        if c.exists():
            try:
                os.add_dll_directory(str(c))
            except OSError:
                pass


# Backward-compatible alias
register_ryzen_ai_dll_dirs = register_npu_dll_dirs
