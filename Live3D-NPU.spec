# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building consumer Windows executable: Live3D-NPU.exe

Automatically bundles:
  - CustomTkinter dark UI assets & branded multi-res Windows icon (`assets/app.ico`)
  - WGC (`windows-capture`) & DXGI (`dxcam`) native modules
  - Ryzen AI 1.9.0 BF16 compiler configs (`vai_ep_config*.json`)
  - AMD Ryzen AI VitisAIExecutionProvider / vaiml.dll binaries (when built inside
    an AMD Ryzen AI Software 1.9.0 Conda environment!)
  - Any pre-exported ONNX / EP-Context models placed in `models/`
"""
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "vai_ep_config.json"), "."),
    (str(ROOT / "vai_ep_config_cnn.json"), "."),
]
binaries = []
hiddenimports = [
    "live3d",
    "live3d.gui_app",
    "live3d.launcher",
    "live3d.capture",
    "live3d.hotkeys",
    "live3d.npu_pipeline",
    "live3d.mpi_synth_model",
    "live3d.win32_display",
    "live3d.win32_system",
    "live3d.runtime_paths",
    "export_model",
    "pystray._win32",
    "PIL._tkinter_finder",
]

# Branded app icon
icon_path = ROOT / "assets" / "app.ico"
if icon_path.exists():
    datas.append((str(icon_path), "assets"))

# Collect CustomTkinter themes & assets
ctk_datas, ctk_bins, ctk_hidden = collect_all("customtkinter")
datas += ctk_datas
binaries += ctk_bins
hiddenimports += ctk_hidden

# Collect windows-capture (Rust WinRT WGC binding) & onnxruntime (including AMD VitisAI EP!)
for pkg in ("windows_capture", "onnxruntime"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

# Collect optional dxcam
try:
    hiddenimports += collect_submodules("dxcam")
except Exception:
    pass

# Bundle AMD Ryzen AI 1.9.0 BF16 / VitisAI runtime DLLs if present in Conda/System
rai_dirs = []
env_prefix = Path(sys.prefix)
rai_dirs.append(env_prefix / "Lib" / "site-packages" / "flexml" / "flexml_extras" / "lib")
rai_root = os.environ.get("RYZEN_AI_INSTALLATION_PATH")
if rai_root:
    rai_dirs.append(Path(rai_root) / "voe-4.0-win_amd64")
    rai_dirs.append(Path(rai_root) / "deployment")

for d in rai_dirs:
    if d.exists():
        for dll in d.glob("*.dll"):
            binaries.append((str(dll), "ryzen_ai_dlls"))

# Bundle pre-exported ONNX models if user already generated them before building
models_dir = ROOT / "models"
if models_dir.exists():
    for onnx_file in models_dir.glob("*.onnx"):
        datas.append((str(onnx_file), "models"))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "scipy", "pytest", "IPython", "jupyter"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Live3D-NPU",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # True consumer GUI app: no black console window!
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Live3D-NPU",
)
