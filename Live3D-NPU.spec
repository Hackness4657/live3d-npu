# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building consumer Windows executable: Live3D-NPU.exe (v2.0)

Automatically bundles:
  - Multi-language CustomTkinter dark UI (7 languages) & branded icon (`assets/app.ico`)
  - WGC (`windows-capture`) & DXGI (`dxcam`) native capture backends
  - Intel® AI Boost NPU runtime (`openvino` + `openvino_intel_npu_plugin.dll` + ONNX frontend)
  - AMD Ryzen AI XDNA / XDNA 2 NPU support (`onnxruntime` / `onnxruntime-windowsml` + `winui3`
    Windows ML 2.0 `ExecutionProviderCatalog` + Ryzen AI 1.9 BF16 compiler configs)
  - Pre-exported static ONNX models (`models/da2_small_224x392.onnx` + 4 MPI stereo presets)
  - Excludes PyTorch/Transformers training bloat (>800 MB saved!)
"""
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "vai_ep_config.json"), "."),
    (str(ROOT / "vai_ep_config_cnn.json"), "."),
]
binaries = []
hiddenimports = [
    "live3d",
    "live3d.i18n",
    "live3d.npu_provider",
    "live3d.gui_app",
    "live3d.launcher",
    "live3d.capture",
    "live3d.hotkeys",
    "live3d.npu_pipeline",
    "live3d.mpi_synth_model",
    "live3d.win32_display",
    "live3d.win32_system",
    "live3d.runtime_paths",
    "pystray._win32",
    "PIL._tkinter_finder",
]

# Branded multi-res Windows app icon
icon_path = ROOT / "assets" / "app.ico"
if icon_path.exists():
    datas.append((str(icon_path), "assets"))

# Collect native & UI runtime packages:
# - customtkinter: themes/fonts
# - windows_capture: Rust WinRT WGC binding
# - onnxruntime: ORT / Windows ML 2.0 EP APIs
# - openvino: Intel AI Boost NPU plugin DLLs (`openvino/libs/*npu*`, `plugins.xml`, ONNX frontend)
# - winui3: Windows App SDK / Windows ML 2.0 ExecutionProviderCatalog projections (if installed)
for pkg in ("customtkinter", "windows_capture", "onnxruntime", "openvino", "winui3", "winrt"):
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

# Bundle AMD Ryzen AI 1.9.0 BF16 / VitisAI runtime DLLs if present on build machine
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

# Bundle all pre-exported static ONNX models so the consumer .exe runs 100% out-of-the-box offline
models_dir = ROOT / "models"
if models_dir.exists():
    for onnx_file in sorted(models_dir.glob("*.onnx")):
        datas.append((str(onnx_file), "models"))
    for ext_data in sorted(models_dir.glob("*.onnx.data")):
        datas.append((str(ext_data), "models"))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "huggingface_hub",
        "onnx",
        "matplotlib",
        "scipy",
        "pytest",
        "IPython",
        "jupyter",
    ],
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
    console=False,  # True consumer Windows GUI app (zero console window flash)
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
