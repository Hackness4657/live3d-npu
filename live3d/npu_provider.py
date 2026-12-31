"""Universal Dual-Vendor Pure-NPU Provider Loader, Session Adapter & Diagnostics.

Supports 100% Pure-NPU (0% GPU compute) execution out-of-the-box in a single consumer `.exe`
across BOTH major Windows 11 AI PC ecosystems:

  1. **AMD Ryzen AI NPU (XDNA / XDNA 2 — e.g. Ryzen AI Max+ 395 50 TOPS, Ryzen AI 300, 7040/8040)**:
     - Bundled / Conda `VitisAIExecutionProvider` (Ryzen AI 1.9 BF16 + EP Context cache)
     - Local `C:\\Program Files\\RyzenAI\\*` deployment DLL discovery
     - Microsoft Windows ML 2.0 `ExecutionProviderCatalog` (`VitisAIExecutionProvider`)

  2. **Intel Core Ultra NPU (Intel® AI Boost — Meteor Lake, Lunar Lake 48 TOPS, Arrow Lake, Panther Lake)**:
     - Bundled native Intel OpenVINO™ Runtime (`openvino` `"NPU"` plugin, FP16 + Level-Zero disk blob
       cache + zero-copy `ov.Tensor(..., shared_memory=True)` `InferRequest` + zero-GPU `HETERO:NPU,CPU`
       safety fallback for early drivers)
     - Microsoft Windows ML 2.0 `ExecutionProviderCatalog` (`OpenVINOExecutionProvider`, `device_type="NPU"`)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class _InputMeta:
    name: str
    shape: List[int]


@dataclass
class NPUDiagnostics:
    # Combined / active NPU summary
    npu_hardware_detected: bool
    detected_vendor: str          # "amd" | "intel" | "both" | "none"
    npu_name: str
    npu_driver_version: str
    ort_version: str
    openvino_version: str
    available_providers: List[str]
    # AMD status
    amd_hw_detected: bool
    amd_npu_name: str
    amd_driver_version: str
    vitisai_ready: bool
    vitisai_source: str
    # Intel status
    intel_hw_detected: bool
    intel_npu_name: str
    intel_driver_version: str
    intel_npu_ready: bool
    intel_npu_source: str
    # Windows App SDK / WinML
    winappsdk_installed: bool
    notes: str


_REGISTERED_LIBS: Dict[str, str] = {}
_REGISTRATION_SOURCES: Dict[str, str] = {}
_SESSION_META: Dict[int, Dict[str, Any]] = {}
_OV_LOCK = threading.Lock()
_OV_CORE_SINGLETON: Any = None
_OV_CACHE_CONFIGURED: Optional[str] = None


def get_session_npu_info(sess: Any) -> Dict[str, Any]:
    """Return verified NPU offload telemetry for a session created via `build_npu_session`."""
    return dict(
        _SESSION_META.get(
            id(sess),
            {
                "npu_active": False,
                "npu_nodes": 0,
                "cpu_nodes": 0,
                "npu_ms": 0.0,
                "cpu_ms": 0.0,
                "strategy": "unknown",
            },
        )
    )


def _set_session_npu_info(sess: Any, info: Dict[str, Any]) -> None:
    _SESSION_META[id(sess)] = dict(info)


def _get_ov_core(cache_dir: Optional[Path] = None):
    """Return a thread-safe singleton `openvino.Core` with persistent NPU blob caching."""
    global _OV_CORE_SINGLETON, _OV_CACHE_CONFIGURED
    from live3d.runtime_paths import register_npu_dll_dirs

    register_npu_dll_dirs()
    import openvino as ov

    with _OV_LOCK:
        if _OV_CORE_SINGLETON is None:
            _OV_CORE_SINGLETON = ov.Core()
        if cache_dir is not None:
            ov_cache = (cache_dir / "openvino_npu").resolve()
            ov_cache.mkdir(parents=True, exist_ok=True)
            cache_str = str(ov_cache)
            if _OV_CACHE_CONFIGURED != cache_str:
                try:
                    _OV_CORE_SINGLETON.set_property({"CACHE_DIR": cache_str})
                    _OV_CACHE_CONFIGURED = cache_str
                except Exception as exc:
                    print(f"[NPU:Intel] OpenVINO CACHE_DIR note: {exc}")
        return _OV_CORE_SINGLETON


class OpenVINONPUSession:
    """Zero-copy `onnxruntime.InferenceSession`-compatible wrapper around Intel OpenVINO NPU.

    Compiles static ONNX models directly onto Intel® AI Boost NPU (`"NPU"`) in FP16 with
    `PERFORMANCE_HINT=LATENCY` and persistent Level-Zero disk caching, using a dedicated
    pre-allocated `InferRequest` and zero-copy shared-memory input tensors (0% GPU usage).
    """

    def __init__(self, model_path: Path, cache_dir: Path) -> None:
        import openvino as ov

        self._ov = ov
        core = _get_ov_core(cache_dir)
        avail = list(core.available_devices)
        npu_devs = [d for d in avail if d == "NPU" or d.startswith("NPU.")]
        if not npu_devs:
            raise RuntimeError(
                f"OpenVINO did not detect an active Intel NPU device (available_devices={avail}). "
                "Please verify Intel(R) AI Boost NPU driver is installed and enabled in Windows Device Manager."
            )

        target_dev = npu_devs[0]
        compile_cfg = {"PERFORMANCE_HINT": "LATENCY"}
        self.device_label = "Intel AI Boost NPU (OpenVINO FP16)"

        try:
            full_name = str(core.get_property(target_dev, "FULL_DEVICE_NAME")).strip()
            if full_name:
                self.device_label = f"{full_name} (OpenVINO NPU)"
        except Exception:
            pass

        try:
            self._compiled = core.compile_model(str(model_path), target_dev, compile_cfg)
        except Exception as primary_exc:
            # Zero-GPU heterogeneous fallback for early Meteor Lake NPU drivers (strictly NPU+CPU, 0% GPU!)
            print(f"[NPU:Intel] Pure '{target_dev}' compile fallback -> HETERO:{target_dev},CPU ({primary_exc})")
            self._compiled = core.compile_model(
                str(model_path), f"HETERO:{target_dev},CPU", compile_cfg
            )
            self.device_label = f"{self.device_label} [HETERO NPU]"

        self._infer_req = self._compiled.create_infer_request()
        self._inputs: List[_InputMeta] = []
        self._name_to_idx: Dict[str, int] = {}

        for idx, inp in enumerate(self._compiled.inputs):
            names = list(inp.get_names())
            name = names[0] if names else f"input_{idx}"
            shape = [int(d) for d in inp.shape]
            self._inputs.append(_InputMeta(name=name, shape=shape))
            self._name_to_idx[name] = idx
            for alias in names:
                self._name_to_idx[alias] = idx

        self._num_outputs = len(self._compiled.outputs)
        _set_session_npu_info(
            self,
            {
                "npu_active": True,
                "npu_nodes": 1,
                "cpu_nodes": 0,
                "npu_ms": 0.0,
                "cpu_ms": 0.0,
                "strategy": "openvino_npu",
            },
        )

    def get_inputs(self) -> List[_InputMeta]:
        return self._inputs

    def get_providers(self) -> List[str]:
        return ["OpenVINONPUExecutionProvider"]

    def run(self, _output_names: Any, input_feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
        ov = self._ov
        req = self._infer_req
        for name, arr in input_feed.items():
            idx = self._name_to_idx[name]
            contig = np.ascontiguousarray(arr, dtype=np.float32)
            req.set_tensor(idx, ov.Tensor(contig, shared_memory=True))
        req.infer()
        return [req.get_output_tensor(i).data.copy() for i in range(self._num_outputs)]


def probe_openvino_npu() -> Tuple[bool, str, str]:
    """Check if bundled OpenVINO runtime sees an active Intel NPU.

    Returns `(is_ready, description, openvino_version)`.
    """
    try:
        import openvino as ov

        ov_ver = getattr(ov, "__version__", "installed")
        core = _get_ov_core()
        avail = list(core.available_devices)
        npu_devs = [d for d in avail if d == "NPU" or d.startswith("NPU.")]
        if npu_devs:
            dev = npu_devs[0]
            try:
                fname = str(core.get_property(dev, "FULL_DEVICE_NAME")).strip()
            except Exception:
                fname = "Intel(R) AI Boost"
            return True, f"OpenVINO {ov_ver} ({fname} [{dev}])", ov_ver
        return False, f"OpenVINO {ov_ver} (devices: {', '.join(avail) or 'none'})", ov_ver
    except ImportError:
        return False, "OpenVINO not installed", "not installed"
    except Exception as exc:
        return False, f"OpenVINO error: {exc}", "error"


def run_winml_ep_probe_cli() -> int:
    """Subprocess entry point (`--winml-ep-probe`) to query Windows ML 2.0 EP catalog safely.

    Discovers and activates BOTH AMD `VitisAIExecutionProvider` and Intel `OpenVINOExecutionProvider`
    from Windows 11's `ExecutionProviderCatalog` without COM apartment conflicts on UI threads.
    """
    eps: Dict[str, str] = {}
    target_names = {"VitisAIExecutionProvider", "OpenVINOExecutionProvider"}
    try:
        from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import (
            InitializeOptions,
            initialize,
        )
        import winui3.microsoft.windows.ai.machinelearning as winml

        opts = getattr(
            InitializeOptions,
            "ON_NO_MATCH_DO_NOT_SHOW_UI",
            InitializeOptions.ON_NO_MATCH_SHOW_UI,
        )
        if "--show-ui" in sys.argv:
            opts = InitializeOptions.ON_NO_MATCH_SHOW_UI

        with initialize(options=opts):
            catalog = winml.ExecutionProviderCatalog.get_default()
            for provider in catalog.find_all_providers():
                if provider.name not in target_names:
                    continue
                state = provider.ready_state
                if state in (
                    winml.ExecutionProviderReadyState.NOT_PRESENT,
                    winml.ExecutionProviderReadyState.NOT_READY,
                ):
                    res = provider.ensure_ready_async().get()
                    if res.status != winml.ExecutionProviderReadyResultState.SUCCESS:
                        continue
                if provider.library_path:
                    eps[provider.name] = provider.library_path
    except Exception as exc:
        sys.stderr.write(f"winml_probe_error: {exc}\n")
    print(json.dumps(eps))
    return 0


_LAST_WINML_PROBE_ERR: str = ""
_ADDED_DLL_DIRS: set[str] = set()
_DLL_DIR_HANDLES: List[Any] = []


def _ensure_dll_search_path(directory: Path) -> None:
    """Add `directory` to both Windows DLL search list and PATH (prevents WinError 1114)."""
    if sys.platform != "win32" or not directory.exists():
        return
    resolved = str(directory.resolve())
    if resolved in _ADDED_DLL_DIRS:
        return
    _ADDED_DLL_DIRS.add(resolved)
    if hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))
        except OSError:
            pass
    cur_path = os.environ.get("PATH", "")
    if resolved.lower() not in cur_path.lower():
        os.environ["PATH"] = f"{resolved};{cur_path}" if cur_path else resolved


def _set_ucrt_env_var(name: str, value: str) -> None:
    """Write an env var to Python, Win32 kernel32, AND MSVC UCRT (`ucrtbase.dll!_wputenv_s`).

    Required to prevent `0xC0000409` native crash in `Microsoft.WinML.AMD.NPU.EP.Framework.2`
    (`2.1000.81.0`, `waic_mlir.dll`) where `getenv("Runtime.disable_residency_controller")`
    reads UCRT's `_environ` table directly (WindowsAppSDK#7027).
    """
    os.environ[name] = value
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetEnvironmentVariableW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        kernel32.SetEnvironmentVariableW.restype = wintypes.BOOL
        kernel32.SetEnvironmentVariableW(name, value)
    except Exception:
        pass
    for crt_name in ("ucrtbase.dll", "msvcrt.dll"):
        try:
            import ctypes
            from ctypes import wintypes

            crt = ctypes.CDLL(crt_name)
            fn = crt._wputenv_s
            fn.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            fn.restype = ctypes.c_int
            fn(name, value)
        except Exception:
            continue


def _register_ort_ep_library(ort, ep_name: str, lib_path: str, source_label: str) -> Tuple[bool, str]:
    """Safely register an external ONNX Runtime Plugin EP DLL (resolving transitive DLL deps)."""
    # Protect against VitisAI EP 2.1000.81.0 residency controller crash (WindowsAppSDK#7027)
    _set_ucrt_env_var("Runtime.disable_residency_controller", "false")

    dll = Path(lib_path)
    if not dll.exists():
        return False, f"DLL missing: {lib_path}"

    # Ensure onnxruntime_providers_shared.dll (inside onnxruntime/capi) and EP folder DLLs resolve
    ort_file = getattr(ort, "__file__", None)
    if ort_file:
        _ensure_dll_search_path(Path(ort_file).resolve().parent / "capi")
    _ensure_dll_search_path(dll.parent)
    if dll.parent.name.lower() == "executionprovider":
        _ensure_dll_search_path(dll.parent.parent)

    # Check if already present in ORT EP devices
    get_ep_devs = getattr(ort, "get_ep_devices", None)
    if callable(get_ep_devs):
        try:
            if any(getattr(d, "ep_name", "") == ep_name for d in get_ep_devs()):
                _REGISTERED_LIBS[ep_name] = str(dll)
                _REGISTRATION_SOURCES[ep_name] = source_label
                return True, source_label
        except Exception:
            pass

    reg_fn = getattr(ort, "register_execution_provider_library", None)
    if not callable(reg_fn):
        return False, f"ONNX Runtime {getattr(ort, '__version__', '?')} lacks register_execution_provider_library"

    try:
        reg_fn(ep_name, str(dll))
        _REGISTERED_LIBS[ep_name] = str(dll)
        _REGISTRATION_SOURCES[ep_name] = source_label
        print(f"[NPU] Registered {ep_name} <- {source_label} ({dll})")
        return True, source_label
    except Exception as exc:
        msg = str(exc)
        if "already registered" in msg.lower():
            _REGISTERED_LIBS[ep_name] = str(dll)
            _REGISTRATION_SOURCES[ep_name] = source_label
            return True, source_label
        print(f"[NPU] Failed registering {ep_name} from {dll}: {exc}")
        return False, f"{dll.name}: {exc}"


def _discover_ryzen_ai_install_dirs() -> List[Path]:
    dirs: List[Path] = []
    env_path = os.environ.get("RYZEN_AI_INSTALLATION_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            dirs.append(p)

    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "RyzenAI"
    if prog_files.exists():
        for child in sorted(prog_files.iterdir(), reverse=True):
            if child.is_dir() and child not in dirs:
                dirs.append(child)
    return dirs


def _discover_windows_appx_ep_dlls(vendor: str) -> List[Tuple[Path, str]]:
    """Locate pre-installed Windows 11 Update / WinML AppX NPU EP DLLs directly via Get-AppxPackage.

    Works instantaneously on Windows 11 24H2/25H2 Copilot+ / Ryzen AI PCs even without
    requiring the WindowsAppSDK bootstrapper runtime to be loaded first!
    """
    if sys.platform != "win32":
        return []

    if vendor == "amd":
        pattern = "WinML\\.AMD\\.NPU|AMD\\.VitisAI|VitisAI"
        dll_names = ("onnxruntime_vitisai_ep.dll", "onnxruntime_providers_vitisai.dll")
    else:
        pattern = "WinML\\.Intel|OpenVINO"
        dll_names = ("onnxruntime_openvino_ep.dll", "onnxruntime_providers_openvino.dll")

    ps_cmd = (
        f"Get-AppxPackage | Where-Object {{ $_.Name -match '{pattern}' }} | "
        "Sort-Object { [version]$_.Version } -Descending | "
        "Select-Object Name, Version, InstallLocation | ConvertTo-Json -Compress"
    )
    found: List[Tuple[Path, str]] = []
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=6.0,
            creationflags=creationflags,
        )
        out = proc.stdout.strip()
        if not out:
            return []
        parsed = json.loads(out)
        pkgs = [parsed] if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        for pkg in pkgs:
            loc = pkg.get("InstallLocation")
            if not loc:
                continue
            base = Path(loc)
            pkg_label = f"Windows 11 AppX ({pkg.get('Name', 'WinML')} {pkg.get('Version', '')})".strip()
            for sub in (base / "ExecutionProvider", base / "bin", base):
                if not sub.exists():
                    continue
                for dname in dll_names:
                    cand = sub / dname
                    if cand.exists():
                        found.append((cand, pkg_label))
    except Exception as exc:
        print(f"[NPU:AppX] Scan note ({vendor}): {exc}")
    return found


def _probe_winml_catalog(show_ui: bool = False, timeout_sec: float = 120.0) -> Dict[str, str]:
    global _LAST_WINML_PROBE_ERR
    if sys.platform != "win32":
        return {}

    from live3d.runtime_paths import is_frozen

    if is_frozen():
        cmd = [sys.executable, "--winml-ep-probe"]
    else:
        main_py = Path(__file__).resolve().parent.parent / "main.py"
        cmd = [sys.executable, str(main_py), "--winml-ep-probe"]
    if show_ui:
        cmd.append("--show-ui")

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=creationflags,
        )
        err_txt = (proc.stderr or "").strip()
        if err_txt:
            _LAST_WINML_PROBE_ERR = err_txt.splitlines()[-1]
            print(f"[NPU:WinML] Probe stderr: {_LAST_WINML_PROBE_ERR}")
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items() if v}
    except Exception as exc:
        _LAST_WINML_PROBE_ERR = str(exc)
        print(f"[NPU:WinML] Probe skipped: {exc}")
    return {}


def ensure_vitisai_provider_registered(show_ui: bool = False) -> Tuple[bool, str]:
    """Ensure AMD `VitisAIExecutionProvider` is registered in ONNX Runtime via 4 cascading paths."""
    from live3d.runtime_paths import get_bundle_dir, register_npu_dll_dirs

    register_npu_dll_dirs()
    import onnxruntime as ort

    # 1. Already registered as a WinML / Local Plugin EP DLL (preserve plugin EP source!)
    cached_lib = _REGISTERED_LIBS.get("VitisAIExecutionProvider")
    if cached_lib and os.path.exists(cached_lib):
        return True, _REGISTRATION_SOURCES.get("VitisAIExecutionProvider", "Windows ML VitisAI")

    # 2. Native / Conda VitisAIExecutionProvider built directly into onnxruntime wheel
    if "VitisAIExecutionProvider" in ort.get_available_providers():
        src = "Bundled VitisAIExecutionProvider (Ryzen AI)"
        _REGISTRATION_SOURCES["VitisAIExecutionProvider"] = src
        return True, src

    if sys.platform != "win32":
        return False, "Non-Windows platform"

    errors: List[str] = []

    # 2. Direct Windows 11 AppX WinML AMD NPU EP Package (instant, zero WinAppSDK bootstrap needed!)
    for dll, pkg_label in _discover_windows_appx_ep_dlls("amd"):
        ok, msg = _register_ort_ep_library(ort, "VitisAIExecutionProvider", str(dll), pkg_label)
        if ok:
            return True, msg
        errors.append(msg)

    # 3. Local Ryzen AI Software Deployment (`onnxruntime_vitisai_ep.dll` or `onnxruntime_providers_vitisai.dll`)
    bundle = get_bundle_dir()
    local_candidates: List[Path] = [
        bundle / "ryzen_ai_dlls" / "onnxruntime_vitisai_ep.dll",
        bundle / "ryzen_ai_dlls" / "onnxruntime_providers_vitisai.dll",
    ]
    for rai_dir in _discover_ryzen_ai_install_dirs():
        for sub in ("deployment", "voe-4.0-win_amd64"):
            local_candidates.append(rai_dir / sub / "onnxruntime_vitisai_ep.dll")
            local_candidates.append(rai_dir / sub / "onnxruntime_providers_vitisai.dll")

    for dll in local_candidates:
        if dll.exists():
            ok, msg = _register_ort_ep_library(
                ort, "VitisAIExecutionProvider", str(dll), f"Ryzen AI Local ({dll.parent.name})"
            )
            if ok:
                return True, msg
            errors.append(msg)

    # 4. Windows ML 2.0 ExecutionProviderCatalog (auto-downloads signed AMD NPU EP from Microsoft Store / WU!)
    winml_eps = _probe_winml_catalog(show_ui=show_ui)
    for ep_name, lib_path in winml_eps.items():
        if lib_path and os.path.exists(lib_path):
            ok, msg = _register_ort_ep_library(
                ort, ep_name, lib_path, f"Windows ML 2.0 Catalog ({Path(lib_path).name})"
            )
            if ok and ep_name == "VitisAIExecutionProvider":
                return True, msg
            if not ok and ep_name == "VitisAIExecutionProvider":
                errors.append(msg)

    # Re-scan AppX once in case WinML Catalog just downloaded the package
    if winml_eps or show_ui:
        for dll, pkg_label in _discover_windows_appx_ep_dlls("amd"):
            ok, msg = _register_ort_ep_library(ort, "VitisAIExecutionProvider", str(dll), pkg_label)
            if ok:
                return True, msg

    detail = errors[-1] if errors else (_LAST_WINML_PROBE_ERR or "VitisAI EP AppX / WinAppSDK not found")
    return False, f"VitisAIExecutionProvider not active ({detail})"


def ensure_intel_npu_ready(show_ui: bool = False) -> Tuple[bool, str]:
    """Ensure Intel NPU runtime is ready (bundled OpenVINO NPU plugin, AppX, or Windows ML 2.0)."""
    ov_ok, ov_desc, _ = probe_openvino_npu()
    if ov_ok:
        return True, ov_desc

    if sys.platform != "win32":
        return False, ov_desc

    import onnxruntime as ort

    if "OpenVINOExecutionProvider" in ort.get_available_providers():
        return True, "ONNX Runtime OpenVINOExecutionProvider"

    cached = _REGISTERED_LIBS.get("OpenVINOExecutionProvider")
    if cached and os.path.exists(cached):
        return True, _REGISTRATION_SOURCES.get("OpenVINOExecutionProvider", "Windows ML OpenVINO")

    for dll, pkg_label in _discover_windows_appx_ep_dlls("intel"):
        ok, msg = _register_ort_ep_library(ort, "OpenVINOExecutionProvider", str(dll), pkg_label)
        if ok:
            return True, msg

    winml_eps = _probe_winml_catalog(show_ui=show_ui)
    lib_path = winml_eps.get("OpenVINOExecutionProvider")
    if lib_path and os.path.exists(lib_path):
        ok, msg = _register_ort_ep_library(
            ort, "OpenVINOExecutionProvider", lib_path, f"Windows ML 2.0 OpenVINO ({Path(lib_path).name})"
        )
        if ok:
            return True, msg

    return False, ov_desc


def detect_amd_npu_hardware() -> Tuple[bool, str, str]:
    """Query Windows PnP for AMD Ryzen AI NPU (PCI\\VEN_1022&DEV_17F0 XDNA 2 or DEV_1502 XDNA)."""
    if sys.platform != "win32":
        return False, "N/A", "N/A"

    ps_cmd = (
        "Get-PnpDevice -PresentOnly | "
        "Where-Object { $_.InstanceId -match 'VEN_1022&DEV_(17F0|1502)' -or "
        "($_.InstanceId -match 'VEN_1022' -and $_.FriendlyName -match 'IPU|NPU|Ryzen AI') } | "
        "Select-Object -First 1 FriendlyName, InstanceId | ConvertTo-Json -Compress"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    name = "Not Detected"
    detected = False
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=6.0,
            creationflags=creationflags,
        )
        out = proc.stdout.strip()
        if out.startswith("{"):
            info = json.loads(out)
            fname = info.get("FriendlyName") or "AMD Ryzen AI NPU"
            inst = (info.get("InstanceId") or "").upper()
            tag = "XDNA 2 (50+ TOPS)" if "17F0" in inst else "XDNA"
            name = f"{fname} [{tag}]"
            detected = True
    except Exception:
        pass

    drv_ver = "N/A"
    if detected:
        ps_drv = (
            "Get-CimInstance Win32_PnPSignedDriver | "
            "Where-Object { $_.DeviceID -match 'VEN_1022&DEV_(17F0|1502)' } | "
            "Select-Object -First 1 -ExpandProperty DriverVersion"
        )
        try:
            proc2 = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_drv],
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=creationflags,
            )
            if proc2.stdout.strip():
                drv_ver = proc2.stdout.strip().splitlines()[0]
        except Exception:
            pass

    return detected, name, drv_ver


def detect_intel_npu_hardware() -> Tuple[bool, str, str]:
    """Query Windows PnP for Intel Core Ultra NPU (Intel® AI Boost: Meteor/Lunar/Arrow/Panther Lake)."""
    if sys.platform != "win32":
        return False, "N/A", "N/A"

    ps_cmd = (
        "Get-PnpDevice -PresentOnly | "
        "Where-Object { $_.InstanceId -match 'VEN_8086&DEV_(7D1D|643E|AD1D|B03E)' -or "
        "($_.InstanceId -match 'VEN_8086' -and $_.FriendlyName -match 'AI Boost|Intel.*NPU') } | "
        "Select-Object -First 1 FriendlyName, InstanceId | ConvertTo-Json -Compress"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    name = "Not Detected"
    detected = False
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=6.0,
            creationflags=creationflags,
        )
        out = proc.stdout.strip()
        if out.startswith("{"):
            info = json.loads(out)
            fname = info.get("FriendlyName") or "Intel(R) AI Boost"
            inst = (info.get("InstanceId") or "").upper()
            if "643E" in inst:
                gen = "NPU 4000 (Core Ultra Series 2 Lunar Lake)"
            elif "AD1D" in inst:
                gen = "NPU 3720 (Core Ultra Series 2 Arrow Lake)"
            elif "7D1D" in inst:
                gen = "NPU 3720 (Core Ultra Series 1 Meteor Lake)"
            elif "B03E" in inst:
                gen = "NPU 5000 (Core Ultra Series 3 Panther Lake)"
            else:
                gen = "Intel AI Boost"
            name = f"{fname} [{gen}]"
            detected = True
    except Exception:
        pass

    drv_ver = "N/A"
    if detected:
        ps_drv = (
            "Get-CimInstance Win32_PnPSignedDriver | "
            "Where-Object { $_.DeviceID -match 'VEN_8086&DEV_(7D1D|643E|AD1D|B03E)' -or "
            "$_.DeviceName -match 'AI Boost' } | "
            "Select-Object -First 1 -ExpandProperty DriverVersion"
        )
        try:
            proc2 = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_drv],
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=creationflags,
            )
            if proc2.stdout.strip():
                drv_ver = proc2.stdout.strip().splitlines()[0]
        except Exception:
            pass

    return detected, name, drv_ver


def check_winappsdk_installed() -> bool:
    if sys.platform != "win32":
        return False
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "if (Get-AppxPackage -Name 'Microsoft.WindowsAppRuntime.*') { 'YES' } else { 'NO' }",
            ],
            capture_output=True,
            text=True,
            timeout=6.0,
            creationflags=creationflags,
        )
        return "YES" in proc.stdout
    except Exception:
        return False


def _make_dummy_feeds(sess: Any) -> Dict[str, np.ndarray]:
    feeds: Dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        feeds[inp.name] = np.zeros(shape, dtype=np.float32)
    return feeds


def _profile_ort_session_offload(sess: Any, strategy_name: str) -> Dict[str, Any]:
    """Run 1 dummy inference on a profiling-enabled ORT session and count real NPU vs CPU/GPU nodes.

    Calling `sess.end_profiling()` immediately disables profiling on `sess`, leaving the loaded
    session ready for zero-overhead production inference.
    """
    info: Dict[str, Any] = {
        "npu_active": False,
        "npu_nodes": 0,
        "cpu_nodes": 0,
        "gpu_nodes": 0,
        "npu_ms": 0.0,
        "cpu_ms": 0.0,
        "strategy": strategy_name,
    }
    prof_path_str: Optional[str] = None
    try:
        feeds = _make_dummy_feeds(sess)
        sess.run(None, feeds)
        prof_path_str = sess.end_profiling()
        if prof_path_str and os.path.exists(prof_path_str):
            with open(prof_path_str, "r", encoding="utf-8", errors="ignore") as f:
                events = json.load(f)
            if isinstance(events, list):
                npu_us = 0.0
                cpu_us = 0.0
                for ev in events:
                    if not isinstance(ev, dict) or ev.get("cat") != "Node":
                        continue
                    args = ev.get("args") or {}
                    prov = str(args.get("provider", ""))
                    op_name = str(args.get("op_name", ""))
                    ev_name = str(ev.get("name", ""))
                    dur = float(ev.get("dur", 0.0) or 0.0)
                    prov_u = prov.upper()
                    if (
                        "VITIS" in prov_u
                        or "NPU" in prov_u
                        or "QNN" in prov_u
                        or "OPENVINO" in prov_u
                        or op_name == "EPContext"
                        or "VAIML" in ev_name.upper()
                        or "VITISAI" in ev_name.upper()
                    ):
                        info["npu_nodes"] += 1
                        npu_us += dur
                    elif "DML" in prov_u or "CUDA" in prov_u or "DIRECTML" in prov_u:
                        info["gpu_nodes"] += 1
                    elif "CPU" in prov_u:
                        info["cpu_nodes"] += 1
                        cpu_us += dur
                info["npu_ms"] = round(npu_us / 1000.0, 2)
                info["cpu_ms"] = round(cpu_us / 1000.0, 2)
                info["npu_active"] = bool(info["npu_nodes"] > 0 and info["gpu_nodes"] == 0)
    except Exception as exc:
        print(f"[NPU:Profile] Profiling note ({strategy_name}): {exc}")
    finally:
        if prof_path_str:
            try:
                Path(prof_path_str).unlink(missing_ok=True)
            except Exception:
                pass
    _set_session_npu_info(sess, info)
    return info


def _select_amd_ep_devices(ort) -> Tuple[List[Any], List[Any]]:
    """Return `(npu_devs, cpu_devs)` from `ort.get_ep_devices()`, preferring HardwareDeviceType.NPU."""
    get_ep_devs = getattr(ort, "get_ep_devices", None)
    if not callable(get_ep_devs):
        return [], []
    try:
        all_devs = list(get_ep_devs())
    except Exception:
        return [], []

    vai_all = [d for d in all_devs if getattr(d, "ep_name", "") == "VitisAIExecutionProvider"]
    npu_type = getattr(getattr(ort, "OrtHardwareDeviceType", None), "NPU", None)
    if npu_type is not None:
        vai_npu = [
            d for d in vai_all if getattr(getattr(d, "device", None), "type", None) == npu_type
        ]
        if vai_npu:
            vai_all = vai_npu
    cpu_devs = [d for d in all_devs if getattr(d, "ep_name", "") == "CPUExecutionProvider"]
    return vai_all, cpu_devs


def _apply_amd_winml_session_options(
    ort,
    so: Any,
    strat_id: str,
    npu_devs: List[Any],
    config_path: Optional[Path] = None,
) -> None:
    """Configure ORT SessionOptions for an AMD WinML Plugin EP strategy.

    NOTE: Never call `add_provider_for_devices` on `CPUExecutionProvider` — CPU EP is built-in
    and automatically appended as fallback by ORT; passing CPU to `add_provider_for_devices`
    can trigger native errors on ORT 1.25 + WinML 1.8.
    """
    if strat_id == "winml_prefer_npu":
        policy = getattr(getattr(ort, "OrtExecutionProviderDevicePolicy", None), "PREFER_NPU", None)
        if policy is None:
            raise RuntimeError("OrtExecutionProviderDevicePolicy.PREFER_NPU unavailable")
        so.set_provider_selection_policy(policy)
    elif strat_id == "winml_npu_dev":
        if not npu_devs:
            raise RuntimeError("No VitisAIExecutionProvider NPU device found")
        so.add_provider_for_devices([npu_devs[0]], {})
    elif strat_id == "winml_npu_dev_cfg":
        if not npu_devs:
            raise RuntimeError("No VitisAIExecutionProvider NPU device found")
        opts: Dict[str, str] = {}
        if config_path is not None and config_path.exists():
            opts["config_file"] = str(config_path.resolve())
        so.add_provider_for_devices([npu_devs[0]], opts)
    else:
        raise ValueError(f"Unknown WinML strategy: {strat_id}")


def _ctx_has_ep_context(ctx_path: Path) -> bool:
    """Verify a compiled `*_ctx.onnx` genuinely embeds VitisAI `EPContext` NPU machine code.

    If `ModelCompiler` silently fell back to CPU, the saved `.onnx` contains only CPU nodes
    and NO `"EPContext"` op — rejecting it prevents fake CPU-only caches from masquerading as NPU.
    """
    if not ctx_path.exists() or ctx_path.stat().st_size < 128:
        return False
    try:
        data = ctx_path.read_bytes()
        return b"EPContext" in data
    except Exception:
        return False


def run_npu_compile_probe_cli(spec_path_str: str) -> int:
    """Isolated worker entry (`--npu-compile-probe <spec.json>`) for AMD WinML compilation.

    Running untested VitisAI EP compilation inside a child process guarantees that any native
    C++ fatal abort (`0xC0000409` / `0xC0000005` inside `onnxruntime_vitisai_ep.dll`) only
    terminates this worker and NEVER crashes the main `Live3D-NPU.exe` GUI application.
    """
    _set_ucrt_env_var("Runtime.disable_residency_controller", "false")
    import onnxruntime as ort

    result: Dict[str, Any] = {
        "ok": False,
        "npu_active": False,
        "has_ep_context": False,
        "npu_nodes": 0,
        "cpu_nodes": 0,
        "gpu_nodes": 0,
        "npu_ms": 0.0,
        "cpu_ms": 0.0,
        "measured_ms": 0.0,
        "used_ctx": False,
        "providers": [],
        "error": "",
    }
    try:
        spec = json.loads(Path(spec_path_str).read_text(encoding="utf-8"))
        model_path = Path(spec["model_path"])
        ctx_out_path = Path(spec["ctx_out_path"])
        strat_id = str(spec["strategy_id"])
        use_compiler = bool(spec.get("use_compiler", False))
        cfg_str = spec.get("config_path") or ""
        config_path = Path(cfg_str) if cfg_str else None
        cache_dir = Path(spec["cache_dir"])
        cache_key = str(spec["cache_key"])
        cache_dir.mkdir(parents=True, exist_ok=True)

        ensure_vitisai_provider_registered(show_ui=False)
        npu_devs, _ = _select_amd_ep_devices(ort)
        prof_prefix = str((cache_dir / f"_prof_{cache_key}_{strat_id}").resolve())
        cpu_threads = min(8, max(4, (os.cpu_count() or 8) // 2))

        target_file = model_path
        created_ctx = False

        if strat_id.startswith("winml_"):
            if use_compiler and hasattr(ort, "ModelCompiler"):
                comp_opts = ort.SessionOptions()
                comp_opts.log_severity_level = 2
                comp_opts.add_session_config_entry("ep.context_embed_mode", "1")
                _apply_amd_winml_session_options(ort, comp_opts, strat_id, npu_devs, config_path)
                if ctx_out_path.exists():
                    ctx_out_path.unlink(missing_ok=True)
                compiler = ort.ModelCompiler(comp_opts, str(model_path))
                compiler.compile_to_file(str(ctx_out_path))
                if _ctx_has_ep_context(ctx_out_path):
                    target_file = ctx_out_path
                    created_ctx = True
                    result["has_ep_context"] = True
                else:
                    # Compiled file has no EPContext (silent CPU fallback) -> discard immediately
                    ctx_out_path.unlink(missing_ok=True)

            run_opts = ort.SessionOptions()
            run_opts.log_severity_level = 2
            run_opts.intra_op_num_threads = cpu_threads
            run_opts.inter_op_num_threads = 1
            run_opts.enable_profiling = True
            run_opts.profile_file_prefix = prof_prefix
            _apply_amd_winml_session_options(ort, run_opts, strat_id, npu_devs, config_path)
            sess = ort.InferenceSession(str(target_file), sess_options=run_opts)
        else:
            # Legacy native Ryzen AI VitisAIExecutionProvider
            vai_opts: Dict[str, str] = {
                "cache_dir": str(cache_dir.resolve()),
                "cache_key": cache_key,
                "enable_cache_file_io_in_mem": "0",
            }
            if strat_id == "legacy_vitisai_cfg" and config_path is not None and config_path.exists():
                vai_opts["config_file"] = str(config_path.resolve())
            run_opts = ort.SessionOptions()
            run_opts.log_severity_level = 2
            run_opts.intra_op_num_threads = cpu_threads
            run_opts.inter_op_num_threads = 1
            run_opts.enable_profiling = True
            run_opts.profile_file_prefix = prof_prefix
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=run_opts,
                providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                provider_options=[vai_opts, {}],
            )

        info = _profile_ort_session_offload(sess, f"{strat_id}{'_mc' if use_compiler else '_direct'}")
        result.update(info)
        result["ok"] = True
        result["used_ctx"] = created_ctx and bool(info.get("npu_active"))
        if info.get("npu_active"):
            # Measure steady-state unprofiled wall-clock latency across 3 runs
            feeds = _make_dummy_feeds(sess)
            sess.run(None, feeds)
            t_m0 = time.perf_counter()
            for _ in range(3):
                sess.run(None, feeds)
            result["measured_ms"] = round(((time.perf_counter() - t_m0) * 1000.0) / 3.0, 2)
        try:
            result["providers"] = list(sess.get_providers())
        except Exception:
            pass
        if created_ctx and not info.get("npu_active"):
            ctx_out_path.unlink(missing_ok=True)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    print("PROBE_JSON:" + json.dumps(result), flush=True)
    return 0


def _run_amd_probe_subprocess(spec: Dict[str, Any], timeout_sec: float = 120.0) -> Dict[str, Any]:
    """Run one AMD WinML compile/profile probe inside an isolated child process."""
    from live3d.runtime_paths import is_frozen

    cache_dir = Path(spec["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec_path = cache_dir / f"_probe_spec_{spec['cache_key']}_{os.getpid()}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    if is_frozen():
        cmd = [sys.executable, "--npu-compile-probe", str(spec_path)]
    else:
        main_py = Path(__file__).resolve().parent.parent / "main.py"
        cmd = [sys.executable, str(main_py), "--npu-compile-probe", str(spec_path)]

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=creationflags,
        )
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("PROBE_JSON:"):
                parsed = json.loads(line[len("PROBE_JSON:") :])
                parsed["returncode"] = proc.returncode
                return parsed

        rc = proc.returncode
        hex_rc = f"0x{(rc & 0xFFFFFFFF):08X}" if rc != 0 else "0"
        tail = " | ".join(
            [ln.strip() for ln in ((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines() if ln.strip()][-4:]
        )
        return {
            "ok": False,
            "npu_active": False,
            "returncode": rc,
            "error": f"Worker crashed/exited ({hex_rc}): {tail or 'native DLL abort'}",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "npu_active": False,
            "returncode": -1,
            "error": f"Compile timed out after {int(timeout_sec)}s",
        }
    except Exception as exc:
        return {"ok": False, "npu_active": False, "returncode": -1, "error": str(exc)}
    finally:
        try:
            spec_path.unlink(missing_ok=True)
        except Exception:
            pass


def _build_fast_cpu_session(ort, model_path: Path, reason: str = ""):
    """Build an optimized multi-threaded 0%-GPU CPU fallback session (AVX-512 / Zen 5 tuned)."""
    so = ort.SessionOptions()
    so.log_severity_level = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_cnt = os.cpu_count() or 8
    so.intra_op_num_threads = min(12, max(4, cpu_cnt // 2))
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    _set_session_npu_info(
        sess,
        {
            "npu_active": False,
            "npu_nodes": 0,
            "cpu_nodes": 1,
            "gpu_nodes": 0,
            "npu_ms": 0.0,
            "cpu_ms": 0.0,
            "strategy": "cpu_fallback",
            "reason": reason,
        },
    )
    return sess


def _build_amd_npu_session(
    model_path: Path,
    config_path: Path,
    cache_dir: Path,
    cache_key: str,
    enable_report: bool = False,
):
    _set_ucrt_env_var("Runtime.disable_residency_controller", "false")
    import onnxruntime as ort

    vai_ready, vai_src = ensure_vitisai_provider_registered(show_ui=False)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Fresh v230 cache key so Pure-CNN MiDaS 224x384 & cleaned ViT QDQ models are benchmark-selected
    v230_key = f"{cache_key}_v230"
    meta_path = cache_dir / f"{v230_key}_probe.meta.json"

    # Candidate model priority for AMD XDNA 2 WinML Store EP (`2.1000.81.0` / `1.8.80.0`):
    #   1. Pre-compiled genuine EPContext (`*_ctx.onnx` beside model, loads in <0.9s!)
    #   2. Static QDQ A8W8  (`*_u8s8.onnx`: QUInt8 activations + QInt8 weights — XDNA 2 X2 INT8 native & AVX2 Q/DQ!)
    #   3. Static QDQ A16W8 (`*_qdq.onnx` : QUInt16 activations + QInt8 weights — high dynamic range fallback)
    #   4. Original FP32 ONNX
    ctx_beside = model_path.with_name(f"{model_path.stem}_ctx.onnx")
    qdq_u8s8 = model_path.with_name(f"{model_path.stem}_u8s8.onnx")
    qdq_a16w8 = model_path.with_name(f"{model_path.stem}_qdq.onnx")

    has_beside_ctx = _ctx_has_ep_context(ctx_beside)
    qdq_candidates: List[Path] = [p for p in (qdq_u8s8, qdq_a16w8) if p.exists()]

    sig_files: List[Path] = []
    if has_beside_ctx:
        sig_files.append(ctx_beside)
    sig_files.extend(qdq_candidates)
    sig_files.append(model_path)

    model_sig = "|".join(
        f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in sig_files if p.exists()
    )

    npu_devs, _ = _select_amd_ep_devices(ort)
    is_plugin_ep = bool(_REGISTERED_LIBS.get("VitisAIExecutionProvider")) or bool(npu_devs)
    has_legacy_vai = "VitisAIExecutionProvider" in ort.get_available_providers()

    if not vai_ready and not has_legacy_vai and not npu_devs:
        raise RuntimeError(
            f"AMD Ryzen AI NPU is not active ({vai_src}). "
            "Please install AMD NPU Driver (32.0.203.280+) or click 'One-Click Enable Windows NPU Runtime'."
        )

    def _load_verified_strategy(
        target_model: Path, strat_id: str, npu_nodes: int, label: str
    ):
        _set_ucrt_env_var("Runtime.disable_residency_controller", "false")
        so = ort.SessionOptions()
        so.log_severity_level = 2
        so.intra_op_num_threads = min(6, max(2, (os.cpu_count() or 8) // 4))
        so.inter_op_num_threads = 1
        if strat_id.startswith("winml_"):
            _apply_amd_winml_session_options(ort, so, strat_id, npu_devs, config_path)
            sess = ort.InferenceSession(str(target_model), sess_options=so)
        else:
            vai_opts: Dict[str, str] = {
                "cache_dir": str(cache_dir.resolve()),
                "cache_key": v230_key,
                "enable_cache_file_io_in_mem": "0",
            }
            if strat_id == "legacy_vitisai_cfg" and config_path.exists():
                vai_opts["config_file"] = str(config_path.resolve())
            sess = ort.InferenceSession(
                str(target_model),
                sess_options=so,
                providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                provider_options=[vai_opts, {}],
            )
        _set_session_npu_info(
            sess,
            {
                "npu_active": True,
                "npu_nodes": npu_nodes,
                "cpu_nodes": 0,
                "gpu_nodes": 0,
                "npu_ms": 0.0,
                "cpu_ms": 0.0,
                "strategy": strat_id,
            },
        )
        return sess, label

    # --- Fast Path: Check cached probe result from an earlier verified run ---
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("sig") == model_sig and meta.get("vai_src") == vai_src:
                if meta.get("npu_supported"):
                    saved_target = Path(meta["target_file"])
                    saved_strat = str(meta["strategy"])
                    if saved_target.exists():
                        lbl = (
                            "AMD XDNA 2 NPU (WinML VitisAI)"
                            if saved_strat.startswith("winml_")
                            else "AMD XDNA NPU (VitisAI BF16)"
                        )
                        print(
                            f"[NPU:AMD] Fast-loading verified NPU cache: {saved_target.name} "
                            f"({saved_strat}, ~{meta.get('measured_ms', '?')}ms)"
                        )
                        return _load_verified_strategy(
                            saved_target, saved_strat, int(meta.get("npu_nodes", 1)), lbl
                        )
                else:
                    reason = str(meta.get("reason", "0 NPU ops"))
                    print(f"[NPU:AMD] Using cached safe CPU fallback for {model_path.name} ({reason})")
                    return _build_fast_cpu_session(ort, model_path, reason=reason), "CPU Fallback (0 NPU ops)"
        except Exception as exc:
            print(f"[NPU:AMD] Cache meta reload note ({exc}); re-probing safely...")
            meta_path.unlink(missing_ok=True)

    probe_notes: List[str] = []

    def _probe_one(cand: Path, strat_id: str, use_mc: bool, timeout_s: float = 120.0) -> Tuple[Dict[str, Any], Path]:
        cand_ctx = cache_dir / f"{v230_key}_{cand.stem}_ctx.onnx"
        print(
            f"[NPU:AMD-Probe] Testing {cand.name} | strategy={strat_id} (compiler={use_mc}) in isolated worker..."
        )
        res = _run_amd_probe_subprocess(
            {
                "model_path": str(cand.resolve()),
                "ctx_out_path": str(cand_ctx.resolve()),
                "strategy_id": strat_id,
                "use_compiler": use_mc,
                "config_path": str(config_path.resolve()) if config_path.exists() else "",
                "cache_dir": str(cache_dir.resolve()),
                "cache_key": f"{v230_key}_{cand.stem}",
            },
            timeout_sec=timeout_s,
        )
        print(
            f"[NPU:AMD-Probe] Result ({cand.name} / {strat_id} mc={use_mc}): "
            f"ok={res.get('ok')} npu_active={res.get('npu_active')} ep_ctx={res.get('has_ep_context')} "
            f"measured={res.get('measured_ms', 0)}ms "
            f"NPU_ops={res.get('npu_nodes', 0)} ({res.get('npu_ms', 0)}ms) "
            f"CPU_ops={res.get('cpu_nodes', 0)} ({res.get('cpu_ms', 0)}ms) "
            f"GPU_ops={res.get('gpu_nodes', 0)} err={res.get('error', '')}"
        )
        if not (res.get("ok") and res.get("npu_active")):
            err_short = res.get("error") or f"0 NPU ops (CPU={res.get('cpu_nodes', 0)}, GPU={res.get('gpu_nodes', 0)})"
            probe_notes.append(f"{cand.name}/{strat_id}: {err_short}")
        target_f = cand_ctx if (res.get("used_ctx") and _ctx_has_ep_context(cand_ctx)) else cand
        return res, target_f

    def _commit_winner(target_file: Path, strat_id: str, res: Dict[str, Any]):
        lbl = (
            "AMD XDNA 2 NPU (WinML VitisAI)"
            if strat_id.startswith("winml_")
            else "AMD XDNA NPU (VitisAI BF16)"
        )
        try:
            meta_path.write_text(
                json.dumps(
                    {
                        "sig": model_sig,
                        "vai_src": vai_src,
                        "npu_supported": True,
                        "strategy": strat_id,
                        "target_file": str(target_file.resolve()),
                        "npu_nodes": int(res.get("npu_nodes", 1)),
                        "measured_ms": float(res.get("measured_ms", 0.0)),
                        "has_ep_context": bool(res.get("has_ep_context") or _ctx_has_ep_context(target_file)),
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        return _load_verified_strategy(target_file, strat_id, int(res.get("npu_nodes", 1)), lbl)

    # --- Safe Out-of-Process Strategy Probe (NEVER crashes the main GUI process!) ---
    if is_plugin_ep and npu_devs:
        # 1. Pre-compiled EPContext beside model (instant load)
        if has_beside_ctx:
            for strat_id in ("winml_npu_dev", "winml_prefer_npu"):
                res, tf = _probe_one(ctx_beside, strat_id, False, timeout_s=45.0)
                if res.get("ok") and res.get("npu_active"):
                    return _commit_winner(tf, strat_id, res)

        # 2. Static QDQ models: test INT8 u8s8 first; if >25ms and a16w8 also exists, compare and pick fastest!
        qdq_winners: List[Tuple[float, Path, str, Dict[str, Any]]] = []
        winml_strats = (
            ("winml_npu_dev", True),
            ("winml_npu_dev", False),
            ("winml_prefer_npu", True),
            ("winml_prefer_npu", False),
        )
        for q_cand in qdq_candidates:
            for strat_id, use_mc in winml_strats:
                res, tf = _probe_one(q_cand, strat_id, use_mc, timeout_s=120.0)
                if res.get("ok") and res.get("npu_active"):
                    ms = float(res.get("measured_ms") or 999.0)
                    qdq_winners.append((ms, tf, strat_id, res))
                    break
            # Fast-accept if first QDQ candidate (u8s8 INT8) is already <= 25ms!
            if qdq_winners and qdq_winners[0][0] <= 25.0:
                break

        if qdq_winners:
            qdq_winners.sort(key=lambda item: item[0])
            best_ms, best_tf, best_strat, best_res = qdq_winners[0]
            print(f"[NPU:AMD] Selected fastest NPU QDQ model: {best_tf.name} ({best_ms:.1f} ms)")
            return _commit_winner(best_tf, best_strat, best_res)

        # 3. Pure FP32 ONNX (e.g. mpi_stereo_*.onnx): run 1 fast probe instead of 4 slow probes
        res, tf = _probe_one(model_path, "winml_npu_dev", True, timeout_s=35.0)
        if res.get("ok") and res.get("npu_active"):
            return _commit_winner(tf, "winml_npu_dev", res)

    elif has_legacy_vai:
        legacy_cands = ([ctx_beside] if has_beside_ctx else []) + qdq_candidates + [model_path]
        for cand in legacy_cands:
            for strat_id in ("legacy_vitisai_default", "legacy_vitisai_cfg"):
                if strat_id == "legacy_vitisai_cfg" and not config_path.exists():
                    continue
                res, tf = _probe_one(cand, strat_id, False, timeout_s=120.0)
                if res.get("ok") and res.get("npu_active"):
                    return _commit_winner(tf, strat_id, res)

    summary = probe_notes[0] if probe_notes else "no active NPU ops"
    print(f"[NPU:AMD] All NPU probes finished for {model_path.name} with 0 NPU ops ({summary}). Using fast CPU fallback.")
    try:
        meta_path.write_text(
            json.dumps(
                {
                    "sig": model_sig,
                    "vai_src": vai_src,
                    "npu_supported": False,
                    "reason": summary[:240],
                }
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return _build_fast_cpu_session(ort, model_path, reason=summary[:240]), "CPU Fallback (0 NPU ops)"


def _build_intel_npu_session(model_path: Path, cache_dir: Path):
    # Path A (Primary): Bundled Intel OpenVINO Runtime -> "NPU" device (Meteor/Lunar/Arrow/Panther Lake)
    ov_ready, ov_desc, _ = probe_openvino_npu()
    if ov_ready:
        sess = OpenVINONPUSession(model_path=model_path, cache_dir=cache_dir)
        return sess, sess.device_label

    # Path B: Windows ML 2.0 OpenVINOExecutionProvider -> device_type="NPU"
    import onnxruntime as ort

    intel_ready, intel_src = ensure_intel_npu_ready(show_ui=False)
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 2
    ov_cache = (cache_dir / "winml_openvino_npu").resolve()
    ov_cache.mkdir(parents=True, exist_ok=True)

    if "OpenVINOExecutionProvider" in ort.get_available_providers():
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["OpenVINOExecutionProvider"],
            provider_options=[{"device_type": "NPU", "cache_dir": str(ov_cache)}],
        )
        return sess, "Intel AI Boost NPU (ORT OpenVINO)"

    get_ep_devs = getattr(ort, "get_ep_devices", None)
    if intel_ready and callable(get_ep_devs):
        ov_devs = [
            d
            for d in get_ep_devs()
            if getattr(d, "ep_name", "") == "OpenVINOExecutionProvider"
        ]
        if ov_devs:
            # Prefer NPU hardware device if device metadata exposes NPU
            npu_specific = [
                d
                for d in ov_devs
                if "NPU" in str(getattr(d, "device", "")).upper()
                or "NPU" in str(d).upper()
            ]
            chosen = npu_specific[0] if npu_specific else ov_devs[0]
            sess_opts.add_provider_for_devices(
                [chosen], {"device_type": "NPU", "cache_dir": str(ov_cache)}
            )
            sess = ort.InferenceSession(str(model_path), sess_options=sess_opts)
            return sess, "Intel AI Boost NPU (WinML OpenVINO)"

    raise RuntimeError(
        f"Intel AI Boost NPU is not active ({intel_src}). "
        "Please verify Intel(R) AI Boost NPU driver is installed in Windows Device Manager."
    )


def build_npu_session(
    model_path: Path,
    backend: str,
    config_path: Path,
    cache_dir: Path,
    cache_key: str,
    enable_report: bool = False,
):
    """Build an inference session for `backend` in `{'npu', 'amd_npu', 'intel_npu', 'cpu'}`.

    When `backend == 'npu'` (Auto-Detect Pure NPU), automatically detects whether the PC has
    an AMD Ryzen AI NPU or an Intel Core Ultra AI Boost NPU and dispatches accordingly!
    """
    import onnxruntime as ort

    mode = (backend or "npu").strip().lower()

    if mode == "cpu":
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 2
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        return sess, "CPU Fallback"

    if mode == "amd_npu":
        return _build_amd_npu_session(model_path, config_path, cache_dir, cache_key, enable_report)

    if mode == "intel_npu":
        return _build_intel_npu_session(model_path, cache_dir)

    if mode == "npu":
        errors: List[str] = []
        # Fast non-blocking check: OpenVINO Intel NPU vs AMD VitisAI NPU
        ov_ok, _, _ = probe_openvino_npu()
        amd_hw, _, _ = detect_amd_npu_hardware() if not ov_ok else (False, "", "")

        if amd_hw or "VitisAIExecutionProvider" in ort.get_available_providers():
            order = ("amd", "intel")
        elif ov_ok:
            order = ("intel", "amd")
        else:
            intel_hw, _, _ = detect_intel_npu_hardware()
            order = ("intel", "amd") if intel_hw else ("amd", "intel")

        for vendor in order:
            try:
                if vendor == "amd":
                    return _build_amd_npu_session(
                        model_path, config_path, cache_dir, cache_key, enable_report
                    )
                return _build_intel_npu_session(model_path, cache_dir)
            except Exception as exc:
                errors.append(f"[{vendor.upper()}] {exc}")

        raise RuntimeError(
            "No active AMD XDNA or Intel AI Boost NPU runtime could be initialized:\n"
            + "\n".join(errors)
        )

    raise ValueError(f"Unsupported backend: {backend}")


def collect_npu_diagnostics() -> NPUDiagnostics:
    """Collect complete dual-vendor (AMD XDNA + Intel AI Boost) NPU hardware & runtime diagnostics."""
    import onnxruntime as ort
    from live3d.i18n import tr

    amd_hw, amd_name, amd_drv = detect_amd_npu_hardware()
    intel_hw, intel_name, intel_drv = detect_intel_npu_hardware()
    wasdk_ok = check_winappsdk_installed()

    vai_ok, vai_src = ensure_vitisai_provider_registered(show_ui=False) if (amd_hw or sys.platform == "win32") else (False, "N/A")
    ov_ok, ov_src, ov_ver = probe_openvino_npu()
    intel_ok, intel_src = (True, ov_src) if ov_ok else ensure_intel_npu_ready(show_ui=False)

    avail = list(ort.get_available_providers())
    if ov_ok and "OpenVINONPU (Native)" not in avail:
        avail.insert(0, "OpenVINONPU (Native)")
    get_ep_devs = getattr(ort, "get_ep_devices", None)
    if callable(get_ep_devs):
        try:
            for d in get_ep_devs():
                ep_n = getattr(d, "ep_name", "")
                if ep_n and ep_n not in avail:
                    avail.append(ep_n)
        except Exception:
            pass

    if amd_hw and intel_hw:
        vendor = "both"
        primary_name = f"{amd_name} + {intel_name}"
        primary_drv = f"AMD {amd_drv} / Intel {intel_drv}"
    elif amd_hw:
        vendor = "amd"
        primary_name = amd_name
        primary_drv = amd_drv
    elif intel_hw or ov_ok:
        vendor = "intel"
        primary_name = intel_name if intel_hw else ov_src
        primary_drv = intel_drv
    else:
        vendor = "none"
        primary_name = "None"
        primary_drv = "N/A"

    if vai_ok:
        notes = tr("diag_note_amd_ready")
    elif intel_ok:
        notes = tr("diag_note_intel_ready")
    elif amd_hw or intel_hw:
        notes = tr("diag_note_need_runtime")
    else:
        notes = tr("diag_note_no_npu")

    return NPUDiagnostics(
        npu_hardware_detected=bool(amd_hw or intel_hw or vai_ok or intel_ok),
        detected_vendor=vendor,
        npu_name=primary_name,
        npu_driver_version=primary_drv,
        ort_version=getattr(ort, "__version__", "unknown"),
        openvino_version=ov_ver,
        available_providers=avail,
        amd_hw_detected=amd_hw,
        amd_npu_name=amd_name,
        amd_driver_version=amd_drv,
        vitisai_ready=vai_ok,
        vitisai_source=vai_src,
        intel_hw_detected=bool(intel_hw or ov_ok),
        intel_npu_name=intel_name if intel_hw else (ov_src if ov_ok else "Not Detected"),
        intel_driver_version=intel_drv,
        intel_npu_ready=intel_ok,
        intel_npu_source=intel_src,
        winappsdk_installed=wasdk_ok,
        notes=notes,
    )


def benchmark_and_warmup_npu(
    depth_model: Path,
    stereo_model: Path,
    backend: str = "npu",
    warmup_iters: int = 3,
    timed_iters: int = 10,
) -> Tuple[str, float, float, float]:
    """Compile/warm NPU caches for both stages and measure real decoupled 0%-GPU throughput.

    Returns `(provider_label, avg_depth_ms, avg_stereo_ms, decoupled_video_fps)`.
    """
    from live3d.npu_pipeline import FastZeroGPUStereoSynthesizer
    from live3d.runtime_paths import get_app_data_dir, get_resource_path

    cache = get_app_data_dir() / "npu_cache"
    cfg_depth = get_resource_path("vai_ep_config.json")
    cfg_stereo = get_resource_path("vai_ep_config_cnn.json")

    d_sess, provider_lbl = build_npu_session(
        depth_model,
        backend=backend,
        config_path=cfg_depth,
        cache_dir=cache,
        cache_key=f"{depth_model.stem}_bf16",
        enable_report=True,
    )
    d_info = get_session_npu_info(d_sess)

    s_sess, _ = build_npu_session(
        stereo_model,
        backend=backend,
        config_path=cfg_stereo if cfg_stereo.exists() else cfg_depth,
        cache_dir=cache,
        cache_key=f"{stereo_model.stem}_bf16",
        enable_report=True,
    )
    s_info = get_session_npu_info(s_sess)

    d_feeds = {
        inp.name: np.random.rand(*[int(x) for x in inp.shape]).astype(np.float32)
        for inp in d_sess.get_inputs()
    }
    s_rgb_shape = [int(x) for x in s_sess.get_inputs()[0].shape]
    s_h, s_w = s_rgb_shape[2], s_rgb_shape[3]
    d_shape = [int(x) for x in d_sess.get_inputs()[0].shape]
    d_h, d_w = d_shape[2], d_shape[3]

    use_fast_stereo = not s_info.get("npu_active", False)
    if use_fast_stereo:
        # Benchmark Direct-4K 32-bit BGRA Half-SBS (3840x2160 -> 1920x2160/eye) unless fast FHD preset
        bench_h, bench_w = (1080, 960) if s_w <= 640 else (2160, 1920)
        fast_synth = FastZeroGPUStereoSynthesizer(bench_h, bench_w, channels=4)
        dummy_bgra_u8 = np.random.randint(0, 255, (bench_h, bench_w * 2, 4), dtype=np.uint8)
        dummy_disp_hw = np.full((d_h, d_w), 0.5, dtype=np.float32)
        for _ in range(max(1, warmup_iters)):
            d_sess.run(None, d_feeds)
            fast_synth.synthesize_bgr(dummy_bgra_u8, dummy_disp_hw)

        t0 = time.perf_counter()
        for _ in range(max(1, timed_iters)):
            d_sess.run(None, d_feeds)
        avg_d_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, timed_iters)

        t1 = time.perf_counter()
        for _ in range(max(1, timed_iters)):
            fast_synth.synthesize_bgr(dummy_bgra_u8, dummy_disp_hw)
        avg_s_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, timed_iters)
        s_tag = "FHD-0%GPU" if s_w <= 640 else "4K-BGRA-0%GPU"
    else:
        s_feeds = {
            inp.name: np.random.rand(*[int(x) for x in inp.shape]).astype(np.float32)
            for inp in s_sess.get_inputs()
        }
        for _ in range(max(1, warmup_iters)):
            d_sess.run(None, d_feeds)
            s_sess.run(None, s_feeds)

        t0 = time.perf_counter()
        for _ in range(max(1, timed_iters)):
            d_sess.run(None, d_feeds)
        avg_d_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, timed_iters)

        t1 = time.perf_counter()
        for _ in range(max(1, timed_iters)):
            s_sess.run(None, s_feeds)
        avg_s_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, timed_iters)
        s_tag = f"NPU:{s_info['npu_nodes']}"

    depth_hz = 1000.0 / max(1.0, avg_d_ms)
    d_tag = (
        f"NPU:{d_info['npu_nodes']}@{depth_hz:.0f}Hz"
        if d_info.get("npu_active")
        else f"CPU@{depth_hz:.0f}Hz"
    )
    detail_lbl = f"{provider_lbl} [Depth:{d_tag} | Stereo:{s_tag}]"
    if not d_info.get("npu_active") and d_info.get("reason"):
        detail_lbl += " (details: live3d.log)"

    # Decoupled dual-thread engine runs Stereo asynchronously at full video cadence (up to 60 FPS)
    est_fps = min(60.0, 1000.0 / max(1.0, avg_s_ms))
    return detail_lbl, avg_d_ms, avg_s_ms, est_fps


def install_windows_npu_runtime_interactive() -> Tuple[bool, str]:
    """One-click consumer helper to install WindowsAppRuntime & activate AMD / Intel NPU EPs."""
    if sys.platform != "win32":
        return False, "Windows 11 required."

    ov_ok, ov_src, _ = probe_openvino_npu()
    if ov_ok:
        return True, f"Intel NPU Ready via bundled {ov_src}"

    # Try immediate activation first (may already be present as Windows 11 AppX!)
    vai_ok, vai_src = ensure_vitisai_provider_registered(show_ui=False)
    if vai_ok:
        return True, f"AMD NPU Ready: {vai_src}"

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for pkg_id in ("Microsoft.WindowsAppRuntime.2.0", "Microsoft.WindowsAppRuntime.1.8"):
        try:
            proc = subprocess.run(
                [
                    "winget",
                    "install",
                    "--id",
                    pkg_id,
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                    "--silent",
                ],
                timeout=180.0,
                creationflags=creationflags,
            )
            if proc.returncode == 0:
                break
        except Exception:
            continue

    vai_ok, vai_src = ensure_vitisai_provider_registered(show_ui=True)
    if vai_ok:
        return True, f"AMD NPU Ready: {vai_src}"

    intel_ok, intel_src = ensure_intel_npu_ready(show_ui=True)
    if intel_ok:
        return True, f"Intel NPU Ready: {intel_src}"

    return (
        False,
        f"Could not activate AMD or Intel NPU runtime ({vai_src}).\n"
        "• AMD Ryzen AI PCs: ensure Windows Update / Windows App SDK 2.x or AMD Ryzen AI 1.9 is installed.\n"
        "• Intel Core Ultra PCs: ensure Intel(R) AI Boost NPU driver is enabled in Device Manager.",
    )
