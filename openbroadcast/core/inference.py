"""ONNX Runtime session factory with AMD-first execution provider selection.

Windows  : DirectML (any DX12 GPU - Radeon RX 5000/6000/7000/9000, Radeon iGPUs)
Linux    : MIGraphX / ROCm (Radeon / Instinct with ROCm installed)
Anywhere : CPU fallback (always works)

The provider can be forced with ``OPENBROADCAST_EP`` (``dml``, ``migraphx``,
``rocm``, ``cuda``, ``openvino``, ``cpu``) and the DirectML adapter with
``OPENBROADCAST_GPU`` (adapter index), or from Settings.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

from .log import get_logger

log = get_logger("inference")

try:  # pragma: no cover - import guard
    import onnxruntime as ort
except Exception:  # noqa: BLE001
    ort = None

_ALIASES = {
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "vitisai": "VitisAIExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
_GPU_ORDER = ["DmlExecutionProvider", "MIGraphXExecutionProvider", "ROCMExecutionProvider",
              "WebGpuExecutionProvider", "CUDAExecutionProvider", "OpenVINOExecutionProvider"]


@dataclass
class EngineConfig:
    preferred: Optional[str] = None  # alias or full provider name; None = auto
    device_id: int = 0
    cpu_threads: int = 0  # 0 = ORT default


_config = EngineConfig(preferred=os.environ.get("OPENBROADCAST_EP"),
                       device_id=int(os.environ.get("OPENBROADCAST_GPU", "0") or 0))
_lock = threading.Lock()


def configure(preferred: Optional[str] = None, device_id: Optional[int] = None) -> None:
    with _lock:
        if preferred is not None:
            _config.preferred = preferred or None
        if device_id is not None:
            _config.device_id = int(device_id)


def available_providers() -> list[str]:
    if ort is None:
        return []
    try:
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return ["CPUExecutionProvider"]


def gpu_provider() -> Optional[str]:
    avail = available_providers()
    pref = _config.preferred
    if pref:
        name = _ALIASES.get(pref.lower(), pref)
        if name == "CPUExecutionProvider":
            return None
        if name in avail:
            return name
        log.warning("Requested execution provider %s not available (have %s)", name, avail)
    for p in _GPU_ORDER:
        if p in avail:
            return p
    return None


def describe_backend() -> str:
    p = gpu_provider()
    if p is None:
        return "CPU"
    return {"DmlExecutionProvider": f"DirectML (GPU {_config.device_id})",
            "MIGraphXExecutionProvider": "AMD MIGraphX",
            "ROCMExecutionProvider": "AMD ROCm",
            "WebGpuExecutionProvider": "WebGPU",
            "CUDAExecutionProvider": "CUDA",
            "OpenVINOExecutionProvider": "OpenVINO"}.get(p, p)


def _provider_list(use_gpu: bool) -> list:
    providers: list = []
    gp = gpu_provider() if use_gpu else None
    if gp == "DmlExecutionProvider":
        providers.append(("DmlExecutionProvider", {"device_id": _config.device_id}))
    elif gp in ("ROCMExecutionProvider", "CUDAExecutionProvider", "MIGraphXExecutionProvider"):
        providers.append((gp, {"device_id": _config.device_id}))
    elif gp:
        providers.append(gp)
    providers.append("CPUExecutionProvider")
    return providers


def create_session(path: str, use_gpu: bool = True, threads: Optional[int] = None):
    """Create an inference session, falling back to CPU if the GPU EP fails."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    n = threads if threads is not None else _config.cpu_threads
    if n:
        so.intra_op_num_threads = n
        so.inter_op_num_threads = 1
    providers = _provider_list(use_gpu)
    if providers and isinstance(providers[0], tuple) and providers[0][0] == "DmlExecutionProvider":
        # DirectML requires these settings
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
    except Exception as e:  # noqa: BLE001
        if len(providers) > 1:
            log.warning("GPU session for %s failed (%s); falling back to CPU", path, e)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            if n:
                so.intra_op_num_threads = n
            sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        else:
            raise
    log.debug("Loaded %s on %s", path, sess.get_providers())
    return sess


def audio_session_factory(path: str):
    """Audio models run per 10 ms hop: CPU is lower latency than a GPU round-trip."""
    use_gpu = os.environ.get("OPENBROADCAST_AUDIO_GPU", "0") == "1"
    return create_session(path, use_gpu=use_gpu, threads=1)


def list_dml_adapters() -> list[str]:
    """Best-effort list of DXGI adapters (Windows only) for the GPU picker."""
    import sys
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT),
                        ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", ctypes.c_longlong),
                        ("Flags", wintypes.UINT)]

        dxgi = ctypes.windll.dxgi
        # IID_IDXGIFactory1 = 770aae78-f26f-4dba-a829-253c83d1b387
        iid = (ctypes.c_byte * 16).from_buffer_copy(
            b"\x78\xae\x0a\x77\x6f\xf2\xba\x4d\xa8\x29\x25\x3c\x83\xd1\xb3\x87")
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []
        vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        EnumAdapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT,
                                           ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        names = []
        i = 0
        while True:
            adapter = ctypes.c_void_p()
            if EnumAdapters1(factory, i, ctypes.byref(adapter)) != 0:
                break
            avt = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            GetDesc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p,
                                          ctypes.POINTER(DXGI_ADAPTER_DESC1))(avt[10])
            desc = DXGI_ADAPTER_DESC1()
            GetDesc1(adapter, ctypes.byref(desc))
            if not desc.Flags & 2:  # skip software adapter
                names.append(desc.Description)
            Release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avt[2])
            Release(adapter)
            i += 1
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])(factory)
        return names
    except Exception as e:  # noqa: BLE001
        log.debug("DXGI enumeration failed: %s", e)
        return []
