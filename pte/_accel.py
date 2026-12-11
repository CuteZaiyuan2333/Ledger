"""加速器抽象:CUDA 与 Intel XPU 用同一套代码。

本项目原先针对 A100(CUDA)编写;XPU 移植把这些散落的 torch.cuda 用法收进本模块:

    backend()           "cuda" | "xpu" | "cpu"
    DEV                 默认设备字符串(PTE_DEVICE 可覆盖)
    device(i)           "cuda:i" / "xpu:i"
    synchronize/empty_cache/mem_get_info/memory_allocated/...
    Event/Stream/current_stream
    graph_available()   能否捕获设备图(torch 2.9 的 XPU 尚无 XPUGraph,返回 False)
    sms(dev)            计算单元数(CUDA: SM;XPU: Xe-core/EU)
    oom_errors()        设备 OOM 异常类型(torch.xpu 没有独立类型)
    autocast()          torch.amp.autocast(backend, ...)
    pin_memory(dev)     该设备是否支持锁页主机内存

注意:环境变量必须在首次分配之前生效,所以 pte/__init__.py 只在这里做 setdefault。
"""
from __future__ import annotations

import os
import sys
import warnings

import torch

__all__ = ["backend", "is_xpu", "is_cuda", "DEV", "device", "device_of", "synchronize", "empty_cache",
           "mem_get_info", "memory_allocated", "max_memory_allocated", "reset_peak_memory_stats",
           "Event", "Stream", "current_stream", "graph_available", "graph_cls", "graph_context",
           "sms", "oom_errors", "is_oom", "autocast", "pin_memory", "set_device", "current_device",
           "rng_state", "set_rng_state", "device_count", "profile_activities", "event_time_total",
           "compile_available"]


# ------------------------------------------------------------------------------------- 探测
def is_cuda() -> bool:
    return torch.cuda.is_available()


def is_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def backend() -> str:
    if is_cuda():
        return "cuda"
    if is_xpu():
        return "xpu"
    return "cpu"


def _pick_device() -> str:
    """PTE_DEVICE 优先(如 "xpu:0" / "cuda:1" / "cpu");否则第一个可用加速器。"""
    env = os.environ.get("PTE_DEVICE")
    if env:
        return env
    b = backend()
    return b if b != "cpu" else "cpu"


DEV = _pick_device()

# 首次设备分配之前设置;CUDA 分配器读这两个名字(PYTORCH_ALLOC_CONF 是新名,旧名为兼容保留)。
if backend() == "cuda":
    _alloc = (os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
              or "expandable_segments:True")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", _alloc)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", _alloc)


def device(i: int | str | None = None) -> str:
    """设备字符串:i 为 None 时返回默认设备;整数时搭在当前后端上。"""
    if i is None:
        return DEV
    if isinstance(i, str):
        return i
    return "%s:%d" % (backend(), i)


def device_of(x: torch.Tensor) -> torch.device:
    return x.device


def device_count() -> int:
    b = backend()
    if b == "cuda":
        return torch.cuda.device_count()
    if b == "xpu":
        return torch.xpu.device_count()
    return 0


# ------------------------------------------------------------------------------------- 运行时
def synchronize(dev=None) -> None:
    b = torch.device(dev or DEV).type
    if b == "cuda":
        torch.cuda.synchronize(dev)
    elif b == "xpu":
        torch.xpu.synchronize()


def empty_cache(dev=None) -> None:
    b = torch.device(dev or DEV).type
    if b == "cuda":
        torch.cuda.empty_cache()
    elif b == "xpu":
        torch.xpu.empty_cache()


def mem_get_info(dev=None) -> tuple[int, int]:
    b = torch.device(dev or DEV).type
    if b == "cuda":
        return torch.cuda.mem_get_info(dev)
    if b == "xpu":
        return torch.xpu.mem_get_info()
    raise RuntimeError("CPU 没有显存信息")


def memory_allocated(dev=None) -> int:
    b = torch.device(dev or DEV).type
    return torch.cuda.memory_allocated(dev) if b == "cuda" else torch.xpu.memory_allocated()


def max_memory_allocated(dev=None) -> int:
    b = torch.device(dev or DEV).type
    return torch.cuda.max_memory_allocated(dev) if b == "cuda" else torch.xpu.max_memory_allocated()


def reset_peak_memory_stats(dev=None) -> None:
    b = torch.device(dev or DEV).type
    if b == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    elif b == "xpu":
        torch.xpu.reset_peak_memory_stats()


def set_device(i: int) -> None:
    if backend() == "cuda":
        torch.cuda.set_device(i)
    elif backend() == "xpu":
        torch.xpu.set_device(i)


def current_device() -> int:
    if backend() == "cuda":
        return torch.cuda.current_device()
    if backend() == "xpu":
        return torch.xpu.current_device()
    return 0


class _EventFactory:
    """torch.cuda.Event / torch.xpu.Event 的统一构造(按当前后端的默认设备)。"""

    def __call__(self, enable_timing: bool = False):
        if backend() == "cuda":
            return torch.cuda.Event(enable_timing=enable_timing)
        if backend() == "xpu":
            return torch.xpu.Event(enable_timing=enable_timing)
        raise RuntimeError("没有可用的加速器事件")


Event = _EventFactory()


class _StreamFactory:
    def __call__(self, dev=None):
        b = torch.device(dev or DEV).type
        if b == "cuda":
            return torch.cuda.Stream(dev)
        if b == "xpu":
            return torch.xpu.Stream()
        raise RuntimeError("没有可用的加速器流")


Stream = _StreamFactory()


def current_stream(dev=None):
    b = torch.device(dev or DEV).type
    if b == "cuda":
        return torch.cuda.current_stream(dev)
    if b == "xpu":
        return torch.xpu.current_stream()
    raise RuntimeError("没有可用的加速器流")


def stream_context(s) :
    """with accel.stream_context(s): ..."""
    if backend() == "cuda":
        return torch.cuda.stream(s)
    return torch.xpu.stream(s)


# ------------------------------------------------------------------------------------- 设备图
def graph_available() -> bool:
    """torch 2.9 的 XPU 后端尚未提供 XPUGraph/CUDAGraph 等价物,解码器退回逐算子路径。"""
    return backend() == "cuda"


def graph_cls():
    if backend() == "cuda":
        return torch.cuda.CUDAGraph
    raise RuntimeError("当前后端不支持设备图捕获")


def graph_context(g):
    if backend() == "cuda":
        return torch.cuda.graph(g)
    raise RuntimeError("当前后端不支持设备图捕获")


# ------------------------------------------------------------------------------------- 设备属性
def sms(dev=None) -> int:
    """计算单元数:CUDA 为 SM 数,XPU 为 Xe-core(EU)数;CPU 返回 0。"""
    b = torch.device(dev or DEV).type
    if b == "cuda":
        return torch.cuda.get_device_properties(dev).multi_processor_count
    if b == "xpu":
        p = torch.xpu.get_device_properties(torch.device(dev or DEV).index or 0)
        return int(getattr(p, "max_compute_units", 0) or getattr(p, "gpu_eu_count", 0))
    return 0


def oom_errors() -> tuple[type[BaseException], ...]:
    """捕获设备 OOM 用。torch.xpu 没有专用异常类型,退回 RuntimeError(仅用于 except 分支)。"""
    errs: list[type[BaseException]] = [RuntimeError]
    if hasattr(torch.cuda, "OutOfMemoryError"):
        errs.insert(0, torch.cuda.OutOfMemoryError)
    return tuple(errs)


def is_oom(ex: BaseException) -> bool:
    """判断异常是否为设备 OOM;XPU 只有 RuntimeError + 文本,避免把普通错误当 OOM 吞掉。"""
    t = getattr(torch.cuda, "OutOfMemoryError", None)
    if t is not None and isinstance(ex, t):
        return True
    msg = str(ex).lower()
    return "out of memory" in msg or "out_of_device_memory" in msg


def autocast(dtype=torch.bfloat16, enabled: bool = True):
    """torch.amp.autocast("cuda"/"xpu") 的包装;CPU 上等价于不开。"""
    b = backend()
    if b == "cpu":
        return torch.autocast("cpu", dtype=torch.bfloat16, enabled=False)
    return torch.amp.autocast(b, dtype=dtype, enabled=enabled)


def pin_memory(dev=None) -> bool:
    """CUDA 与 XPU 都支持锁页主机内存(torch 2.9 实测 XPU 可用)。"""
    return torch.device(dev or DEV).type in ("cuda", "xpu")


# ------------------------------------------------------------------------------------- RNG
def rng_state(dev=None):
    if backend() == "cuda":
        return torch.cuda.get_rng_state(dev)
    if backend() == "xpu":
        return torch.xpu.get_rng_state()
    return torch.get_rng_state()


def set_rng_state(state, dev=None) -> None:
    if backend() == "cuda":
        torch.cuda.set_rng_state(state, dev)
    elif backend() == "xpu":
        torch.xpu.set_rng_state(state)
    else:
        torch.set_rng_state(state)


# ------------------------------------------------------------------------------------- torch.compile
def compile_available() -> bool:
    """torch.compile 在 Python 3.14 上尚未支持(torch 2.9 直接抛 RuntimeError),返回 False 时走 eager。"""
    return sys.version_info < (3, 14) and hasattr(torch, "compile")


# ------------------------------------------------------------------------------------- 性能剖析
def profile_activities():
    """torch.profiler 的设备侧 activity 列表。"""
    acts = [torch.profiler.ProfilerActivity.CPU]
    b = backend()
    if b == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    elif b == "xpu" and hasattr(torch.profiler.ProfilerActivity, "XPU"):
        acts.append(torch.profiler.ProfilerActivity.XPU)
    return acts


def event_time_total(ev) -> float:
    """profiler 事件里设备侧耗时字段:CUDA 叫 cuda_time_total,XPU 叫 device_time_total。"""
    t = getattr(ev, "device_time_total", None)
    if t is None:
        t = getattr(ev, "cuda_time_total", 0.0)
    return float(t or 0.0)


# ------------------------------------------------------------------------------------- 启动提示
def describe() -> str:
    b = backend()
    if b == "cpu":
        return "cpu(无加速器)"
    p = torch.cuda.get_device_properties(current_device()) if b == "cuda" else torch.xpu.get_device_properties(current_device())
    name = getattr(p, "name", "?")
    mem = getattr(p, "total_memory", 0) / 2**30
    return "%s %s %.1f GiB, %d 计算单元" % (b, name, mem, sms())


def warn_unsupported(feature: str, hint: str = "") -> None:
    warnings.warn("%s 在当前后端(%s)不可用%s" % (feature, backend(), (":" + hint) if hint else ""), stacklevel=2)
