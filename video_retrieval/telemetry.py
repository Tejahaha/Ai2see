import ctypes
import os
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

import torch


if os.name == "nt":
    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_ulong), ("page_fault_count", ctypes.c_ulong),
            *((name, ctypes.c_size_t) for name in (
                "peak_rss", "rss", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    kernel.K32GetProcessMemoryInfo.restype = ctypes.c_int


def peak_rss_bytes() -> int | None:
    if os.name == "nt":
        memory = ProcessMemory()
        memory.size = ctypes.sizeof(memory)
        if kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.size):
            return int(memory.peak_rss)
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if os.sys.platform == "darwin" else 1024)


def is_cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        detail in message for detail in (
            "cuda out of memory", "cuda error: out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
        )
    )


class Telemetry:
    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.milliseconds: dict[str, float] = defaultdict(float)
        self.memory: dict[str, dict] = {}
        self.images = self.image_tokens = self.reused_images = 0

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        self.sync()
        started = perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.milliseconds[name] += (perf_counter() - started) * 1000
            previous = self.memory.get(name, {})
            self.memory[name] = {
                "process_peak_rss_bytes": peak_rss_bytes(),
                "cuda_allocated_bytes": torch.cuda.memory_allocated() if self.cuda else None,
                "cuda_reserved_bytes": torch.cuda.memory_reserved() if self.cuda else None,
                "cuda_high_water_bytes": torch.cuda.max_memory_reserved() if self.cuda else None,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if self.cuda else None,
            }
            for key in ("cuda_reserved_bytes", "cuda_allocated_bytes"):
                if previous.get(key) is not None:
                    self.memory[name][key] = max(previous[key], self.memory[name][key])

    def report(self) -> dict:
        return {
            "step_ms": dict(self.milliseconds), "step_memory": self.memory,
            "images": self.images, "image_tokens": self.image_tokens,
            "reused_images": self.reused_images,
        }
