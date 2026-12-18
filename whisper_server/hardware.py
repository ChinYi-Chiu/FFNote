"""Read-only MiB measurements shared by the client and standalone server."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path


class _MemoryStatus(ctypes.Structure):
    # Windows MEMORYSTATUSEX uses two DWORDs followed by seven DWORDLONGs.
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total_phys", ctypes.c_uint64),
        ("avail_phys", ctypes.c_uint64),
        ("remaining", ctypes.c_uint64 * 5),
    ]


def _windows_memory():
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    if not status.total_phys or status.avail_phys > status.total_phys:
        raise ValueError("Invalid physical memory counters")
    return status.avail_phys >> 20, status.total_phys >> 20


def physical_memory():
    """Available and total physical RAM in MiB. Never count swap or GPU memory."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.available >> 20, vm.total >> 20
    except (ImportError, OSError, NotImplementedError, AttributeError):
        pass
    try:
        if sys.platform == "win32":
            return _windows_memory()
        fields = {
            line.split(":")[0]: int(line.split()[1]) // 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
        }
        return fields["MemAvailable"], fields["MemTotal"]
    except (OSError, ValueError, KeyError, IndexError, AttributeError):
        return None, None


def snapshot():
    ram, total = physical_memory()
    gpus = []
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for line in output.splitlines():
            index, free, size = map(int, line.split(","))
            if 0 <= free <= size:
                gpus.append({"index": index, "free": free, "total": size})
    except (OSError, subprocess.SubprocessError, ValueError):
        gpus = []
    return {"ram": ram, "total": total, "gpus": gpus}


def whisper_need(name):
    return {
        "tiny": 768,
        "base": 1024,
        "small": 1536,
        "medium": 3072,
        "large-v3-turbo": 3072,
        "turbo": 3072,
    }.get(name, 5120)


def server_guard(name, resident, reserve_ram=0, reserve_vram=0, cap=0):
    info = snapshot()
    ram = info["ram"]
    if cap > 0 and (not info["gpus"] or whisper_need(name) > cap):
        raise MemoryError("伺服器 Whisper 模型預估超出顯存預算或無法讀取顯存。")
    if ram is None or ram < max(reserve_ram, int(os.getenv("WHISPER_RESERVE_RAM_MIB", "1024"))):
        raise MemoryError("伺服器可用 RAM 低於保留值，已停止轉錄。")
    need = 512 if resident else whisper_need(name)
    if any(
        g["free"] < need + max(reserve_vram, int(os.getenv("WHISPER_RESERVE_VRAM_MIB", "1024")))
        for g in info["gpus"]
    ):
        raise MemoryError("伺服器 GPU 可用顯存不足，請釋放顯存或選較小的 Whisper 模型。")
    return info


def release(model):
    unload = getattr(getattr(model, "model", None), "unload_model", None)
    if callable(unload):
        unload()
