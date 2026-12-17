"""Read-only MiB measurements shared by the client and standalone server."""

import os
import subprocess
from pathlib import Path


def snapshot():
    ram = total = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram, total = vm.available >> 20, vm.total >> 20
    except (ImportError, OSError, NotImplementedError):
        try:
            fields = {
                line.split(":")[0]: int(line.split()[1]) // 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
            }
            ram, total = fields["MemAvailable"], fields["MemTotal"]
        except (OSError, ValueError, KeyError, IndexError):
            pass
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
