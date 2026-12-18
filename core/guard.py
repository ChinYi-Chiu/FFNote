"""Job-scoped admission checks. Budgets are MiB estimates, not driver quotas."""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

from core.resources import cpu_only
from core.timing import notify
from whisper_server.hardware import snapshot, whisper_need

active = ContextVar("resource_guard", default=None)
MODES = ["自動平衡", "背景模式", "沿用舊版"]


@dataclass(frozen=True)
class Budget:
    mode: str = MODES[0]
    cap: int = 0
    reserve: int = 1536
    ram: int = 1536
    shared: bool = False

    @property
    def background(self):
        return self.mode == MODES[1]

    def thread_count(self, count):
        import os

        return count or (max(1, min(4, (os.cpu_count() or 2) // 2)) if self.background else 0)

    def gpu_room(self, info):
        return (
            min([self.cap or 2**30] + [g["free"] - self.reserve - 512 for g in info["gpus"]])
            if info["gpus"]
            else 0
        )


def describe(info):
    ram = info.get("ram")
    devices = "、".join(
        f"GPU {g['index']} 可用 {g['free']} / {g['total']} MiB" for g in info["gpus"]
    )
    total = info.get("total")
    label = "無法讀取系統 RAM" if ram is None else f"可用 RAM {ram} MiB"
    if total is not None:
        label += f"（總計 {total} MiB）"
    return label + " · " + (devices or "未取得獨立顯存資訊")


class MemoryLimit(ValueError):
    """Local Whisper cannot start safely with this reservation."""


def require_ram(available, reserve, extra=512):
    if available is None:
        raise MemoryLimit(
            "無法讀取系統 RAM，請確認 FFNote 虛擬環境已安裝 psutil，重啟後再檢查資源。"
        )
    required = reserve + extra
    if available < required:
        raise MemoryLimit(
            f"可用 RAM {available} MiB，保留 {reserve} MiB 加上預估需求 {extra} MiB，"
            f"至少需要 {required} MiB，尚差 {required - available} MiB。請關閉其他程式或調整保留值。"
        )


def inspect(whisper, token, ram_floor=1536, mode=MODES[0]):
    info = snapshot()
    result = "本機 · " + describe(info)
    if whisper.strip():
        from core.remote_whisper import request

        try:
            result += "\nWhisper · " + describe(request(whisper, token, "/resources"))
        except (ValueError, KeyError, TypeError):
            result += "\n無法讀取遠端資源，請確認權限及 Whisper 服務版本。"
    elif mode != MODES[2]:
        try:
            require_ram(info["ram"], int(ram_floor))
        except MemoryLimit as exc:
            result += "\n本機 Whisper · " + str(exc)
    return result


class Guard:
    def __init__(self, budget, whisper, token):
        self.budget = budget
        self.whisper = whisper
        self.token = token
        self.ctx = None
        self.checked = 0
        self.weight = 0
        self.profile = {}
        self.owned = False
        self.sampled = False
        self.blocked = None
        self.group_notes = False
        self.group_failed = False

    def read(self, endpoint):
        host = urlsplit(endpoint).hostname
        if host in ("localhost", "127.0.0.1", "::1"):
            return snapshot(), True
        if not self.budget.shared:
            return None, False
        from core.remote_whisper import endpoint as normalize
        from core.remote_whisper import request

        if not self.whisper or urlsplit(normalize(self.whisper)).hostname != host:
            raise ValueError("共用主機模式需要相同的 Whisper 和 Ollama 主機名稱。")
        try:
            info = request(self.whisper, self.token, "/resources", timeout=(2, 3))
            describe(info)
            return info, False
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(
                "無法確認共用主機資源，請更新 Whisper 服務或取消共用主機模式。"
            ) from exc

    def whisper_device(self, name, cuda):
        b = self.budget
        info = snapshot()
        need = whisper_need(name)
        ram = info["ram"]
        if cuda and info["gpus"] and b.gpu_room(info) < need and (not b.cap or b.cap >= need):
            notify("等待顯存釋放，將再次檢查可用資源")
            time.sleep(5)
            info = snapshot()
            ram = info["ram"]
        require_ram(ram, b.ram)
        self.before = info["gpus"]
        if cuda and b.gpu_room(info) >= need:
            return "cuda"
        require_ram(ram, b.ram, need)
        if cuda:
            notify("可用顯存不足或無法確認，改用 CPU INT8")
        return "cpu"

    def check_whisper(self, device):
        info = snapshot()
        b = self.budget
        require_ram(info["ram"], b.ram, 0)
        if device == "cuda":
            delta = sum(
                max(0, g["free"] - h["free"])
                for g, h in zip(self.before, info["gpus"], strict=False)
            )
            if b.gpu_room(info) <= 0 or (b.cap and delta > b.cap):
                raise ValueError("載入 Whisper 後顯存超出預算，已停止並釋放模型。")

    def plan(self, endpoint, model):
        if self.blocked:
            raise ValueError(self.blocked)
        if self.ctx and time.monotonic() - self.checked < 3:
            return self.profile
        try:
            self._plan(endpoint, model)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.blocked = f"資源保護 · {exc}"
            raise ValueError(self.blocked) from exc
        self.checked = time.monotonic()
        return self.profile

    def _plan(self, endpoint, model):
        b = self.budget
        info, local = self.read(endpoint)
        if info is None:
            self.ctx = 4096 if b.background else 8192
            self.profile = {"num_batch": 128, "num_ctx": 4096} if b.background else {}
            return
        ram = info["ram"]
        if ram is None or ram < b.ram:
            raise ValueError("可用 RAM 未達保留值或無法讀取，停止新請求。")

        def lookup(path):
            for delay in (0, 3, 8, 20):
                if delay:
                    notify(f"等待 Ollama 恢復，{delay} 秒後重新檢查資源")
                    time.sleep(delay)
                try:
                    res = requests.get(endpoint + path, timeout=(2, 3), allow_redirects=False)
                    res.raise_for_status()
                    break
                except requests.exceptions.SSLError:
                    raise
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                    if delay == 20 or (
                        exc.response is not None
                        and exc.response.status_code not in (408, 429, 500, 502, 503, 504)
                    ):
                        raise
            rows = res.json()["models"]
            return next((r for r in rows if r.get("name") == model), {})

        try:
            loaded = lookup("/api/ps")
            if self.ctx is None:
                self.owned = not loaded
                self.weight = int(lookup("/api/tags").get("size", 0)) >> 20
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            raise ValueError("無法確認模型用量，已停止載入。") from None
        if not loaded and not self.weight:
            raise ValueError("無法取得模型大小。")
        used = int(loaded.get("size_vram", 0)) >> 20
        # Do not count the resident model twice. The free-memory floor still applies.
        room = min(
            b.cap or 2**30,
            min((g["free"] + used - b.reserve - 512 for g in info["gpus"]), default=0),
        )
        cpu = (local and cpu_only.get()) or not info["gpus"] or self.profile.get("num_gpu") == 0
        if not loaded and ram < b.ram + max(512, min(4096, self.weight // 2)):
            raise ValueError("載入模型的 RAM 餘裕不足。")
        if loaded and b.cap and ("size_vram" not in loaded or used > b.cap):
            raise ValueError("模型顯存用量未知或超出預算。")
        if used and info["gpus"] and used > room:
            raise ValueError("已載入模型超出顯存預算或剩餘顯存不足。")
        if not cpu and (not loaded or not used) and self.weight + 1024 > room:
            if not local:
                raise ValueError("遠端模型預估超出顯存預算。")
            cpu = True
        if cpu:
            if (not loaded or used) and (not self.weight or ram < b.ram + self.weight + 1024):
                raise ValueError("CPU 載入模型的 RAM 不足或無法估算，請選較小模型。")
            if local:
                self.profile["num_gpu"] = 0
            elif b.cap:
                raise ValueError("無法確認遠端顯存，請檢查 GPU。")
        if self.ctx is None:
            small = b.background or cpu or room < self.weight + 3072 or ram < b.ram + 2048
            self.ctx = 4096 if small else 8192
            self.profile["num_ctx"] = self.ctx
            self.profile["num_batch"] = 64 if b.background else 128 if small else 256
            notify(f"資源評估 · {describe(info)} · Context {self.ctx}")

        # Only combine notes within a context already allocated on the GPU.
        self.group_notes = (
            not cpu
            and not b.background
            and self.ctx == 8192
            and used > 0
            and loaded.get("size_vram") == loaded.get("size")
            and room - used >= 1024
            and ram >= b.ram + 512
            and loaded.get("context_length", 0) == 8192
        )


@contextmanager
def manage(budget, whisper="", token=""):
    guard = Guard(budget, whisper, token) if budget and budget.mode != MODES[2] else None
    marker = active.set(guard)
    try:
        yield
    finally:
        active.reset(marker)


def context_size(address, model):
    guard = active.get()
    if guard:
        from core.ollama import normalize_endpoint

        guard.plan(normalize_endpoint(address), model)
        return guard.ctx
    return 8192
