"""Session controls, per-endpoint performance and resumable note generation."""

import csv
import hashlib
import json
import os
import shutil
import statistics
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from core.config import OUTPUT_DIR

try:
    import psutil
except ImportError:  # Existing installations can still use measured throughput.
    psutil = None

current = ContextVar("series_control", default=None)
_lock = threading.Lock()
_profiles = {}


def memory():
    if psutil:
        try:
            return psutil.virtual_memory().available // 1048576
        except (OSError, NotImplementedError):
            pass
    return None


class Control:
    def __init__(self):
        self.ready = threading.Event()
        self.ready.set()
        self.pending = None
        self.paths = []
        self.notice = None
        self.prefetch = True

    def __deepcopy__(self, memo):
        return Control()

    def pause(self):
        self.ready.clear()
        return "已要求暫停，進行中的工作完成後將等待。"

    def resume(self):
        self.ready.set()
        return "已允許繼續執行。"

    def wait(self):
        while not self.ready.wait(2):
            from core.timing import notify

            notify("批次已暫停，請按繼續")

    def drive(self, iterator):
        # Gradio may advance a generator on different worker threads.
        while True:
            token = current.set(self)
            try:
                self.wait()
                item = next(iterator, None)
            finally:
                current.reset(token)
            if item is None:
                return
            yield item


def gate():
    control = current.get()
    if control:
        control.wait()


def warn(message):
    from core.timing import _current, notify

    notify(message)
    callback = getattr(_current.get(), "warning", None)
    if callback:
        callback(message)
    control = current.get()
    if control and control.notice:
        control.notice(message)


def profile(key, speed=None, failed=False):
    with _lock:
        rates, until = _profiles.get(key, (deque(maxlen=12), 0))
        slow = False
        if speed:
            slow = len(rates) >= 3 and speed < statistics.median(rates) * 0.4
            rates.append(speed)
        if slow or failed:
            until = time.monotonic() + 300
            control = current.get()
            if control:
                control.prefetch = False
        _profiles[key] = rates, until
        return slow, until > time.monotonic()


@contextmanager
def checkpoints(kind, inputs):
    from core.timing import _current

    trace = _current.get()
    if not trace:
        yield lambda index, fn=None: fn() if fn else None
        return
    root = trace.path.parent
    if root.name.startswith("session-"):
        root = root.parent
    key = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    folder = root / ".pending" / kind / key
    folder.mkdir(parents=True, exist_ok=True)

    def get(index, generate=None):
        from core.timing import cached

        gate()
        path = folder / f"{index}.json"
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf8"))
                cached(f"續跑 {index}")
                return value
            except (ValueError, FileNotFoundError):
                pass
        if generate is None:
            return None
        result = generate()
        tmp = path.with_suffix("." + uuid4().hex)
        tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        os.replace(tmp, path)
        return result

    yield get
    # Explicit reruns after success must generate fresh notes.
    shutil.rmtree(folder, ignore_errors=True)


def export_csv(paths):
    fields = [
        "trace",
        "client",
        "cpu_count",
        "whisper",
        "whisper_location",
        "step",
        "status",
        "start",
        "end",
        "seconds",
        "model",
        "endpoint",
        "attempt",
        "http",
        "input_tokens",
        "output_tokens",
        "load_ms",
        "prompt_ms",
        "eval_ms",
        "tokens_s",
        "available_mib",
        "num_batch",
        "num_ctx",
        "slow",
    ]
    with NamedTemporaryFile(
        mode="w",
        dir=OUTPUT_DIR,
        suffix=".csv",
        encoding="utf-8-sig",
        newline="",
        delete=False,
    ) as out:
        writer = csv.DictWriter(out, fields, extrasaction="ignore")
        writer.writeheader()
        for path in list(paths):
            if not path or not Path(path).is_file():
                continue
            for line in Path(path).read_text(encoding="utf8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if "end" in row:
                    for k, v in row.items():
                        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
                            row[k] = "'" + v
                    writer.writerow(
                        dict(
                            row,
                            trace=Path(path).stem,
                        )
                    )
    return out.name
