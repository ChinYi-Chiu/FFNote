"""Per-execution pipeline telemetry. No media paths, prompts or credentials."""

import json
import os
import platform
import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from datetime import datetime
from threading import Event, Thread
from uuid import uuid4

_current = ContextVar("ffnote_trace", default=None)


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class Trace:
    def __init__(self, root, callback):
        self.path = root / f"timing-{uuid4().hex}.jsonl"
        self.callback = callback
        self.hardware = {
            "client": platform.system() + " " + platform.machine(),
            "cpu_count": os.cpu_count(),
        }
        self.current = (0, "準備中", time.monotonic())
        self.failed = False

    def write(self, **row):
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps({**self.hardware, **row}, ensure_ascii=False) + "\n")

    def show(self):
        fraction, desc, started = self.current
        self.callback(fraction, desc=f"{desc} · 已用 {int(time.monotonic() - started)} 秒")

    def progress(self, fraction, desc):
        self.current = (fraction, desc, self.current[2])
        self.show()

    def heartbeat(self, stop):
        while not stop.wait(3):
            self.show()


@contextmanager
def execution(pipeline, callback):
    trace = Trace(pipeline.root, callback)
    pipeline.timing = trace.path
    from core.resilience import current

    if current.get():
        current.get().paths.append(trace.path)
    token = _current.set(trace)
    stop = Event()
    thread = Thread(target=copy_context().run, args=(trace.heartbeat, stop), daemon=True)
    thread.start()
    try:
        with step("總計"):
            yield trace.progress
    finally:
        stop.set()
        thread.join()
        _current.reset(token)


@contextmanager
def step(name, status="完成"):
    from core.resilience import gate

    gate()
    trace = _current.get()
    if trace is None:
        yield
        return
    start = now()
    begin = time.monotonic()
    parent = trace.current
    trace.current = (parent[0], name, begin)
    trace.write(step=name, status="開始", start=start)
    trace.show()
    try:
        yield
        if name == "總計" and trace.failed:
            status = "部分失敗"
    except Exception:
        trace.failed = True
        status = "失敗"
        raise
    finally:
        trace.write(
            step=name,
            status=status,
            start=start,
            end=now(),
            seconds=round(time.monotonic() - begin, 4),
        )
        trace.current = (trace.current[0], parent[1], parent[2])


def report(fraction, desc):
    trace = _current.get()
    if trace:
        trace.progress(fraction, desc)


def download_reporter(fraction):
    # Hugging Face may call tqdm from its own worker threads.
    context = copy_context()
    return lambda desc: context.copy().run(report, fraction, desc)


def cached(name):
    with step(name, "快取"):
        pass


def display(path):
    if not path or not path.is_file():
        return "此紀錄沒有計時資料。"
    lines = []
    for line in path.read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        if "end" in item:
            lines.append(
                f"{item['step']} · {item['status']} · {item['seconds']:.3f} 秒\n{item['start']} → {item['end']}"
            )
    return "\n".join(lines)


def remote_timings(rows):
    trace = _current.get()
    if trace is None or not isinstance(rows, list):
        return
    for row in rows[:3]:
        if not isinstance(row, dict) or row.get("step") not in (
            "檢查或下載模型",
            "載入模型至 GPU",
            "語音偵測與轉錄",
        ):
            continue
        try:
            start, end = (datetime.fromisoformat(row[k]).isoformat() for k in ("start", "end"))
            seconds = float(row["seconds"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if 0 <= seconds <= 86400 and row.get("status") in ("完成", "失敗"):
            trace.write(
                step="伺服器 · " + row["step"],
                start=start,
                end=end,
                seconds=seconds,
                status=row["status"],
            )


def set_warning(callback, whisper, remote):
    trace = _current.get()
    trace.warning = callback
    trace.hardware.update(whisper=whisper, whisper_location="remote" if remote else "local")


def notify(message):
    trace = _current.get()
    if trace:
        trace.progress(trace.current[0], message)


def metric(**row):
    trace = _current.get()
    if trace:
        trace.write(step="Ollama · " + trace.current[1], **row)
