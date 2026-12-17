"""Per-job limits. Never alter system-wide scheduling or remote hosts."""

from contextlib import contextmanager
from contextvars import ContextVar

threads = ContextVar("ffnote_threads", default=0)
cpu_only = ContextVar("ffnote_cpu_only", default=False)


@contextmanager
def limits(count=0, cpu=False, budget=None):
    if budget:
        count = budget.thread_count(count)
    n = threads.set(max(0, min(32, int(count))))
    flag = cpu_only.set(cpu)
    try:
        yield
    finally:
        threads.reset(n)
        cpu_only.reset(flag)


def ffmpeg_options():
    return (
        ["-threads", str(threads.get()), "-filter_threads", str(threads.get())]
        if threads.get()
        else []
    )
