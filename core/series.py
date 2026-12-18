"""Run each input independently, retaining all completed Runs on disk."""

import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp

from core.config import AUDIO_DIR
from core.guard import MODES, MemoryLimit, require_ram
from core.library import synthesize
from core.pipeline import Pipeline
from core.resilience import current, gate, memory
from core.timing import Trace, now
from core.transcriber import download_youtube_audio


def playlist(url):
    parsed = urlparse(url.strip())
    key = parse_qs(parsed.query).get("list", [""])[0]
    if parsed.hostname not in (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
    ) or not re.fullmatch(r"[\w-]+", key):
        raise ValueError("請貼上含有 list= 的 YouTube 播放清單網址。")
    with yt_dlp.YoutubeDL(
        {"extract_flat": "in_playlist", "quiet": True, "skip_download": True}
    ) as ydl:
        result = ydl.extract_info("https://www.youtube.com/playlist?list=" + key, download=False)
    urls = [
        "https://www.youtube.com/watch?v=" + entry["id"]
        for entry in result["entries"]
        if entry and re.fullmatch(r"[\w-]{11}", entry.get("id") or "")
    ]
    if not urls:
        raise ValueError("找不到可讀取的影片。請確認播放清單可公開存取。")
    return "\n".join(urls)


def run_series(lines, whisper, token, settings, folder, combine, title, library, progress):
    sources = list(dict.fromkeys(s.strip().strip('"') for s in lines.splitlines() if s.strip()))
    if not sources:
        raise ValueError("請填入至少一部影片。")
    if (folder or combine) and not settings.summarize:
        raise ValueError("自動收藏和總筆記需要勾選總結。")
    if folder == "全部資料夾":
        raise ValueError("請另外指定資料夾名稱。")
    if combine and not title.strip():
        raise ValueError("請填寫總筆記標題。")
    if settings.budget and settings.budget.mode != MODES[2] and not settings.whisper_address:
        try:
            require_ram(memory(), settings.budget.ram)
        except MemoryLimit as exc:
            yield f"批次尚未開始，共 {len(sources)} 部尚未下載或轉錄。{exc}", ""
            return
    log = []
    items = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        yield from _process(
            sources,
            whisper,
            token,
            settings,
            folder,
            combine,
            title,
            library,
            progress,
            pool,
            log,
            items,
        )


def _preload(url, trace, index):
    start, begin = now(), time.monotonic()
    status = "失敗"
    try:
        result = download_youtube_audio(url)
        status = "完成"
        return result
    finally:
        trace.write(
            step=f"預下載第 {index} 部",
            start=start,
            end=now(),
            status=status,
            seconds=round(time.monotonic() - begin, 4),
        )


def _process(
    sources,
    whisper,
    token,
    settings,
    folder,
    combine,
    title,
    library,
    progress,
    pool,
    log,
    items,
):
    future = None
    for i, source in enumerate(sources, 1):
        gate()
        prefix = f"{i}/{len(sources)}"

        def report(value, desc, prefix=prefix, index=i):
            progress(
                (index - 1 + value) / len(sources) * 0.94,
                desc=f"第 {prefix} 部 · {desc}",
            )

        warnings = []
        try:
            pipeline = Pipeline()
            if future:
                report(0, "等待預下載")
                try:
                    pipeline.prefetched = future.result()
                except Exception:  # noqa: BLE001 - speculative download can fall back
                    warnings.append("預下載失敗，改為正常下載")
                future = None

            def start_next(index=i, pipeline=pipeline):
                nonlocal future
                control = current.get()
                if (
                    not control
                    or not control.prefetch
                    or index >= len(sources)
                    or not sources[index].startswith(("https://", "http://"))
                    or (settings.budget and settings.budget.background)
                    or settings.cpu_only
                    or settings.threads
                    or (memory() or 0)
                    < max(2048, settings.budget.ram + 512 if settings.budget else 0)
                ):
                    return
                try:
                    if shutil.disk_usage(AUDIO_DIR).free < 2**30:
                        return
                except OSError:
                    return
                gate()
                trace = Trace(pipeline.root, None)
                control.paths.append(trace.path)
                future = pool.submit(_preload, sources[index], trace, index + 1)
                log.append(f"背景預下載第 {index + 1} 部")

            pipeline.on_audio_ready = start_next
            pipeline.run(source, whisper, settings, report, warnings.append, token=token)
            name = f"{i:03} · {pipeline.media_title or Path(source).name or source}"
            log.append(
                f"{prefix} {name} · 已存歷史紀錄 · "
                + "、".join(
                    {"raw": "原稿", "corrected": "校正", "translated": "翻譯"}[k]
                    for k in pipeline.active
                )
            )
            if pipeline.summary.strip():
                items.append((name, pipeline.summary))
                log[-1] += "、筆記"
                if folder:
                    library.save(folder, name, pipeline.summary)
                    log[-1] += "、已收藏"
            elif settings.summarize:
                log[-1] += " · 無筆記，未納入彙整"
        except MemoryLimit as exc:
            log.append(f"{prefix} 本機 Whisper 停止 · {exc}")
            log.append(f"已完成的紀錄保留，請從第 {i} 部重新開始。")
            yield "\n".join(log), ""
            return
        except Exception as exc:  # noqa: BLE001 - isolate failures between unrelated videos
            log.append(f"{prefix} {source} · 失敗 · {exc}")
        log.extend(f"  ⚠ {msg}" for msg in dict.fromkeys(warnings))
        yield "\n".join(log), ""
    body = ""
    if combine:
        gate()
        log.append(f"總筆記納入 {len(items)}/{len(sources)} 部")
        if items:
            yield from _merge((items, title, settings, folder, log), library, progress, token)
            return
    yield "\n".join(log + ["批次結束，單片結果請到歷史紀錄查看。"]), body


def _merge(pending, library, progress, token):
    items, title, settings, folder, log = pending
    control = current.get()
    if control:
        control.pending = pending
    log = list(log)
    body = ""
    try:
        body = synthesize(
            items,
            title,
            settings.address,
            settings.model,
            progress,
            prompt=settings.prompt,
            threads=settings.threads,
            cpu_only=settings.cpu_only,
            budget=settings.budget,
            whisper=settings.whisper_address,
            token=token,
        )
        if control:
            control.pending = None
        if folder:
            library.save(folder, title, body)
            log.append("總筆記已收藏")
    except Exception as exc:  # noqa: BLE001 - preserve results for manual recovery
        log.append(f"總筆記處理失敗 · {exc}")
        if control and control.pending:
            log.append("可按「重試本批總筆記」沿用已完成的分組。")
    yield "\n".join(log + ["批次結束，單片結果請到歷史紀錄查看。"]), body


def retry_merge(control, library, progress, token=""):
    if not control.pending:
        raise ValueError("本頁沒有待重試的批次總筆記。")
    control.ready.set()
    yield from control.drive(_merge(control.pending, library, progress, token))
