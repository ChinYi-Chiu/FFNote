"""Run each input independently, retaining all completed Runs on disk."""

import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp

from core.library import synthesize
from core.pipeline import Pipeline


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
    log = []
    items = []
    for i, source in enumerate(sources, 1):
        prefix = f"{i}/{len(sources)}"

        def report(value, desc, prefix=prefix, index=i):
            progress((index - 1 + value) / len(sources) * 0.94, desc=f"第 {prefix} 部 · {desc}")

        warnings = []
        try:
            pipeline = Pipeline()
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
        except Exception as exc:  # noqa: BLE001 - isolate failures between unrelated videos
            log.append(f"{prefix} {source} · 失敗 · {exc}")
        log.extend(f"  ⚠ {msg}" for msg in dict.fromkeys(warnings))
        yield "\n".join(log), ""
    body = ""
    if combine:
        log.append(f"總筆記納入 {len(items)}/{len(sources)} 部")
        if items:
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
                )
                if folder:
                    library.save(folder, title, body)
                    log.append("總筆記已收藏")
            except Exception as exc:  # noqa: BLE001 - isolate failures between unrelated videos
                log.append(f"總筆記處理失敗 · {exc}")
    yield "\n".join(log + ["批次結束，單片結果請到歷史紀錄查看。"]), body
