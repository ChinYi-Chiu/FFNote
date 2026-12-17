"""Experimental per-cue acoustic clustering. No voice profiles are persisted."""

import re
import subprocess
import tempfile
from pathlib import Path

from core.resources import ffmpeg_options


def names(value):
    result = tuple(s.strip() for s in re.split("[,，]", value) if s.strip())
    if (
        not 2 <= len(result) <= 6
        or len(set(result)) != len(result)
        or any(s == "待確認" or len(s) > 24 or any(ch in s for ch in "【】\n\r") for s in result)
    ):
        raise ValueError("請填入 2 至 6 個不同的講者名稱，用逗號分隔，每個最多 24 字。")
    return result


def split_label(segment):
    text = segment["text"]
    if not segment.get("speaker_label"):
        return "", text
    match = re.match(r"^【[^【】\n]{1,24}】\s*", text)
    return (match.group(), text[match.end() :]) if match else ("", text)


def classify(path, segments, labels, progress):
    import numpy as np

    # 32 ms windows, log Mel spectrum and cepstral features. Sample at most
    # 100 frames per cue so even long lectures have bounded working memory.
    hz = 700 * np.expm1(np.linspace(0, np.log1p(7600 / 700), 28))
    f = np.fft.rfftfreq(512, 1 / 16000)[:, None]
    filters = np.maximum(
        0, np.minimum((f - hz[:-2]) / (hz[1:-1] - hz[:-2]), (hz[2:] - f) / (hz[2:] - hz[1:-1]))
    )
    dct = np.cos(np.pi / 26 * (np.arange(26)[:, None] + 0.5) * np.arange(1, 14))
    window = np.hanning(512)
    indices = []
    vectors = []
    with tempfile.TemporaryDirectory() as tmp:
        pcm = Path(tmp) / "mono.pcm"
        subprocess.run(
            [
                "ffmpeg",
                *ffmpeg_options(),
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                str(pcm),
            ],
            check=True,
        )
        size = pcm.stat().st_size // 2
        with pcm.open("rb") as audio:
            for i, s in enumerate(segments):
                if i % 25 == 0:
                    progress(0.34, desc=f"分析講者 {i + 1}/{len(segments)}")
                start = max(0, int(s["start"] * 16000))
                length = min(size, int(s["end"] * 16000)) - start
                if length < 2048:
                    continue
                offsets = np.linspace(
                    start, start + length - 512, min(100, length // 256), dtype=int
                )
                frames = []
                for offset in offsets:
                    audio.seek(int(offset) * 2)
                    frames.append(np.frombuffer(audio.read(1024), dtype="<i2"))
                x = np.asarray(frames, dtype=float)
                energy = x.std(axis=1)
                x = x[energy > max(12, energy.max() * 0.12)]
                if len(x) < 3:
                    continue
                spec = abs(np.fft.rfft(x * window, n=1024)) ** 2
                cep = np.log(1 + spec[:, ::2] @ filters) @ dct
                corr = np.fft.irfft(spec)
                lag = corr[:, 45:230].argmax(axis=1) + 45
                voiced = corr[np.arange(len(x)), lag] > 0.32 * corr[:, 0]
                pitch = np.median(np.log(16000 / lag[voiced])) if voiced.any() else np.log(160)
                vectors.append(np.r_[cep.mean(0), cep.std(0) * 0.5, 40 * pitch])
                indices.append(i)
    if len(vectors) < len(labels):
        raise ValueError("可分析的語音段落不足")
    x = np.array(vectors)
    centers = [x[0]]
    for _ in labels[1:]:
        dist = np.min([((x - c) ** 2).sum(1) for c in centers], axis=0)
        if dist.max() < 1e-6:
            raise ValueError("無法分辨不同聲音")
        centers.append(x[dist.argmax()])
    for _ in range(20):
        groups = np.argmin([((x - c) ** 2).sum(1) for c in centers], axis=0)
        updated = [
            x[groups == j].mean(0) if (groups == j).any() else c for j, c in enumerate(centers)
        ]
        if np.allclose(updated, centers):
            break
        centers = updated
    order = list(dict.fromkeys(groups))
    result = ["待確認"] * len(segments)
    for i, g in zip(indices, groups, strict=True):
        result[i] = labels[order.index(g)]
    return result
