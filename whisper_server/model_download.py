"""Use the same model files and cache as Faster-Whisper, with download events."""

import time
from pathlib import Path


def model_path(name, notify):
    from faster_whisper.utils import _MODELS
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from tqdm.auto import tqdm

    files = [
        "config.json",
        "preprocessor_config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.*",
    ]
    repo = _MODELS[name]
    notify("檢查 Whisper 模型快取")
    try:
        folder = snapshot_download(repo, local_files_only=True, allow_patterns=files)
        if all(
            (Path(folder) / item).is_file()
            for item in ("model.bin", "config.json", "tokenizer.json")
        ):
            return folder
    except LocalEntryNotFoundError:
        pass
    notify(f"下載 Whisper 模型 {name}，等待伺服器回報大小")

    class Monitor(tqdm):
        last = 0

        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            result = super().update(n)
            if time.monotonic() - self.last < 0.5 and self.n != self.total:
                return result
            self.last = time.monotonic()
            if self.unit == "B":
                label = "組裝模型" if "reconstruct" in (self.desc or "").lower() else "下載模型"
                detail = f"{self.n / 1048576:.1f} MiB"
                if self.total and self.total >= self.n:
                    detail += f" / {self.total / 1048576:.1f} MiB（目前回報）"
            else:
                label = "下載模型檔案"
                detail = f"{self.n}/{self.total or '?'}"
            notify(f"{label} · {detail}")
            return result

    return snapshot_download(repo, allow_patterns=files, tqdm_class=Monitor)
