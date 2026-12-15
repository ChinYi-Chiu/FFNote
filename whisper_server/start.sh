#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
libs=$(.venv/bin/python -c 'import site,glob; print(":".join(glob.glob(site.getsitepackages()[0]+"/nvidia/*/lib")))')
export LD_LIBRARY_PATH="${libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -c 'import ctranslate2 as ct; assert "float16" in ct.get_supported_compute_types("cuda"), "CUDA FP16 unavailable"'
exec .venv/bin/python -m uvicorn server:app --host "${WHISPER_HOST:-127.0.0.1}" --port "${WHISPER_PORT:-8000}" --workers 1
