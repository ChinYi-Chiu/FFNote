# Ubuntu 內網 Whisper 服務

適合單張 Titan RTX（24 GB 顯存）。服務使用 CUDA FP16，一次只執行一個任務，不會在 CUDA 失敗時靜默切換 CPU。與直接安裝的 Ollama 分開執行，不需要 Docker，也不需要修改 Ollama。

## 更新辨識語言與進度回報

停止舊服務，更新同一資料夾的 `server.py`、`hardware.py` 和 `model_download.py`，保留原有的 .venv、啟動環境變數與模型快取。用原服務帳號執行 `bash start.sh`。確認 `/health` 回傳的 languages 包含 auto、en、ja。舊客戶端不傳 language 時沿用 auto。

`POST /jobs?model=small&language=ja` 可指定日文，英文使用 en。快取會區分語言。查詢任務的 detail 會回報下載、載入及辨識狀態，timings 會列出已結束的模型準備、GPU 載入及推論步驟。已在 GPU 的模型會跳過下載和載入。下載細節依 Hugging Face 套件版本及傳輸方式而異。

## 安裝與啟動

把整個 `whisper_server` 資料夾放在 Ubuntu 主機，使用一般使用者執行。建議 Ubuntu 22.04 或 24.04、Python 3.10 至 3.12，先確認 NVIDIA 驅動支援 CUDA 12，且 `nvidia-smi` 看得到 Titan RTX。安裝腳本會在獨立的虛擬環境安裝 CUDA 12 的 cuBLAS、cuDNN 9 和 Faster-Whisper。

```bash
cd whisper_server
sudo apt update
sudo apt install -y python3-venv
bash setup.sh
hostname -I
```

將下例的位址換成 Ubuntu 主機實際的內網 IP。若位址確實為畫面中的 `192.168.18.41`，可直接使用。預設僅監聽本機。下列指令每次產生一個新 Token，請保留本次顯示的值供客戶端使用。

```bash
export WHISPER_HOST=192.168.18.41
export WHISPER_TOKEN="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
printf '%s\n' "$WHISPER_TOKEN"
bash start.sh
```

保持終端機執行，或使用 tmux。停止服務按 Ctrl+C。若已啟用 UFW，可用 `sudo ufw allow from 192.168.18.50 to any port 8000 proto tcp`，請把 `192.168.18.50` 改為 FFNote 電腦的 IP。只開放可信任電腦，勿將服務轉發到公網。HTTP 沒有加密，Token 只能做存取控制。跨不受信任的網路請使用 HTTPS 反向代理或 SSH 通道。

## FFNote 端

1. Windows 完整版可直接使用。只需要遠端轉錄時可在新目錄以 Python 3.11 執行 `setup_client.bat`，再執行 `run_gui.bat`。輕量版不安裝 Torch、Faster-Whisper、CUDA。FFmpeg 仍需在 PATH。
2. 展開「Whisper 伺服器」，填寫 `http://192.168.18.41:8000` 和 Token，按「檢查 Whisper 伺服器」。若未設定 WHISPER_TOKEN，欄位可留空。請勿把 Token 加在網址中。
3. Ollama 欄位另填 `http://192.168.18.41:11434`，按「檢查模型」。兩個服務互相獨立。Whisper 只接受 FFNote 提供的這個服務協定。
4. 首次可用一小段音訊、`small` 模型先測試，再選 `large-v3-turbo`。模型首次使用時由伺服器從 Hugging Face 下載，之後重用磁碟快取。健康檢查不會下載模型。可在 Ubuntu 另開終端機執行 `watch -n 1 nvidia-smi` 和 `free -h` 確認負載。

## 8 GB RAM 與 GPU 共用

只啟動一個 Uvicorn worker。相同模型連續使用時常駐，切換前先釋放舊模型。預設閒置 120 秒後釋放，若 Ollama 和 Whisper 合用 GPU 時出現顯存不足，可在啟動前執行 `export WHISPER_IDLE_SECONDS=0`，讓每次轉錄完成後釋放模型。這無法強制卸載 Ollama 已載入的模型。系統 RAM 只有 8 GB 時請避免同時執行多個大型模型，長片建議先分段。服務支援 1 個執行中及 6 個排隊任務。

## 傳輸及保存

客戶端只上傳 16 kHz 單聲道 PCM16 WAV，伺服器單次上限 256 MiB（約 139 分鐘）。超過時客戶端會自動切成每段約一小時，在分界附近優先選擇較安靜的位置，逐段上傳並依音訊取樣位置還原全片時間軸。若分界附近持續有人聲，跨段詞句的辨識仍可能受影響。伺服器會暫存上傳音訊並在任務完成或失敗時刪除。進度與剩餘時間依已辨識片段估算。相同 WAV 與模型可在一小時內重用記憶體中的結果，重新啟動後清空。指定「從下載開始」或「從 Whisper 開始」會略過結果快取。若服務中斷，客戶端會顯示錯誤，不會回退到本機推論。

## 修復 PyAV 音訊解碼錯誤

如果服務紀錄出現 `open() got an unexpected keyword argument 'metadata_errors'`，Faster-Whisper 1.2.1 與 PyAV 19 的介面不相容。停止服務，在 whisper_server 目錄用安裝環境的帳號執行以下指令，再以原有設定啟動服務。

```bash
.venv/bin/python -m pip install --only-binary=:all: "av==18.1.1"
.venv/bin/python -m pip check
bash start.sh
```

請沿用原本啟動服務的使用者及模型快取位置。更新 PyAV 不會刪除已下載的模型。


## 保留伺服器記憶體

新版提供 `GET /resources`，使用與 `/health` 相同的 Token 驗證。它只列出主機 RAM、NVIDIA 顯存（MiB）、目前模型與忙碌狀態。Linux 可從 `/proc/meminfo` 讀取記憶體，無須安裝額外服務。

服務預設保留 RAM 和顯存各 1024 MiB。想提高保留量，可在啟動前設定，例如：

```bash
export WHISPER_RESERVE_RAM_MIB=1536
export WHISPER_RESERVE_VRAM_MIB=2048
bash start.sh
```

啟動模型前與轉錄前都會檢查。客戶端只能提高保留值。若工作要求釋放、可用 RAM 低於 3072 MiB、任一張卡剩餘顯存低於 4096 MiB，或設定了零閒置時間，工作程序會先釋放 Whisper 再回報完成。其餘情況沿用閒置時間。已完成任務的快取命中不會中斷其他人正在執行的工作。
