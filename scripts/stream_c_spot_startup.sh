#!/bin/bash
# Boot a single-GPU G4 or eight independent A4 writers on Ubuntu 24.04 with CUDA.
# These servers see only the synthetic note requests, no training files or service account.
set -euo pipefail
exec >>/var/log/stream-c.log 2>&1
date
nemotron=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
gemma=nvidia/Gemma-4-31B-IT-NVFP4
max_seqs=32
case "$(hostname -s)" in
  stream-c-nemotron*) models=("$nemotron") ;;
  stream-c-gemma*) models=("$gemma") ;;
  stream-c-b200)
    models=("$nemotron" "$nemotron" "$nemotron" "$nemotron" "$gemma" "$gemma" "$gemma" "$gemma")
    max_seqs=256 ;;
  *) echo "Unknown Stream C writer"; exit 2 ;;
esac
export DEBIAN_FRONTEND=noninteractive
apt-get -o DPkg::Lock::Timeout=180 update -q
apt-get -o DPkg::Lock::Timeout=180 install -y python3.12-venv python3.12-dev ninja-build build-essential
id -u streamwriter >/dev/null 2>&1 || useradd -m -s /bin/bash streamwriter
cd /home/streamwriter
runuser -u streamwriter -- /usr/bin/python3.12 -m venv vllm-env
runuser -u streamwriter -- vllm-env/bin/pip install --quiet uv
runuser -u streamwriter -- vllm-env/bin/uv pip install --python vllm-env/bin/python 'vllm==0.35.0'
for attempt in {1..60}; do
  if [[ $(nvidia-smi -L | grep -c '^GPU ') == "${#models[@]}" ]]; then break; fi
  sleep 10
done
nvidia-smi
[[ $(nvidia-smi -L | grep -c '^GPU ') == "${#models[@]}" ]] || exit 1
# Populate the shared cache once per distinct model before starting replicas.
runuser -u streamwriter -- vllm-env/bin/python - "${models[@]}" <<'PY'
import sys
import time
from huggingface_hub import snapshot_download

for model in dict.fromkeys(sys.argv[1:]):
    for attempt in range(4):
        try:
            snapshot_download(model, ignore_patterns=["*.bin", "*.pt", "*.gguf", "original/*"])
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * 2**attempt)
PY
for gpu in "${!models[@]}"; do
  backend=()
  if [[ ${#models[@]} == 8 && ${models[gpu]} == "$nemotron" ]]; then
    backend=(--moe-backend flashinfer_cutedsl)
  fi
  # Local, single-GPU replicas share the on-disk model cache. Use distinct vLLM rendezvous ports.
  systemd-run --unit="stream-c-gpu-$gpu" --uid=streamwriter --working-directory=/home/streamwriter \
    --property=Restart=on-failure --property=RestartSec=15s \
    --property="StandardOutput=append:/var/log/stream-c-gpu-$gpu.log" --property=StandardError=inherit \
    /usr/bin/env HOME=/home/streamwriter MAX_JOBS=24 PATH="/home/streamwriter/vllm-env/bin:/usr/local/cuda/bin:$PATH" \
    CUDA_VISIBLE_DEVICES="$gpu" CUDA_HOME=/usr/local/cuda VLLM_PORT="$((29000 + 100 * gpu))" \
    VLLM_HOST_IP=127.0.0.1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 \
    /home/streamwriter/vllm-env/bin/vllm serve "${models[gpu]}" --host 127.0.0.1 --port "$((8000 + gpu))" --max-model-len 16384 \
    --gpu-memory-utilization 0.93 --max-num-seqs "$max_seqs" --limit-mm-per-prompt '{"image":0,"video":0}' \
    "${backend[@]}" --no-enable-log-requests
done
