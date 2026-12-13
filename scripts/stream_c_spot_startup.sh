#!/bin/bash
# Boot script for a dedicated G4 Spot pilot VM on the Ubuntu 24.04 CUDA 12.9 DLVM.
# These servers see only the synthetic note requests, no training files or service account.
set -euo pipefail
exec >>/var/log/stream-c.log 2>&1
date
case "$(hostname -s)" in
  stream-c-nemotron*) model=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 ;;
  stream-c-gemma*) model=nvidia/Gemma-4-31B-IT-NVFP4 ;;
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
  if nvidia-smi -L; then break; fi
  sleep 10
done
nvidia-smi
exec runuser -u streamwriter -- env PATH="/home/streamwriter/vllm-env/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 \
  vllm-env/bin/vllm serve "$model" --host 127.0.0.1 --port 8000 --max-model-len 16384 \
  --gpu-memory-utilization 0.93 --max-num-seqs 32 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --no-enable-log-requests
