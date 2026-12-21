#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data1/ken/pcori_dev/onc-causal-inference-swarm-lab"
PYTHON="/home/klkehl/thisenv/bin/python"
TORCHRUN="/home/klkehl/thisenv/bin/torchrun"
CURATED_DIR="/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d/work/curated"
WORK_DIR="${REPO_ROOT}/artifacts/clinical_splade_biomedbert/work"
OUT_DIR="${REPO_ROOT}/artifacts/clinical_splade_biomedbert"

export PYTHONPATH="${REPO_ROOT}"
export PYTHONSAFEPATH=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1

mkdir -p "${WORK_DIR}" "${OUT_DIR}"

echo "=== [Stage 1/3] Building corpus-driven pruned BiomedBERT vocabulary ==="
"${PYTHON}" -m oci.longitudinal.clinical_splade build-vocab \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --max-vocab 10000 \
  --df-min 1e-5 \
  --df-max 0.30

echo "=== [Stage 2/3] Precomputing 2M google/embeddinggemma-biomed text-only embeddings (2x A6000) ==="
"${TORCHRUN}" --standalone --nproc_per_node=2 \
  -m oci.longitudinal.clinical_splade precompute-teacher \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --teacher-model google/embeddinggemma-biomed \
  --prompt-name STS \
  --batch-size 512 \
  --max-length 128

echo "=== [Stage 3/3] Training 2-epoch dual-channel Clinical SPLADE (2x A6000 DDP) ==="
"${TORCHRUN}" --standalone --nproc_per_node=2 \
  -m oci.longitudinal.clinical_splade train \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --output-dir "${OUT_DIR}" \
  --epochs 2 \
  --per-gpu-batch-size 256 \
  --per-gpu-window-batch-size 32 \
  --lr 5e-5 \
  --head-lr 2e-4 \
  --lambda-flops 8e-3 \
  --window-every 4 \
  --log-every 50 \
  --eval-every 500 \
  --num-workers 4

echo "=== Clinical SPLADE training complete: ${OUT_DIR} ==="
