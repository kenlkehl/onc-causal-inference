#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data1/ken/pcori_dev/onc-causal-inference-swarm-lab"
PYTHON="/home/klkehl/thisenv/bin/python"
TORCHRUN="/home/klkehl/thisenv/bin/torchrun"
WORK_DIR="${REPO_ROOT}/artifacts/clinical_splade_v2_biomedbert/work"
CURATED_DIR="${WORK_DIR}/curated_v2"
OUT_DIR="${REPO_ROOT}/artifacts/clinical_splade_v2_biomedbert"

export PYTHONPATH="${REPO_ROOT}"
export PYTHONSAFEPATH=1
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1

mkdir -p "${WORK_DIR}" "${OUT_DIR}"

echo "=== [Stage 1/4] Curating strictly patient-disjoint zero-overlap train/val/test corpus ==="
"${PYTHON}" -m oci.longitudinal.clinical_splade_v2 curate-grouped \
  --curated-dir "${CURATED_DIR}" \
  --train-sentences 1200000 \
  --train-windows 160000 \
  --val-sentences 4096 \
  --val-windows 512 \
  --test-sentences 4096 \
  --test-windows 512 \
  --seed 42

echo "=== [Stage 2/4] Building strictly train-only pruned BiomedBERT vocabulary (V_p <= 6000) ==="
"${PYTHON}" -m oci.longitudinal.clinical_splade_v2 build-vocab \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --max-vocab 6000 \
  --df-min 5e-5 \
  --df-max 0.25

echo "=== [Stage 3/4] Precomputing train-only centered google/embeddinggemma-biomed teacher (2x A6000) ==="
"${TORCHRUN}" --standalone --nproc_per_node=2 \
  -m oci.longitudinal.clinical_splade_v2 precompute-teacher \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --teacher-model google/embeddinggemma-biomed \
  --prompt-name STS \
  --batch-size 512 \
  --max-length 128

echo "=== [Stage 4/4] Training 2-epoch 3-channel clause-scoped Clinical SPLADE v2 (2x A6000 DDP) ==="
"${TORCHRUN}" --standalone --nproc_per_node=2 \
  -m oci.longitudinal.clinical_splade_v2 train \
  --curated-dir "${CURATED_DIR}" \
  --work-dir "${WORK_DIR}" \
  --output-dir "${OUT_DIR}" \
  --epochs 2 \
  --per-gpu-batch-size 256 \
  --per-gpu-window-batch-size 32 \
  --lr 5e-5 \
  --head-lr 2e-4 \
  --lambda-flops 1.6e-2 \
  --window-every 4 \
  --log-every 50 \
  --eval-every 500 \
  --num-workers 4 \
  --seed 42

echo "=== Clinical SPLADE v2 training complete: ${OUT_DIR} ==="
