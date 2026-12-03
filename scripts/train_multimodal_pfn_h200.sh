#!/usr/bin/env bash
#
# Production Stage-3 Training: Self-Contained 2-Phase Selective-Co-Adaptation Multimodal CausalPFN.
#
# Complete 3-stage reproducible pipeline (zero legacy Run 5 / v6 / v7 / v8 warm-start chain):
#   Stage 1 (frozen): Clinical text encoder      (TEXT_BACKBONE_DIR, TinyOncBERT)
#   Stage 2 (base):   Tabular causal PFN head    (TABULAR_PFN_DIR, SparseTabularCausalPFN)
#   Stage 3 (this):   From-scratch 5-stream MultimodalTemporalEncoder trained cleanly in two phases:
#       * Phase 3a (steps 1..250, frozen-head warmup):
#           - Tabular head strictly frozen (--tabular-freeze-steps 250, lr=0, head_drift=0,
#             0% tabular replay -> 50% mmai/v23 + 50% nemotron_5000).
#           - Annealed Z-only auxiliary in-context loss (0.35 -> 0.0) + smooth affine linear ARD
#             gate floor (0.20 -> 0.0) wake up all 5 streams, HTR's ChunkNumberSummary, and both
#             zero-init residual text/numeric adapters natively aligned to the Stage-2 head.
#       * Phase 3b (steps 251..1500, selective gentle head co-adaptation):
#           - Gently unfreezes tabular_head (lr=2e-5, L2-SP anchor=2e-4, 50% pure-tabular replay /
#             25% mmai/v23 / 25% nemotron_5000) so its role_encoder, ARD gates, and Two-Way TabPFN
#             layers learn to route the 32 learned Z columns and [SentKM + NumKM + DedupTFIDF].
#           - --detach-head-on-notes-only holds tabular_head frozen during noisy notes_only
#             micro-steps (50% of v23, 35% of nemotron_5000) so full causal gradients still flow
#             through the head into ChunkNumberSummary + residual adapters WITHOUT inducing
#             unmeasured-confounding CATE shrinkage on tabular_head.
#
# Explicit text & numeric representation (sent_256_num_128_tfidf_192, zero LLM extraction):
#   - Frozen clinical sentence prototypes (SentKM-256)
#   - Study-adaptive [MASK]-anchored continuous numeric prototypes (NumKM-128, tau=0.70)
#   - Strictly context-only correlation-deduplicated unhashed 1-2gram clinical TF-IDF
#     (192 cols, max_corr=0.60, cand_vocab=1500)
#
# Strictly keeps mmai/v23 test split reserved (uses validation split for all monitoring & eval).
#
# Usage:
#   ./scripts/train_multimodal_pfn_h200.sh                                                    # default 2-phase co-adapt
#   FREEZE_CATE_GATES=1 SCREEN_LEARNED_WARMUP_ONLY=1 ./scripts/train_multimodal_pfn_h200.sh   # CATE-locked + merit-screened Z
#   FREEZE_TABULAR_HEAD=1 ./scripts/train_multimodal_pfn_h200.sh                              # permanent frozen-head ablation
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${HOME}/thisenv/bin/python" ]]; then
    PYTHON="${HOME}/thisenv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  else
    PYTHON="$(command -v python3)"
  fi
fi

RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/artifacts}"
TEXT_BACKBONE_DIR="${TEXT_BACKBONE_DIR:-${RUN_ROOT}/tinyoncbert_6l_384d}"
TABULAR_PFN_DIR="${TABULAR_PFN_DIR:-${RUN_ROOT}/tabular_causal_pfn_v5_h200}"
FREEZE_TABULAR_HEAD="${FREEZE_TABULAR_HEAD:-0}"
FREEZE_CATE_GATES="${FREEZE_CATE_GATES:-0}"
SCREEN_LEARNED_WARMUP_ONLY="${SCREEN_LEARNED_WARMUP_ONLY:-0}"
if [[ -z "${RUN_DIR:-}" ]]; then
  if [[ "${FREEZE_TABULAR_HEAD}" == "1" ]]; then
    RUN_DIR="${RUN_ROOT}/multimodal_causal_pfn"
  elif [[ "${FREEZE_CATE_GATES}" == "1" ]] || [[ "${SCREEN_LEARNED_WARMUP_ONLY}" == "1" ]]; then
    RUN_DIR="${RUN_ROOT}/multimodal_causal_pfn_coadapt_cate_locked"
  else
    RUN_DIR="${RUN_ROOT}/multimodal_causal_pfn_coadapt"
  fi
fi
PARAPHRASE_BANK="${PARAPHRASE_BANK:-${REPO_ROOT}/synthetic_data/designs/nemotron_5000_paraphrases.json.gz}"

if [[ -z "${V23_CACHE_DIR:-}" ]]; then
  if [[ -f "${RUN_ROOT}/mmai_v23_multimodal_cache/manifest.json" ]]; then
    V23_CACHE_DIR="${RUN_ROOT}/mmai_v23_multimodal_cache"
  else
    V23_CACHE_DIR="${RUN_ROOT}/mmai_v23_option_b_v8_cache"
  fi
fi

DEVICE="${DEVICE:-cuda}"
STEPS="${STEPS:-1500}"
NUM_WORKERS="${NUM_WORKERS:-3}"
AUX_Z_LOSS_WEIGHT="${AUX_Z_LOSS_WEIGHT:-0.35}"
LEARNED_GATE_FLOOR="${LEARNED_GATE_FLOOR:-0.20}"
TEMPORAL_WARMUP_STEPS="${TEMPORAL_WARMUP_STEPS:-250}"

HEAD_ARGS=()
if [[ "${FREEZE_TABULAR_HEAD}" == "1" ]]; then
  HEAD_MODE_LABEL="permanently frozen (lr=0, 0% tabular replay)"
  TABULAR_LR="0.0"
  ANCHOR_WEIGHT="0.0"
  DEFAULT_V23_PROB="0.50"
  DEFAULT_MM_PROB="0.50"
  HEAD_ARGS=(--freeze-tabular-head)
else
  TABULAR_FREEZE_STEPS="${TABULAR_FREEZE_STEPS:-250}"
  TABULAR_LR="${TABULAR_LR:-2e-5}"
  ANCHOR_WEIGHT="${ANCHOR_WEIGHT:-2e-4}"
  DEFAULT_V23_PROB="0.25"
  DEFAULT_MM_PROB="0.25"
  HEAD_MODE_LABEL="2-phase selective co-adaptation (frozen s1..${TABULAR_FREEZE_STEPS}, then lr=${TABULAR_LR}, anchor=${ANCHOR_WEIGHT}, detach_notes_only=1, freeze_cate_gates=${FREEZE_CATE_GATES}, screen_learned_warmup_only=${SCREEN_LEARNED_WARMUP_ONLY})"
  HEAD_ARGS=(
    --tabular-freeze-steps "${TABULAR_FREEZE_STEPS}"
    --detach-head-on-notes-only
    --tabular-min-context 80
    --tabular-max-context 4000
    --tabular-query-size 128
    --tabular-min-features 20
    --tabular-max-features 2500
    --tabular-weight-decay 1e-4
  )
  if [[ "${FREEZE_CATE_GATES}" == "1" ]]; then
    HEAD_ARGS+=(--freeze-cate-gates)
  fi
fi
if [[ "${SCREEN_LEARNED_WARMUP_ONLY}" == "1" ]]; then
  HEAD_ARGS+=(--screen-learned-during-warmup-only)
fi

# Optional warm-start override (disabled by default for a clean, self-contained 3-stage pipeline)
STRUCTURED_INIT_ARGS=()
if [[ -n "${STRUCTURED_INIT_DIR:-}" ]] && [[ "${STRUCTURED_INIT_DIR}" != "none" ]]; then
  STRUCTURED_INIT_ARGS=(--structured-init-dir "${STRUCTURED_INIT_DIR}")
  STRUCTURED_INIT_LABEL="${STRUCTURED_INIT_DIR}"
else
  STRUCTURED_INIT_LABEL="none (from scratch)"
fi

V23_ARGS=()
USE_V23=0
if [[ -f "${V23_CACHE_DIR}/manifest.json" ]] && [[ "${V23_PROB:-${DEFAULT_V23_PROB}}" != "0" ]] && [[ "${V23_PROB:-${DEFAULT_V23_PROB}}" != "0.0" ]]; then
  USE_V23=1
  V23_PROB="${V23_PROB:-${DEFAULT_V23_PROB}}"
  MULTIMODAL_PROB="${MULTIMODAL_PROB:-${DEFAULT_MM_PROB}}"
  V23_ARGS=(
    --v23-cache-dir "${V23_CACHE_DIR}"
    --v23-prob "${V23_PROB}"
    --v23-train-split "${V23_TRAIN_SPLIT:-train_unseen}"
    --v23-eval-split "${V23_EVAL_SPLIT:-validation}"
    --v23-eval-studies "${V23_EVAL_STUDIES:-32}"
    --v23-eval-context "${V23_EVAL_CONTEXT:-800}"
    --v23-min-context "${V23_MIN_CONTEXT:-120}"
    --v23-max-context "${V23_MAX_CONTEXT:-4000}"
    --v23-query-size "${V23_QUERY_SIZE:-128}"
    --v23-notes-only-prob "${V23_NOTES_ONLY_PROB:-0.50}"
    --v23-within-cancer-prob "${V23_WITHIN_CANCER_PROB:-0.65}"
    --v23-numeric-factor-boost "${V23_NUMERIC_FACTOR_BOOST:-0.50}"
  )
else
  echo "WARNING: ${V23_CACHE_DIR}/manifest.json not found! Build the note cache once via:" >&2
  echo "  ${PYTHON} -m oci.longitudinal.mmai_v23 prepare --output-dir ${V23_CACHE_DIR} --backbone-path ${TEXT_BACKBONE_DIR}" >&2
  V23_PROB="0.0"
  if [[ "${FREEZE_TABULAR_HEAD}" == "1" ]]; then
    MULTIMODAL_PROB="${MULTIMODAL_PROB:-1.0}"
  else
    MULTIMODAL_PROB="${MULTIMODAL_PROB:-0.50}"
  fi
fi

echo "=== Production Stage-3 Multimodal CausalPFN (Self-Contained 3-Stage Pipeline) ==="
echo "Using PYTHON=${PYTHON}"
echo "Using RUN_DIR=${RUN_DIR}"
echo "Using TEXT_BACKBONE_DIR=${TEXT_BACKBONE_DIR} (FROZEN)"
echo "Using TABULAR_PFN_DIR=${TABULAR_PFN_DIR} (${HEAD_MODE_LABEL})"
echo "Using STRUCTURED_INIT=${STRUCTURED_INIT_LABEL}"
echo "Using WARMUP: aux_z_loss_weight=${AUX_Z_LOSS_WEIGHT}, learned_gate_floor=${LEARNED_GATE_FLOOR}, temporal_warmup_steps=${TEMPORAL_WARMUP_STEPS}"
echo "Using USE_V23=${USE_V23} V23_CACHE_DIR=${V23_CACHE_DIR} V23_PROB=${V23_PROB} MULTIMODAL_PROB=${MULTIMODAL_PROB}"
echo "Using STEPS=${STEPS} NUM_WORKERS=${NUM_WORKERS} DEVICE=${DEVICE}"

"${PYTHON}" -m oci.longitudinal.option_b train \
  --run-dir "${RUN_DIR}" \
  --tabular-init-dir "${TABULAR_PFN_DIR}" \
  --backbone-path "${TEXT_BACKBONE_DIR}" \
  "${STRUCTURED_INIT_ARGS[@]}" \
  --paraphrase-bank "${PARAPHRASE_BANK}" \
  --feature-preset "${FEATURE_PRESET:-sent_256_num_128_tfidf_192}" \
  --num-km-tau "${NUM_KM_TAU:-0.70}" \
  --lex-tfidf-max-corr "${LEX_TFIDF_MAX_CORR:-0.60}" \
  --enable-note-numeric-stream \
  --note-numeric-queries "${NOTE_NUMERIC_QUERIES:-8}" \
  --enable-text-adapter \
  --text-adapter-bottleneck "${TEXT_ADAPTER_BOTTLENECK:-192}" \
  --learned-temporal-dim "${LEARNED_TEMPORAL_DIM:-32}" \
  --event-width 128 \
  --event-layers 2 \
  --event-heads 4 \
  --temporal-chunk-size 1024 \
  --steps "${STEPS}" \
  --grad-accum-steps 8 \
  --multimodal-prob "${MULTIMODAL_PROB}" \
  --multimodal-notes-only-prob "${MULTIMODAL_NOTES_ONLY_PROB:-0.35}" \
  --min-context-size 100 \
  --context-size 5000 \
  --query-size 64 \
  --temporal-lr "${TEMPORAL_LR:-2e-4}" \
  --tabular-lr "${TABULAR_LR}" \
  --weight-decay 1e-2 \
  --anchor-weight "${ANCHOR_WEIGHT}" \
  --aux-z-loss-weight "${AUX_Z_LOSS_WEIGHT}" \
  --learned-gate-floor "${LEARNED_GATE_FLOOR}" \
  --temporal-warmup-steps "${TEMPORAL_WARMUP_STEPS}" \
  --warmup-steps "${WARMUP_STEPS:-30}" \
  --save-every 100 \
  --eval-every 100 \
  --eval-studies 32 \
  --eval-context-size 5000 \
  --eval-query-size 64 \
  --tabular-eval-studies 32 \
  --tabular-eval-context 800 \
  --tabular-eval-features 500 \
  --seed 42 \
  --precision auto \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  "${HEAD_ARGS[@]}" \
  "${V23_ARGS[@]}"

echo "=== Running 1,000-study held-out paraphrased evaluation ==="
"${PYTHON}" -m oci.longitudinal.option_b evaluate \
  --run-dir "${RUN_DIR}" \
  --backbone-path "${TEXT_BACKBONE_DIR}" \
  --studies 1000 \
  --context-size 5000 \
  --query-size 64 \
  --seed 42 \
  --precision auto \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  --output "${RUN_DIR}/eval_n5000_1000studies.json"

if [[ -f "${V23_CACHE_DIR}/manifest.json" ]]; then
  V23_FINAL_EVAL_SPLIT="${V23_FINAL_EVAL_SPLIT:-validation}"
  echo "=== Running held-out MMAI v23 ${V23_FINAL_EVAL_SPLIT}-split evaluation (Tabular PFN vs Multimodal PFN) ==="
  "${PYTHON}" -m oci.longitudinal.mmai_v23 evaluate \
    --cache-dir "${V23_CACHE_DIR}" \
    --split "${V23_FINAL_EVAL_SPLIT}" \
    --tabular-run-dir "${TABULAR_PFN_DIR}" \
    --option-b-run-dir "${RUN_DIR}" \
    --backbone-path "${TEXT_BACKBONE_DIR}" \
    --studies 64 \
    --context-size 800 \
    --query-size 128 \
    --sent-km-k 256 \
    --num-km-tau "${NUM_KM_TAU:-0.70}" \
    --numeric-factor-boost "${V23_NUMERIC_FACTOR_BOOST:-0.50}" \
    --device "${DEVICE}" \
    --output "${RUN_DIR}/eval_v23_${V23_FINAL_EVAL_SPLIT}.json"
fi

echo "=== Running full Multimodal & Tabular PFN benchmark suite ==="
"${PYTHON}" "${REPO_ROOT}/scripts/eval_multimodal_suite.py" \
  --tabular-dir "${TABULAR_PFN_DIR}" \
  --backbone-path "${TEXT_BACKBONE_DIR}" \
  --skip-run5 \
  --option-b-run-dir "${RUN_DIR}" \
  --presets sent_256 sent_256_num_128_tfidf_192 struct_only sent_256_lex_128 option_a_temp128 option_a_full \
  --complex-presets sent_256 sent_256_num_128_tfidf_192 option_a_full \
  --output-dir "${RUN_DIR}/eval_full_suite" \
  --device "${DEVICE}"

if [[ -f "${RUN_ROOT}/n5000_h200/data/dataset.parquet" ]]; then
  echo "=== Running S0/n5000/seed101 5-fold strictly-raw-notes & Stage-2 evaluation ==="
  N5000_EXTRA_ARGS=()
  if [[ -f "${RUN_ROOT}/multimodal_causal_pfn_coadapt/best_checkpoint.pt" ]] && [[ "${RUN_DIR}" != "${RUN_ROOT}/multimodal_causal_pfn_coadapt" ]]; then
    N5000_EXTRA_ARGS+=(--extra-run-dir "${RUN_ROOT}/multimodal_causal_pfn_coadapt")
  fi
  "${PYTHON}" "${REPO_ROOT}/scripts/eval_n5000_raw_notes.py" \
    --run-dir "${RUN_DIR}" \
    ${N5000_EXTRA_ARGS[@]+"${N5000_EXTRA_ARGS[@]}"} \
    --tabular-dir "${TABULAR_PFN_DIR}" \
    --backbone-path "${TEXT_BACKBONE_DIR}" \
    --cohort-dir "${RUN_ROOT}/n5000_h200" \
    --device "${DEVICE}" \
    --output "${RUN_DIR}/eval_n5000_s0_seed101.json"
fi
