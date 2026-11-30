#!/usr/bin/env bash
#
# Production Stage-3 Training: Self-Contained Frozen-Head Multimodal Longitudinal CausalPFN.
#
# Complete 3-stage reproducible pipeline (zero legacy warm-start chain):
#   Stage 1 (frozen): Clinical text encoder      (TEXT_BACKBONE_DIR, TinyOncBERT)
#   Stage 2 (frozen): Tabular causal PFN head    (TABULAR_PFN_DIR, SparseTabularCausalPFN)
#   Stage 3 (this):   From-scratch 5-stream MultimodalTemporalEncoder trained underneath the
#                     frozen Stage-1 & Stage-2 models (zero head drift, zero tabular forgetting,
#                     zero pure-tabular replay needed).
#
# Explicit text & numeric representation (sent_256_num_128_tfidf_192, zero LLM extraction):
#   - Frozen clinical sentence prototypes (SentKM-256)
#   - Study-adaptive [MASK]-anchored continuous numeric prototypes (NumKM-128, tau=0.70)
#   - Strictly context-only correlation-deduplicated unhashed 1-2gram clinical TF-IDF
#     (192 cols, max_corr=0.60, cand_vocab=1500)
#
# Trainable 5-stream temporal & note-numeric encoder (trained cleanly from scratch):
#   - Timestamped labs, vitals, encounters, and PROs EventTransformers
#   - Chronological note stream with HTR's ChunkNumberSummary + zero-init residual embedding
#     adapters (per-note & numeric-anchor contexts) -> CrossModalTimeline -> 32 learned cols (Z)
#   - Annealed from-scratch temporal warmup (steps 1..250 -> 0.0 for steps 251..1500):
#       * Z-only auxiliary in-context loss (0.35 -> 0.0) so all 5 streams learn full clinical
#         state representations natively aligned to the frozen tabular PFN head.
#       * Learned-column linear ARD gate floor (0.20 -> 0.0) preventing step-0 ARD suppression.
#
# Training mixture (grad_accum_steps=8, 0% tabular replay):
#   - 50% (4/8 micro-steps): Backbone-disjoint MMAI v23 long-note cache (55% notes-only, 50% numeric boost)
#   - 50% (4/8 micro-steps): nemotron_5000 5-stream longitudinal simulator (35% notes-only dropout)
#
# Strictly keeps mmai/v23 test split reserved (uses validation split for all monitoring & eval).
#
# Usage:
#   ./scripts/train_multimodal_pfn_h200.sh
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
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/multimodal_causal_pfn}"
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
if [[ -f "${V23_CACHE_DIR}/manifest.json" ]] && [[ "${V23_PROB:-0.50}" != "0" ]] && [[ "${V23_PROB:-0.50}" != "0.0" ]]; then
  USE_V23=1
  V23_PROB="${V23_PROB:-0.50}"
  MULTIMODAL_PROB="${MULTIMODAL_PROB:-0.50}"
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
    --v23-notes-only-prob "${V23_NOTES_ONLY_PROB:-0.55}"
    --v23-within-cancer-prob "${V23_WITHIN_CANCER_PROB:-0.65}"
    --v23-numeric-factor-boost "${V23_NUMERIC_FACTOR_BOOST:-0.50}"
  )
else
  echo "WARNING: ${V23_CACHE_DIR}/manifest.json not found! Build the note cache once via:" >&2
  echo "  ${PYTHON} -m oci.longitudinal.mmai_v23 prepare --output-dir ${V23_CACHE_DIR} --backbone-path ${TEXT_BACKBONE_DIR}" >&2
  V23_PROB="0.0"
  MULTIMODAL_PROB="${MULTIMODAL_PROB:-1.0}"
fi

echo "=== Production Stage-3 Multimodal CausalPFN (Frozen Text + Frozen Tabular Head, From-Scratch 5-Stream Encoder) ==="
echo "Using PYTHON=${PYTHON}"
echo "Using RUN_DIR=${RUN_DIR}"
echo "Using TEXT_BACKBONE_DIR=${TEXT_BACKBONE_DIR} (FROZEN)"
echo "Using TABULAR_PFN_DIR=${TABULAR_PFN_DIR} (FROZEN)"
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
  --freeze-tabular-head \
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
  --tabular-lr 0.0 \
  --weight-decay 1e-2 \
  --anchor-weight 0.0 \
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
