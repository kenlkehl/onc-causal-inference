#!/usr/bin/env bash
# Method 10 chunk-retrieval ablation, end to end on one CPU host (resumable: finished
# outputs are skipped). Usage: experiments/method10_chunk_retrieval_ablation/run_all.sh [STEP]
#   STEP = labels | nuisances | queries | evaluate | all (default)
#   Query jobs on a GPU host (same filesystem): PY=.venv-cu128/bin/python QUERY_DEVICES="cuda:0 cuda:1" ... queries
#   EXPERIMENTS = "primary temperature" (default; primary = Max vs Smooth-Max T=0.05,
#                 temperature = Smooth-Max T=0.02 and 0.10 on the same starts;
#                 nolasso = the follow-up: same starts, DINA with lambda = 0, arms l0-max, l0-lme_0.05)
#   Follow-up evaluation: RESULTS="results_nolasso results_primary" EVAL_NAME=evaluation_nolasso ... evaluate
set -euo pipefail
cd "$(dirname "$0")/../.."
HERE=experiments/method10_chunk_retrieval_ablation
PY=${PY:-.venv/bin/python}
OUT=${OUT:-artifacts/method10_chunk_retrieval_ablation}
SRC=/clin-ksg/onc-causal-inference
NUIS_JOBS=${NUIS_JOBS:-40}  # each fit is GIL-bound at ~1.5 cores
QUERY_JOBS=${QUERY_JOBS:-15}
SEEDS=${SEEDS:-"0 1 2 3 4"}
declare -A RUN=(
  [one_conf_one_mod]=$SRC/artifacts/research_all_evidence/one_conf_one_mod_nsclc_full
  [five_conf_five_mod]=$SRC/artifacts/research_all_evidence/five_conf_five_mod_nsclc_full
)
declare -A DATA=(
  [one_conf_one_mod]=$SRC/synthetic_data/example_synthetic_datasets/one_confounder_one_effect_modifier_nsclc_with_structured/dataset.parquet
  [five_conf_five_mod]=$SRC/synthetic_data/example_synthetic_datasets/five_confounders_five_effect_modifiers_nsclc_with_structured/dataset.parquet
)
COHORTS=${COHORTS:-"one_conf_one_mod five_conf_five_mod"}
EXPERIMENTS=${EXPERIMENTS:-"primary temperature"}
STEP=${1:-all}

if [[ $STEP == labels || $STEP == all ]]; then
  for c in $COHORTS; do
    cache=$(ls -d "${RUN[$c]}"/components/embedding_cache/cache/cecnn_*)
    [[ -f $OUT/$c/chunk_labels.parquet ]] || $PY $HERE/label_chunks.py --cohort "$c" --cache-dir "$cache" --out "$OUT/$c/chunk_labels.parquet"
  done
fi

if [[ $STEP == nuisances || $STEP == all ]]; then
  for c in $COHORTS; do mkdir -p "$OUT/$c/logs"; for k in 1 2 3 4 5; do for part in full inner1 inner2 inner3 inner4 inner5; do
    [[ -f $OUT/$c/nuisances/outer${k}_${part}.parquet ]] && continue
    pgrep -f -- "--outer $k --part $part --out-dir $OUT/$c/nuisances" > /dev/null && continue  # already running
    echo "$PY $HERE/fit_nuisances.py --run-dir ${RUN[$c]} --dataset ${DATA[$c]} --outer $k --part $part" \
         "--out-dir $OUT/$c/nuisances --workers 5 > $OUT/$c/logs/nuis_outer${k}_${part}.log 2>&1"
  done; done; done | xargs -P "$NUIS_JOBS" -I{} bash -c "{}"
fi

if [[ $STEP == queries || $STEP == all ]]; then
  # One process per cohort x outer fold x experiment runs all repeats (data loaded once).
  # Each job waits until its outer fold's six nuisance parts exist. QUERY_DEVICES is a
  # space-separated list assigned round-robin (e.g. "cuda:3 cuda:3 cuda:2").
  read -r -a devices <<< "${QUERY_DEVICES:-cpu}"
  i=0
  for c in $COHORTS; do mkdir -p "$OUT/$c/logs"; for k in 1 2 3 4 5; do for e in $EXPERIMENTS; do
    extra=""
    case $e in primary) arms=max,lme_0.05 ;; temperature) arms=lme_0.02,lme_0.10 ;;
      nolasso) arms=l0-max,l0-lme_0.05; extra="--lambda-fractions 0" ;;  # DINA with lambda = 0
      q0l0) arms=q0l0-max,q0l0-lme_0.05; extra="--epochs 0 --lambda-fractions 0" ;;  # unpenalized beta on frozen Q0
    esac
    todo=0; for s in $SEEDS; do [[ -f $OUT/$c/results_$e/${c}_outer${k}_seed${s}_summary.json ]] || todo=1; done
    (( todo )) || continue
    device=${devices[$(( i % ${#devices[@]} ))]}; i=$(( i + 1 ))
    echo "until [ \$(ls $OUT/$c/nuisances/outer${k}_*.parquet 2>/dev/null | wc -l) -ge 6 ]; do sleep 30; done; sleep 10;" \
         "$PY $HERE/run_query_ablation.py --cohort-name $c --run-dir ${RUN[$c]} --dataset ${DATA[$c]}" \
         "--nuisance-dir $OUT/$c/nuisances --outer $k --seed ${SEEDS// /,} --threads ${QUERY_THREADS:-4}" \
         "--device $device --arms $arms $extra --out-dir $OUT/$c/results_$e > $OUT/$c/logs/query_${e}_outer${k}.log 2>&1"
  done; done; done | xargs -P "$QUERY_JOBS" -I{} bash -c "{}"
fi

if [[ $STEP == evaluate || $STEP == all ]]; then
  for c in $COHORTS; do
    # RESULTS (e.g. "results_nolasso results_primary") picks directories in order; the first
    # directory supplies the shared init lists. EVAL_NAME names the output directory.
    dirs=(); for r in ${RESULTS:-$(cd "$OUT/$c" && ls -d results_*)}; do dirs+=("$OUT/$c/$r"); done
    $PY $HERE/evaluate.py --results-dir "${dirs[@]}" --out-dir "$OUT/$c/${EVAL_NAME:-evaluation}" \
      --labels "$c=$OUT/$c/chunk_labels.parquet" --sources "$c=${RUN[$c]},${DATA[$c]},$OUT/$c/nuisances"
  done
fi
