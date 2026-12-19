# Learning a patient representation directly from dated text

December 19, 2026 · [Training code](../scripts/estimator_lab/self_teach.py) · [Encoder](../oci/note_learning/neural.py) · [Patient reader](../oci/note_learning/reader.py)

The question is whether clinical information relevant to both treatment arms survives when an encoder has to discover what to record from the text itself. The comparison uses identical patient histories, assignments, factual outcomes and target populations for all readers. Each feature set goes into the [same frozen treatment estimator](../research_models/study_effects/README.md).

## What the network sees

Each observation consists of a note body and the number of days before the treatment decision. One input boundary tells the model that a new note has started. Another separates patients. It receives no column identifying document type, extracted number, statement, whitelist, clinical vocabulary, cancer family, treatment, patient label or outcome. The tokenizer learns 12,637 recurring byte sequences on the first 32 available histories from each auxiliary cohort. Its initial alphabet covers every byte. It can compose unfamiliar words without changing the vocabulary.

We use the same pretreatment input conditions as the [earlier study](pfn_estimator_note_reader_2026-12-18.md). The experimental dataset excludes the synthetic writer's fixed findings summary. The separate indirect-clue condition removes additional sentences specified in the [wording stress test](pfn_estimator_local_terms_2026-12-19.md). These interventions happen before the histories reach either reader. The input API used for new patients accepts complete text as supplied.

## What the encoder learns

For each training step, choose one auxiliary cohort, with probability proportional to the square root of its training size. Choose 64 distinct patients and randomly partition each patient's documents into two disjoint sets. Take eight notes per set, recycling notes inside their own set if necessary. Choose one 128-token window uniformly per note. Mask a four-token span, or the entire passage for a very short one. A three-layer transformer reads each window. Every hidden coordinate can learn to attend to different words. The network learns how to combine a note's content with its age, window position and length. A second attention operation pools observations into 128 patient coordinates. A final neural projection produces a second 128-dimensional representation. All three losses below train the same underlying encoder.

1. **Match the patient.** Among the other 64 views, identify the view from the same patient. Learn a temperature for cosine similarity and use the two directions of the matching problem. Because negatives come from the same cohort, recognizing the study alone gives no advantage.
2. **Predict withheld words.** For each subword observed in one side of the batch, predict which patients have it using only the opposite side. If a subword occurs in $m$ patients, use a uniform target over those patients and weight the loss by $\sqrt m$. Each patient contributes at most once per subword.
3. **Reconstruct a masked span.** Predict missing tokens from their local text and the representation of the other set of notes. This allows recurring information about a patient to assist local language modeling.

At prediction time the reader processes every window in each note, including the oldest documents. It divides the attention mass of each window by the number of windows in its note before combining the results. This gives each note the same initial weight, allowing content and time to determine how much the model attends to it. The patient representation is independent of the presence of other new patients. A missing history yields missing features. No clinical inference is justified when the relevant observations are absent.

## What the objective can miss

Let $U,V$ denote the two sampled parts of a patient record. In an idealized matching task with one positive sample and independent negatives from the same population, a classifier with unrestricted scores can use

$$
s(u,v)=\log p(v\mid u)-\log p(v)+c(u).
$$

To see this, condition on $u$ and a set of possible partners. The likelihood that position $j$ is the true partner is proportional to $p(v_j\mid u)\prod_{k\ne j}p(v_k)$. Dividing every term by $\prod_k p(v_k)$ gives a softmax of the displayed score. Here the network is restricted and batches are sampled without replacement. The identity explains the incentive, without implying our training attains it.

A distinctive medication list, demographic details, copied text or documentation habits could all help identify a partner. A finding documented once with no related information elsewhere can be invisible to the matching and cross-view losses. The model also needs to retain properties of the text that predict interactions among features. Perfectly recognizing patients leaves that question open.

## Development comparison

The [training split](../scripts/estimator_lab/history.py) excludes all members of the twelve disease families set aside for development and comparison. It contains 84,945 auxiliary histories from 21 cohorts. A subset of at least 8% of eligible patients in each cohort, or 64 patients when larger, is reserved for evaluation of the text objectives. The vocabulary can include strings from these patients. Their notes never update the network weights. Checkpoints are selected by total self-supervision loss within a run. Each fit uses the same dropout rate of .06 during training. Dropout is disabled for evaluation and inference.

Before examining treatment results, compare two four-cohort fits with identical initialization, patients, sampling and training budget of 3,200 steps. Weights for the three losses in order are $(1,.45,.15)$ and $(.10,4,.25)$. Absolute total losses are comparable only within a weighting scheme. The first fit emphasizes patient matching. The second emphasizes explaining the contents of the other notes. Include an untrained encoder as a control for random projections and differences in vocabulary. The two outputs are the attention-pooled features and their neural projection. Keep previously tested readers as paired references.

The [development study](../scripts/estimator_lab/neural_panel.py) has five treatment laws per population, three endpoints, 4,096 context patients and 512 new patients. Evaluate all methods using patient and mean effect errors, arm errors, within-arm calibration and the gain from personalization. Check false signals on studies with no effect. Supervised decoders for specific documented findings are evaluation diagnostics only. The six development cancers have influenced research decisions and have no role as confirmatory evidence. The frozen comparison committed at `cf0a805` is a separate experiment.

## First results

The two encoders trained on four cohorts used 3,631 patients for fitting and 368 disjoint patients for self-supervision checks. The selected checkpoints were both at step 3,200. Their patient matching accuracies were 77.8% and 77.7%. Random guessing among the 64 choices would achieve 1.56%. Matching success was a poor guide to the information relevant for treatment effects.

The first two development cohorts are breast and liver cancer. The table gives mean predictive R² for separate probes of documented disease-specific findings and shared fields. The final three columns give the estimated percentage reduction in centered effect error for a [hypothetical population linear readout](pfn_estimator_information_2026-12-19.md). The table uses the 128 coordinates before the final projection. All readers receive the same text after removal of the writer's summary.

| Reader | Disease findings | Shared fields | Binary | Continuous | RMST |
|---|---:|---:|---:|---:|---:|
| Random parameters | −.015 | .205 | 1.5% | 1.7% | 3.2% |
| Patient matching | −.010 | .299 | 2.9% | 2.7% | 5.0% |
| Reconstruction | −.005 | .348 | 3.2% | 2.4% | 5.0% |
| Reconstruction plus context updates | −.004 | .356 | 3.5% | 2.9% | 5.4% |
| Existing reader | .781 | .642 | 34.0% | 37.5% | 37.7% |

For context updates, start with the reconstruction encoder, initialize fresh training heads and take 700 steps on the same objectives within each study. Restrict this step to the 4,096 study patients, reserving 328 for validation. Neither clinical labels nor assignments enter this step. The updated model transfers very little additional disease-specific information. Using the projected features instead of the pooled features also failed to narrow the gap. These results concern a small model on a restricted set of pretraining cohorts. The supervised probes and population calculations are evaluation tools only.

Two follow-ups use [whole-history unsupervised learning](pfn_estimator_context_reader_2026-12-19.md) and [training across factual endpoints](pfn_estimator_trial_reader_2026-12-19.md).

## Reproduction

Use the local synthetic data layout in [the training recipe](pfn_estimator_rebuild_2026-12-19.md) and a new output directory. Set `DESIGN` to the per-cohort writer-instruction directory for the indirect condition only. Preprocessing requires the `tokenizers` package. The CUDA training example uses BF16 on a single GPU and leaves the inference weights in FP32. No external text model is called.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python -m scripts.estimator_lab.raw_histories --learn
python -m scripts.estimator_lab.raw_histories
python -m scripts.estimator_lab.raw_histories --group develop
python -m scripts.estimator_lab.raw_histories --group indirect --design "$DESIGN"
args=(--steps 3200 --interval 400 --validation 8 --validate-start --subset bile_duct_q01 bile_duct_q03 bile_duct_q04 colon_q01)
python -m scripts.estimator_lab.self_teach lab/neural/few "${args[@]}"
python -m scripts.estimator_lab.self_teach lab/neural/reconstruct "${args[@]}" --matching .1 --terms 4 --language .25
for i in 0 1; do
  loc=lab/neural/adapted/develop$i
  python -m scripts.estimator_lab.self_teach "$loc" --steps 700 --warmup 90 --interval 175 \
    --lr .00045 --validation 5 --validate-start --group develop --adapt "$i" \
    --parent lab/neural/reconstruct/best.pt --matching .10 --language .25 --terms 4
  python -m scripts.estimator_lab.neural_read "$loc/best.pt" lab/neural/adapted/values "$i" \
    --groups develop --bf16 --notes
done
for run in few reconstruct random; do
  conf=()
  net=$run
  if [[ "$run" == random ]]; then net=few; conf=(--random 4917); fi
  python -m scripts.estimator_lab.neural_read lab/neural/$net/best.pt lab/neural/$run/values {0..5} --bf16 --notes "${conf[@]}"
  python -m scripts.estimator_lab.neural_panel lab/neural/$run/values lab/neural/$run/scores {0..5} --reference
  python -m scripts.estimator_lab.neural_panel lab/neural/$run/values lab/neural/$run/scores {0..5} --reference --report lab/neural/$run/report
done
python -m scripts.estimator_lab.neural_information lab/neural/pilot_info 0 1 \
    --models few reconstruct random --groups develop
python -m scripts.estimator_lab.neural_information lab/neural/adapt_info 0 1 \
    --models adapted --groups develop
~~~
