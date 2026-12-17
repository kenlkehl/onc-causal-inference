# Stream C source charts and record availability

This addendum separates clinical simulation, what a practice documents, and what a
researcher can retrieve. The [reference record targets](record_realism_targets_2026-12-11.md)
describe the one-year clinical reference. The
[held-out benchmark](heldout_benchmark_spec_2026-12-09.md) defines the independently
sampled history, note feeds and writing styles used in evaluation. The Stream C
recipe below governs training. The two simulators retain their independent
code, prompts, contexts and model families. The source schema, pre-index cut,
consistency checks and per-cohort 10% maximum QC loss remain in force. The reference
note counts and word distributions are descriptive diagnostics for this variant.
A sparse exported view is allowed to have no notes at all.

## Cohorts

[The production size map](../../example_configs/stream_c_220k.json) covers all 80
training-bank questions across 17 cancers. Large cohorts are distributed over distinct
cancers. The nine default monitoring questions have their own size allocation.

| Patients per question | Training questions | Monitoring questions |
|---:|---:|---:|
| 500 | 36 | 4 |
| 1,500 | 18 | 2 |
| 5,000 | 10 | 2 |
| 10,000 | 5 | 1 |
| 25,000 | 2 | 0 |
| **Patients before QC** | **195,000** | **25,000** |

Even at the QC limit each 25,000-patient question and the pooled monitor can hold
20,000 context and 128 query patients. Only two training questions support that
size alone. For each study the trainer draws a context size on a log scale,
then chooses a question (32.5%), a cancer (32.5%) or the entire split (35%).
Only pools large enough for both context and queries qualify. Smaller eligible
pools receive weight proportional to the inverse square root of size, capped
at four times the weight of the largest eligible pool. If no pool qualifies
in the chosen category, the study uses the split.

Split studies allocate equal numbers to each question, distribute remainders
randomly and reallocate any shortfall to questions with spare capacity.
A final shuffle mixes questions before separating context and query patients.
These sampling probabilities are design choices for training.

### How often a chart is seen

The sampler draws without replacement within a study and splits that draw
into context and query patients. Later studies can draw the same baseline
chart again. Each study draws a mechanism and assigns its own treatments
and outcomes. Note thinning and record capture can also change the visible
history. An individual chart can therefore have several study-specific
labels over the course of training.

With the round-one mixed-writer cache and the default seed, the
`MultimodalTabularPFN` schedule requests 3,250 Stream C studies. The
194,887 training charts appear about 66 times each on average, with a
median of 54 and a 5th to 95th percentile range of 34 to 140. These
counts include both roles. The number of patient appearances overstates
the number of independent patient histories.

In a replay of the sampling plan with the round-one library, 364,626 of
372,039 queries (98.0%) involved a chart used as context in an earlier
optimizer step. Of these 372,039 queries, 218,065 (58.6%) had been queries
before. Only 37 repeated both FP32 oracle arm means for the same chart
and endpoint exactly. The replay measures opportunities for reuse before
optimization.

The previous study's treatment benefit ranking also carried little signal.
For each chart queried again under the same endpoint, compare its current
oracle treatment-effect rank with its most recent one from an earlier
step. Use standardized midranks within each study's query set. Exclude
pairs if either study's treatment-effect SD is at most a millionth of the
largest absolute arm mean in that set. The pooled correlations were 0.004
for binary (33,018 pairs), −0.012 for continuous (4,918) and −0.001 for
RMST (7,773). These descriptive correlations test a simple lookup strategy.
They cannot measure how well a trained model recognizes baseline facts.

The monitor holds out nine entire questions. No patient identifiers or
complete sequences of cached note chunks matched across the training and
monitor splits of this cache. The monitor still shares writers and
templates with training. Its vocabulary shortlist uses unlabeled text
across its split, which includes query charts. The subsequent frequency
filter, IDF and correlation pruning use the context. Live prediction fits
the vocabulary from context alone. Use the independent held-out cohorts
to assess transfer to a different documentation process.

Repetition can reward recognizing a chart or a writer's phrasing. Evaluate
on separate patients and cohorts. To isolate the contribution of chart
familiarity, compare performance on previously seen and new charts with
the same mechanism, cohort size and writer distribution. Then vary the
writer while holding the clinical facts fixed. Group uncertainty estimates
by source cohort when comparing repeated draws.

## Rendering

The [December 13 pilot report](stream_c_pilot_2026-12-13.md) records the original
30-chart run, QC findings and the estimate for 220,000 attempted charts.

Run the two NVIDIA NVFP4 endpoints in text-only mode. Each URL must include /v1.
[The startup script](../../scripts/stream_c_spot_startup.sh) is for single-GPU G4
VMs named stream-c-nemotron and stream-c-gemma on the Ubuntu 24.04 CUDA 12.9 DLVM.
It binds vLLM to loopback. Forward ports over SSH and keep the writer ports private.

```bash
export NEMOTRON_URL=http://127.0.0.1:18731/v1
export GEMMA_URL=http://127.0.0.1:18732/v1
scripts/generate_stream_c.sh pilot
python scripts/report_stream_c_pilot.py artifacts/rich_records/mixed_pilot
# After checking the pilot and allocating production capacity
scripts/generate_stream_c.sh production
```

The pilot uses a separate seed, three questions and 40 patients per question by
default. PILOT_N, WORKERS, OUTPUT, PYTHON and GEMMA_SHARE can be overridden.
The writer settings and model names, all cohort sizes and the source code digest
are part of the run identity. Use the same arguments and output directory to
resume. If a Spot VM is reclaimed, bring up the same model on a replacement,
restore the tunnel and resume. The number of replicas may change. Each completed
shard is verified independently. The cache stores individual responses by model,
settings and request. A partial last line after preemption cannot corrupt the next
response. Never point two concurrent
generation jobs at the same output.

The pilot report counts distinct notes sent to each writer, retries and restarts,
charts retained, and final QC failures by check. The `by_source` section groups
patients by writer, history, style and their combinations. Mean repair counts
and completion tokens include attempts on dropped charts. Token means are null
where the API or a historical cache omitted usage. The report reads the note
index, QC log and completion markers. It can also summarize a failed run or completed shards
of a partial run. A failed cohort blocks the corpus manifest even if the overall
drop rate across cohorts is low.

* The default 50/50 mixture hashes patient ID and run seed. All of a patient's
  notes and repairs stay on one writer. The models are
  `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` and
  `nvidia/Gemma-4-31B-IT-NVFP4`. A serving failure never changes the writer.
  The held-out generator refuses both families.
* The production recipe uses temperature 1.0 and top-p 0.95 for both models.
  [Gemma 4](https://huggingface.co/google/gemma-4-31B-it#sampling-parameters)
  uses top-k 64. [Nemotron 3.5](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)
  uses unrestricted top-k and min-p 0 for text. Reasoning is disabled.
  Check `writer_settings` in `run.json` for the resolved values. A change in
  sampling requires a new output directory. Each response cache key includes
  the individual writer and its complete request, so unchanged requests can
  be replayed. See the [B200 handoff plan](stream_c_b200_handoff.md) for how
  the two writers share the eight GPUs.
* With `--vary-documentation`, 70%, 25% and 5% of patients in expectation have
  one, two and five years of simulated source history. Longer histories extend
  background care before the diagnosis. They do not establish five years of
  active cancer care. Emergency visits have a separate cap of nine per year
  counting back from the index. Older years have sparser routine care and
  stable baseline creatinine drift. Burst measures, discharge recency and PRO
  completion use the final 365 days. Each consecutive group of 30 patients
  contains three practices of ten, with the three styles assigned in seeded
  order. Concise, standard and narrative styles vary clinician prompts,
  requested narrative lengths and the fraction of lab results imported as tables.
  No style instruction overrides a clinical fact.
* Shard completion files record the writer, history days and style by patient in
  `summary.source`. The manifest reports planned and retained counts for each
  under `measurement.source_counts`. Check for differential attrition and inspect
  both writers before scaling. Only synthetic chart content enters generation.
  Writer IDs and latent patient state never become PFN inputs.

## Eight-GPU B200 generation

The [A4 Spot launcher](../../scripts/stream_c_b200_spot.py) defaults to a
read-only inventory and command preview. On December 13 the `profile-notes`
project listed nine US zones for `a4-highgpu-8g` and a regional preemptible
B200 quota of 128. Actual free capacity can be lower.

```bash
python scripts/stream_c_b200_spot.py
```

Adding `--launch` requests **one paid Spot VM**. The defaults are 12 passes
through the US zone list and a 60-minute VM lifetime including startup.
Use `--zones us-west2-c us-central1-b us-east1-d` to restrict or prioritize
locations, `--sweeps` to limit passes and `--minutes` for the runtime limit.
Each request completes before the next one starts. After a pass with no
capacity, the launcher waits with increasing backoff and jitter and rotates
the first zone. It stops on success, a pre-existing VM, quota or permission
errors, and ambiguous failures. After an interruption check for the VM
before restarting. Run only one launcher for this project at a time.

The VM uses the default VPC, one gVNIC, a CUDA Ubuntu Advanced Compute Image
and a disposable Hyperdisk. The eight writers run independently within one
host. The startup script downloads each model once, then starts a separate
systemd service per GPU with automatic restart on failure. This configuration assumes the single network interface is sufficient
in the target project. No multi-host networking or firewall rules are created.
See [Google's A4 provisioning guide](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-a3u-a4).
The launcher prints an SSH forwarding command and an early deletion command.
Forward the ports, check `/var/log/stream-c.log` and the per-GPU logs
`/var/log/stream-c-gpu-N.log` on the VM, and verify all eight local endpoints
before starting any generation.

```bash
for port in {18800..18807}; do curl -fsS "http://127.0.0.1:$port/v1/models" || break; done
```

The first four ports serve Nemotron and the last four serve Gemma. Set
`STREAM_C_B200=1` for both pilot and production. Keep the output on durable
storage outside the VM. On a replacement VM, restore the tunnel and rerun
the same command from the pinned checkout with the same output directory.

```bash
STREAM_C_B200=1 PILOT_N=100 OUTPUT=artifacts/rich_records/a4_pilot scripts/generate_stream_c.sh pilot
python scripts/report_stream_c_pilot.py artifacts/rich_records/a4_pilot
# After pilot review, with sufficient VM lifetime for production
STREAM_C_B200=1 scripts/generate_stream_c.sh production
```

### Concurrency and monitoring

| Setting | Eight B200s | Two single-GPU G4 writers |
| --- | ---: | ---: |
| Client processes | 4 | 1 |
| Patient workers across all processes and both writers | 1,536 | 48 |
| Maximum concurrent sequences per vLLM replica | 256 | 32 |
| Maximum context per request | 16,384 | 16,384 |
| GPU memory utilization target | 0.93 | 0.93 |

The [client launcher](../../scripts/generate_stream_c.sh) splits `WORKERS`
across `STREAM_C_PROCESSES`. The corresponding CLI flags are `--workers`
and `--processes`. For example, `STREAM_C_B200=1 WORKERS=512 STREAM_C_PROCESSES=1`
selects one process with 512 workers. The
[VM startup script](../../scripts/stream_c_spot_startup.sh) sets
`--max-num-seqs` when it starts each server. Changing this limit requires
restarting the services. Each worker renders one patient's notes in order.
One coordinator verifies prior shards and writes the final manifest. It
starts four Python processes so that chart composition and QC can use
multiple CPU cores. Each process claims whole shards as patients finish.
Only the owner writes a shard's cache, results and completion marker.
With 384 workers per process and 50 patients per shard, each process
refills below 480 outstanding patients and caps open shards at 64.
To change concurrency on resume, use the same pinned generator and output
directory. Run only one coordinator for that directory.

The patient ID and seed select the writer model for the entire chart. For
each uncached note or repair, the four client processes share a count of
outstanding HTTP requests per replica. The client reserves the least busy
replica of the selected model and rotates ties. The count includes requests
waiting for a response and excludes traffic from other clients. A retry
tries a different replica when available. After a connection error, HTTP
429 or server error, the client favors other replicas for five seconds.
Replica selection leaves the prompt, seed, sampling settings and cache key
unchanged. The model ID and root must match on all replicas of a writer.

The [response cache](../../synthetic_data/rich_records/writer.py) stores one
append-only JSONL file per shard. On opening a shard, the worker lists the
cache root once to find two-digit hexadecimal directories containing
individual responses. It checks those directories only for matching key
prefixes. A shard-only run avoids a network filesystem lookup for every
new prompt. Responses written to the individual layout by another process
in a new prefix directory become discoverable when the next shard opens.

Once all replicas are warm and uncached requests are flowing, run this
read-only check on the client host with the same SSH tunnels open.

```bash
python scripts/report_stream_c_b200.py --seconds 300
```

The report sums request and completion token rates over each model's four
replicas. Running and waiting counts are per GPU. `peak_running_per_gpu`
is the highest observed count on any replica. `queued_sample_percent`
is the percentage of replica observations with at least one request waiting.
The `replicas` list shows mean running and waiting requests and peak KV use
for each GPU. Compare the queues within each model before raising concurrency.
KV cache usage measures the fraction of reserved cache in use. Check peaks and preemptions alongside
throughput. Compare several full shards on similar cohorts, including QC
retention and retries. A small pilot can finish before all workers have
work. Reduce `WORKERS` if queues grow without gains or cache pressure causes
preemptions. The default client and server limits apply to synthetic chart
generation only.

### B200 throughput reference

On December 14, 2026, four client processes rendered glioma charts on one
eight-B200 VM, with four replicas per writer and a fixed replica per patient
for this concurrency experiment. Each row covers two minutes
of live generation sampled every five seconds. All windows used the same
sampling settings and shard cache optimization. Rates are totals for the
node. Peaks are the highest KV use observed on any replica of each writer.

| Total workers | Sequences per GPU | Requests/s | Completion tokens/s | Peak Nemotron KV | Peak Gemma KV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 960 | 128 | 125.5 | 30,948 | 27.5% | 47.8% |
| 1,536 | 128 | 124.2 | 31,530 | 27.5% | 47.9% |
| **1,536** | **256** | **132.4** | **32,406** | **43.2%** | **80.7%** |
| 1,792 | 256 | 135.2 | 32,906 | 49.2% | 94.4% |

At 1,536 workers and a ceiling of 128, an average of 57 Nemotron and
66 Gemma requests waited per replica. At 256, the queues cleared and
active requests averaged 182 and 194 per replica respectively. The extra
256 workers in the last trial yielded 1.5% more completion tokens per second
and left little room in Gemma's cache for longer prompts. The launcher
uses 1,536 workers. No KV preemptions occurred in these windows.

These short windows cover different patients. They exclude initialization,
cache replay and the service restart. A later sample at 1,536 workers
reached 96.5% KV use on one Gemma replica as the mix of charts changed.
Measure retained charts per hour over
a longer window for budgeting. If all replicas suddenly have few active
requests, check client CPU and shared filesystem waits before raising
server limits. Startup checks, replay, or a slow shared mount can leave
the GPUs waiting for requests.

During liver chart generation on the same node, we compared routing policies
with 1,536 workers and 256 sequences per GPU. Each row covers about two minutes
at full load. The four values are averages for Gemma GPUs 4 through 7 in order.

| Replica selection | Running per GPU | Waiting per GPU | Peak Gemma KV | Node completion tokens/s |
| --- | --- | --- | ---: | ---: |
| Fixed per patient | 92, 255, 255, 78 | 0, 222, 164, 0 | 96.9% | 28,148 |
| Fewest outstanding requests | 245, 246, 246, 245 | 0, 0, 0, 0 | 93.5% | 29,051 |

Both windows had zero KV preemptions. The patient mix differed between windows,
so the rates describe observed throughput. The client restart and replay of
156 partial shards took about 17 minutes to return to full load on this mount.

At the [Iowa Spot price](https://cloud.google.com/spot-vms/pricing?hl=en)
of $43.5968 per VM-hour, matching the original $5,687 G4 projection requires
about 1,687 attempted charts per billed hour across all eight GPUs. Compare
the same patient mix and QC version on both machine types. Measure cost per
retained chart as well as completion tokens per dollar, including model
startup, interruptions, retries and idle time. The original G4 pilot predates
the Gemma parser correction, so it gives a provisional threshold.

## Building the Stream C cache

A single cache supplies binary, continuous and restricted mean survival time
studies. The encoder consumes baseline records and documented variables only.
The training sampler supplies the outcomes. The cache keeps the train and
monitor cohorts separate, including their lexical vocabularies. Each split
shortlists 50,000 candidate terms from all its charts under the default
recipe. Thus the internal monitor's shortlist reflects the text of query
patients too. Within a study the frequency filters, inverse document weights
and correlation screen use context alone. Standalone prediction and held-out
scoring build the vocabulary from the study context itself.

The CPU pass is optional. It can run ahead of the GPU encoder and resume
individual counts in the adjacent `.counts` directory.

```bash
python -m oci.longitudinal.rich_cache_vocab \
  --corpus artifacts/rich_records/mixed_production \
  --output artifacts/mixed_vocabulary.json --workers 5
python -m oci.longitudinal.rich_cache prepare \
  --corpus artifacts/rich_records/mixed_production \
  --output-dir artifacts/rich_records_cache_mixed_rmst \
  --vocabulary-file artifacts/mixed_vocabulary.json \
  --feature-preset multimodal_presence --batch-patients 24 --device cuda --resume
python -m oci.longitudinal.rich_cache report \
  --cache-dir artifacts/rich_records_cache_mixed_rmst
```

For a single pass through the commands without the CPU preparation step,
omit `--vocabulary-file`. For faster reads from a shared drive,
`--staged-corpus DIR` can point to a local copy containing only the manifest
and each cohort's `records/` and `documented/` shards. The builder verifies
their hashes against the original manifest.

Run a single encoder per output directory. If it stops, repeat the same
`prepare` command. The builder resumes after the last completed cohort and
discards partial rows from the interrupted cohort. It checks the source,
encoder, feature settings, vocabulary, batch size and split before appending.
Only a completed cache that meets the note retention threshold has a root
`manifest.json`. A completed cache is read-only to the builder.

## Training

The reference chart's documented values determine treatment assignment and the
two potential outcome means. The multi-outcome preset gives each of four views
equal probability. A study can show notes alone, notes and longitudinal events,
notes and a table of extracted variables, or all three together. Two mutually
exclusive experiments vary what the model sees.

* In 35% of studies the trainer thins notes before assigning the causal program.
  It excludes columns computed from note cadence and cross-modal counts.
* In 15% of studies within each of the notes-only, longitudinal and combined
  longitudinal-plus-table views, the trainer simulates partial capture after
  assigning the causal program. A separate random stream preserves the patients,
  treatment, event law and query targets. Censoring that depends on observed
  covariates can change with the visible note count. The full-chart effect can
  be unidentifiable from the retained evidence. These studies train the encoder
  with the tabular head frozen. The notes-plus-table view without longitudinal
  events and the reference monitor omit this capture experiment.

With training workers enabled, one background thread decodes the next study,
filters feeds and computes structured summaries. GPU projection runs in the
training process on the calling thread. This bounds queued output at one
additional study per rank.

The four equally likely practice profiles are referral, ambulatory, limited feeds
and fragmented care. A study shares its history ceiling, note types and feed
availability. Patients vary around that policy. Fragmented care draws a new
subset of drivers from access, functional status, frailty, emergency use and
age, with variable directions and strengths. Ambulatory records omit acute
encounters and linked laboratory and vital-sign days. Lab panels from a single
day stay together.

Every text channel uses the retained notes. The summaries, presence features,
inter-event gaps and temporal inputs use only the visible events.

For a practice with partial capture, the combined view builds its table from
the same retained events and note metadata for both context and query patients.
Counts describe the visible record. A patient with no visible PRO forms has a
count of zero and a missing fatigue score. A new laboratory result supersedes
an older one only when the practice received it. A diagnosis code can document
a condition, while an absent code leaves that condition unknown. Fields such
as ECOG, medication count, disease-specific indicators and telephone triage
reason cannot be recovered from these cached events and note types. The
trainer masks those fields. It encodes a recorded diagnosis as a positive
presence indicator. A zero means that the chart contains no matching code.

The documented table defines neutral changes and slopes for sparse windows.
Those defaults apply when a practice receives the feed. A missing feed leaves
its measurements unavailable. A completion rate requires an encounter history
and a PRO feed. Role hints require variation in values or their availability
among context patients both before and after random masking. The sampler
leaves constant columns alone. These transformations take place when sampling
a study, so the source charts and embedding cache remain reusable.

Study-level metrics record how often capture varied, the fraction of single-cohort studies,
the fraction whose program used a disease slot in any role, the proportion of
notes retained and the proportion of patients with no notes. A slot used by a
program may be prognostic or affect treatment alone.

## Paired validation

After training, run the separate methods file against an existing validation
export. This does not regenerate records, change the official benchmark, read
sealed test results or consume another test evaluation.

```bash
python -m oci.evaluation.sealed run --tier validation --run-kind documentation_shift_v1 \
  --methods benchmarks/documentation_shift_validation.json
```

All four methods use the same final multimodal checkpoint, context labels, patient
order and queries. Each has an isolated feature cache. The reference passes the
original inputs. The remaining methods apply deterministic export rules that
training does not use. Only the reference retains any supplemental scalar
table and its role hints. Those values lack event-level timestamps and
provenance. Each other view uses the events and text that survive its
projection. When a scalar table is present, the comparison therefore also
measures loss of that information.

| View | Intervention |
|---|---|
| delayed_export | Remove the last 21 days of notes, 45 days of encounters and seven days of other feeds. |
| referral_packet | Keep the last three oncology or diagnostic notes and all events on the latest available day for each lab, vital and PRO feed. Exclude encounters. |
| incomplete_documentation | Remove sentences about functional status, falls, finances, transportation and insurance. A later progress note may repeat an earlier documented score. Omit structured days −120 through −31. |

A retained note can summarize events outside the export window. Losing a lab feed
does not erase values in narrative text. The text intervention removes matching
sentences and may leave indirect evidence. An unchanged prediction after masking
does not establish that the underlying clinical variable is irrelevant.

Report paired changes in CATE RMSE against the reference (P2), calibration and
within-study ranking by modality and context size. Keep the benchmark's secondary
missingness, hidden-confounder and overlap scenarios separate. Compare the same
views on a new mechanism or disease distribution only under the applicable
sealed protocol. The full-information risks remain the comparison target.
Removing a modifier loses information, and removing a confounder can defeat
identification. A deterioration can include irreducible uncertainty and bias as
well as model error. This test does not estimate the optimal effect conditional
on the reduced chart. External EHR validation remains a separate experiment.
