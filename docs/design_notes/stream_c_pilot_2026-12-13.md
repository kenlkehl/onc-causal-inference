# Stream C mixed-writer pilot, December 13, 2026

**The original pilot passed with 28 of 30 charts.** Both missing charts
exposed the same false positive in the contradiction checker. The estimated
base cost for 220,000 attempted charts is about **$5,700 for 54 days** on
two continuously allocated RTX PRO 6000 Spot VMs. I would budget **$6,500
to $7,500** and first confirm the repair rate and quality in a larger sample.
No production generation was started.

## What ran

The [Stream C recipe](stream_c_documentation.md) ran on two temporary
`g4-standard-48` Spot VMs in `profile-notes`, zone `us-west4-c`, each with one
RTX PRO 6000. vLLM 0.35.0 served the NVIDIA NVFP4 releases of
[Nemotron 3.5 Super VL 120B A12B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)
and [Gemma 4 31B IT](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4) in
text mode. Only synthetic training-bank requests went to these servers. Both
instances and their boot disks were deleted and their absence verified.
About 1.1 combined VM-hours including setup implies roughly $2.40 in compute
at the rate used below. Actual billing may differ.

The pilot used seed 20261227, 10 charts per question, 30 workers and five
charts per shard. One writer handled each patient including all repairs.
Gemma started while Nemotron compiled kernels. The mixed run reused the
completed responses. After excluding a Gemma connectivity check, the serving
counters matched the 1,590 requests in the note index exactly.

| Original run | Nemotron | Gemma |
|---|---:|---:|
| Charts retained / assigned | 14 / 14 | 14 / 16 |
| Notes retained / attempted | 673 / 673 | 624 / 656 |
| Notes needing another request | 48 (7.1%) | 167 (25.5%) |
| Additional repair and restart requests | 58 | 203 |
| Total requests | 731 | 859 |
| Prompt tokens | 1,528,224 | 1,614,810 |
| Completion tokens | 184,321 | 219,094 |
| Busy completion tokens/s per GPU | 413 | 394 |
| Completion tokens/s including the end of each queue | 182 | 260 |

The lung, myeloma and testicular cancer cohorts retained 10/10, 9/10 and
9/10 charts respectively. Two cohorts reached the 10% loss limit exactly.
The retained sample contains 1,297 notes and a median of 13,674 words per
chart. It includes 18 one-year, eight two-year and two five-year histories.
Each of the three writing styles occurred in one cohort. This design exercises
the pipeline but cannot separate style from disease or establish clinical
realism. No external EHR or held-out model evaluation was run.

## What failed

Both rejected Gemma charts had a social-work note that explicitly described a
transportation barrier and a goal of securing reliable transportation. The
checker interpreted that goal as evidence a ride was already available. This
can selectively exclude patients who face access barriers. A focused fix now
distinguishes goals and lack of transport from an assertion of availability.
Both original rejected **notes** passed an offline recheck. Rendering had
stopped at the failure, so the two incomplete charts remain excluded. The
original manifest and QC limit are unchanged.

### Follow-up on Gemma formatting

The parser reported 152 missing end markers on Gemma's first responses.
Inspection of the cached responses corrected that diagnosis. **150 had a
complete `<<<end>>>` immediately after sentence punctuation.** Some intermediate
section markers were joined to the preceding sentence too. Only two outputs
actually lacked the end marker. The server reported zero length-limit stops.

The parser now restores a line break before a complete marker that follows
sentence punctuation and ends a line. It requires the expected sections once
each in order, a real end marker and all the existing content checks. With
the original histories and transportation rules held fixed, replaying all
1,590 responses produced the following comparison.

| Gemma first responses | Original parser | Updated parser |
|---|---:|---:|
| Failed structure | 152 | 2 |
| Passed all checks | 489 / 656 (74.5%) | 636 / 656 (97.0%) |
| Required another request | 167 | 20 |

Three recovered responses failed other checks. No previously accepted
response failed under the new parser. Nemotron's first-pass count changed
from 625 to 626 of 673. The 147 recovered Gemma notes accounted for 152
subsequent requests, or 17.7% of the original 859 calls. This is a replay
estimate. Accepting a different first response can change the prompts for
later notes. The two models wrote different charts, so these results measure
the parser change within each writer. They cannot establish comparative
clinical quality. The production cost calculation below retains the original
measurements pending another live pilot.

The local pilot is under `artifacts/rich_records/mixed_pilot_2026-12-13`.
The manifest's record file hashes verified. The generator digest predates
the transport fix, so use a fresh output directory for a future run. To
inspect the original writer counts without reading the notes, run

```bash
python scripts/report_stream_c_pilot.py artifacts/rich_records/mixed_pilot_2026-12-13
```

## Production estimate

1. The [size map](../../example_configs/stream_c_220k.json) specifies 195,000
   training and 25,000 monitoring charts before QC. The seed 20261211 routing
   hash assigns 109,673 patients to Nemotron and 110,327 to Gemma. To project
   chart lengths, I sampled 2,400 plans across all 80 questions without
   contacting the writers. For each question of size N, I used Python
   `Random(8822)` in cohort order to sample `max(10, N // 100)` indices
   without replacement and weighted each by N divided by its sample size.
   This projects 9.94 million notes and 2.79 billion requested narrative words.
2. Dividing all completion tokens, including repairs, by requested narrative
   words for the distinct notes reached before any drop gives 0.891 tokens
   per requested word for Nemotron and 1.223 for Gemma. Applying those rates
   to 1.418 and 1.376 billion weighted words gives **1.26 and 1.68 billion
   completion tokens**. This budgets for finishing the planned notes. A
   second calculation based on notes instead of words gives 3.02 billion
   total completion tokens versus 2.95 billion by words.
3. I sampled the serving counters about every 12 seconds. Busy rates use
   intervals with at least ten active requests at both ends, covering 203
   seconds for Nemotron and 348 seconds for Gemma. Prompt processing and
   request turnaround are included. Dividing demand by these rates gives
   about 849 and 1,187 busy GPU-hours. A continuously running pair must also
   pay for idle time on the faster writer.
4. To estimate waiting time, I shuffled the weighted plans with seed 1921
   and simulated 48 patient workers on two writer queues. Each shard has
   50 patients. The runner submits two shards, then admits the next shard
   when the oldest finishes. Within each writer, active patients shared the
   following observed aggregate completion rates according to concurrency.
   The final bucket caps the assumed rate even with more than ten requests.

| Active requests | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nemotron tokens/s | 92 | 142 | 184 | 227 | 256 | 292 | 335 | 333 | 347 | 413 |
| Gemma tokens/s | 44 | 66 | 104 | 124 | 159 | 186 | 208 | 250 | 264 | 394 |

At the [Google Cloud Spot rate](https://cloud.google.com/spot-vms/pricing?hl=en)
for Las Vegas of $2.2051 per VM-hour at estimation time, 2,579 paired-run
VM-hours cost about **$5,700**. Counting work by note gives 51 days and
$5,400. Using each writer's end-to-end pilot rate, including the time spent
finishing a handful of long charts, gives a slower scenario of **80 days
and $8,500** for the pair. Spot availability, price,
recompilation after preemption, storage and network charges can change the
total. The planning range adds roughly 15–30% to the base. Costs can exceed it.
These estimates cover chart generation only. Embedding, PFN training and
evaluation have separate costs.

Before committing to the full run, repeat the pilot across more questions and
styles, using the intended production concurrency. Check retries, long-chart
retention and whether patients with access barriers are disproportionately
dropped. Review sampled notes for consistency with the simulated record.
The 30-chart pass alone gives little assurance that every one of 80 cohorts
will meet the loss limit.
