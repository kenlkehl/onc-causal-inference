# Note-writer servers

This page records the LLM servers that write synthetic clinical notes for the
foundation-model work, how each model behaves behind its chat template, and the
settings and costs measured on them. Servers move and models get swapped, so
check a server before a long run:

```bash
curl -s http://HOST:PORT/version                      # vLLM version
curl -s http://HOST:PORT/v1/models                    # served model ID, root, max_model_len
curl -s http://HOST:PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)\{'   # current load
```

The servers below are on the institution's private network. They are not
reachable from outside it.

## Which writer writes what

The held-out (evaluation) notes and the training notes come from different model
families, so a model is never evaluated on notes written by the family that
wrote its training notes. Each generator enforces this with a guard on the
served model's name, its `root`, and every response's `model`:

| Role | Generator | Guard |
|---|---|---|
| Held-out notes: pilot, `validation`, `test_iid`, `test_shift` | `python -m heldout_bench.cli generate` | `heldout_bench/writer_guard.py`: accepts Inkling and Claude; refuses Nemotron, Gemma, gpt-oss, Qwen, QwQ; other families only with `--allow-other-writer` |
| Training notes: the `rich_records_v1` corpus behind Stream C | `python -m synthetic_data.cli rich-records generate` | `synthetic_data/rich_records/writer.py`: accepts gpt-oss, Nemotron, Gemma and Qwen. See the [mixed-writer recipe](design_notes/stream_c_documentation.md) |

## Servers (checked 2026-12-12)

| Role | Base URL | Served model ID | vLLM | Context | Load |
|---|---|---|---|---|---|
| Held-out writer | `http://172.24.216.113:8001/v1` | `thinkingmachines/Inkling-2-Mini` | 0.35.0 | 1,048,576 | Idle outside our runs; down since 2026-12-13 |
| Held-out writer (GCP, from 2026-12-13) | `http://127.0.0.1:18001/v1`, an SSH tunnel to the VM below | `thinkingmachines/Inkling-2-Mini` | 0.35.0, patched | 131,072 | Ours only |
| Training writer | `http://sn4622130540:8000/v1` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 0.33.0 | 250,000 | Shared: about 900 other requests were running on 2026-12-12 |
| Design bank (November 2026) | `http://172.24.216.113:8002/v1` | `RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8` | | | Not responding on 2026-12-12 |

`synthetic_data/paraphrase_bank.py` and `scripts/generate_llm_eval_cohorts.py`
default to the training writer's URL; `synthetic_data/nemotron_bank.py` defaults
to the design-bank URL.

## Inkling 2 Mini (held-out writer)

**Chat template.** Read the template the server actually applies from its
`/tokenize` endpoint, not from a local GGUF conversion of the model, which may
carry a different template:

```bash
curl -s http://172.24.216.113:8001/tokenize -H 'Content-Type: application/json' -d '{
  "model": "thinkingmachines/Inkling-2-Mini", "return_token_strs": true,
  "add_generation_prompt": true, "reasoning_effort": "none",
  "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]}'
```

The template renders each message as `<|message_ROLE|><|content_text|>…<|end_message|>`
and inserts a second system message, `Thinking effort level: X`, from the
request's `reasoning_effort`: 0.9 by default and 0 for `"none"`. The model
starts its turn with `<|message_model|><|content_thinking|>`, reasons, and then
writes its visible answer after `<|content_text|>`. The server returns only the
visible answer, but the reasoning counts toward `completion_tokens` and
`max_tokens`.

**Reasoning cost.** Effort level 0 does not stop the reasoning. In the
2026-12-12 pilot (`--request-extra '{"reasoning_effort":"none"}'`), about 77%
of completion tokens were hidden reasoning: a median of about 940 per request,
against about 270 visible tokens. 4.6% of requests reached the 4,096-token cap.

**Skipping the reasoning.** `generate --skip-reasoning` ends every request with
an empty assistant message and sets `continue_final_message: true` and
`add_generation_prompt: false`. vLLM then ends the prompt at
`<|message_model|><|content_text|>`, the opening of the visible answer, so the
model writes no reasoning. The option is part of the request cache key and the
corpus manifest's writer identity. The writer check probes the server once and
refuses it if the probe reply reasons. The model can still open a thinking
block after its visible answer has begun (once in about 2,500 requests on the
GCP server below; never in about 21,000 on the old server); vLLM's `inkling`
reasoning parser returns that block apart from the answer, and the client keeps
the visible answer for QC, drops the block, and counts it (`reasoning_dropped`
in the corpus summary and `report`). If the visible answer contains reasoning
markers or the server returns only reasoning, the renderer discards the
response before caching, counts it under `reasoning_rejected` and restarts
that note with a fresh seed. This uses the existing `--max-restarts` budget.
The startup probe and model identity checks still stop the run on failure.
Without the clinical facts that
`heldout_bench` prompts supply, the model sometimes declines to write a note
when its reasoning is skipped.

**GCP server.** VM `inkling-writer-rtxpro6000` in project `profile-notes`,
zone `us-west4-a`: a spot `g4-standard-48` (one RTX PRO 6000 Blackwell, 96 GB;
the project has no on-demand quota for this GPU, and the us-central1 and
us-east zones were out of spot capacity on 2026-12-13), image
`common-cu129-ubuntu-2404-nvidia-580`, termination action STOP, about $1.70 per
hour. vLLM 0.35.0 in `~/vllm-env` (`~/serve.sh`, log `~/vllm.log`) listens on
the VM's `127.0.0.1:8000` only; `gcloud compute ssh inkling-writer-rtxpro6000
--zone us-west4-a --project profile-notes -- -N -L 18001:127.0.0.1:8000` makes
it `http://127.0.0.1:18001/v1` here, and no firewall port is opened. It serves
with the vLLM recipe's DSpark speculative decoding:

```bash
vllm serve thinkingmachines/Inkling-2-Mini --host 127.0.0.1 --port 8000 \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --max-model-len 131072 --gpu-memory-utilization 0.92 --max-num-seqs 256 \
  --limit-mm-per-prompt '{"image":0,"video":0}'
```

Three things the RTX PRO 6000 (SM120) needs: `python3.12-dev` (Triton compiles
a helper against `Python.h`); text-only serving (the vision encoder's
flash-attention PTX needs a newer driver than 580, and the writer sends text
only); and a patch to vLLM's `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py`
(`~/patch_expert_plan.py` on the VM, the original kept as `.py.orig`). On SM12x
the expert GEMMs are Triton kernels that take the expert plan's tile bound
`max_ctas` as a compile-time constant, and the bound changes with every batch's
token count, so the server compiled kernels at almost every step: about 200
completion tokens/s with the GPU idle. The patch rounds the bound, an upper
bound on the tiles launched, up to a power of two, so each kernel compiles once
per bucket; the extra tiles exit at once. With it the server delivered about
3,000 completion tokens/s at 56 running requests, the GPU at 99%. Reapply the
patch after reinstalling vLLM.

**Production settings (held-out arms).** Serve with speculative decoding on,
and render with

```bash
--temperature 1.0 --top-p 1.0 --skip-reasoning --max-restarts 6 \
  --request-extra '{"reasoning_effort":"none"}' --max-tokens 4096 --workers 256 \
  --narrative-length-scale-type admission=1.45 --narrative-length-scale-type consult=3.0 \
  --narrative-length-scale-type discharge=1.25 --narrative-length-scale-type ed=1.3 \
  --narrative-length-scale-type inpatient_progress=1.2 --narrative-length-scale-type imaging=1.2 \
  --narrative-length-scale-type interval_imaging=1.2 --narrative-length-scale-type nursing=1.2 \
  --narrative-length-scale-type pathology=1.3 --narrative-length-scale-type portal=0.75 \
  --narrative-length-scale-type primary_care=0.95 --narrative-length-scale-type progress=1.15 \
  --narrative-length-scale-type telephone=0.75
```

These are the lengths pilot's settings with two changes made after it, consult
3.0 (from 2.2, because consultations were still short) and 6 restarts (from 4,
because 3 of 27 long records were dropped), both measured by the check pilot
(last row below). Every arm uses the same settings; corpus.json records them
under `render_settings`.

**Block scheduling.** The [held-out renderer](../heldout_bench/render.py)
starts the charts with the most requested narrative words first in each
block of up to 1,100 patients. The estimate includes the note-type length
scales and excludes copied and imported text. Each worker writes one
patient's notes in sequence, including any repairs. Starting long charts
early leaves shorter charts to fill free slots near the end of a block.
Progress counts finished patients. The renderer preserves each patient's
seed and restores the original row order before QC summaries and sampling.
Every block must finish before the generator decides how many more patients
to draw.

**Measured.** Pilot arm (2 CLL corpora), all with
`--request-extra '{"reasoning_effort":"none"}' --max-tokens 4096`; the first
three rows on 2026-12-12 with speculative decoding on, the fourth on 2026-12-13
with it off, and the last on the GCP server:

| Setting | Rendered / kept (drop) | Requests per rendered patient | Completion tokens per rendered patient | First-attempt fact pass | Truncated | Patients per hour |
|---|---|---|---|---|---|---|
| Effort 0, 32 workers (`artifacts/heldout_2026-12-09/pilot`) | 145 / 139 (4.1%) | 50 | ~79,000 | 0.88–0.89 | 337 | 88–98 |
| `--skip-reasoning`, 64 workers, 2 restarts (`artifacts/heldout_pilots_2026-12-12/inkling_skip_reasoning`) | 156 / 140 (10.3%; one corpus 12.3%, over the 10% limit) | 46 | ~15,200 | 0.98–0.99 | 62 | 427–442 |
| `--skip-reasoning --max-restarts 4` (`…/inkling_skip_reasoning_restarts4`, replayed through the 2-restart run's request cache) | 144 / 140 (2.8%) | 49 | ~16,100 | 0.98–0.99 | 59 | not comparable (cache hits) |
| `--skip-reasoning --max-restarts 4`, 64 workers, the length scales below (`artifacts/heldout_pilots_2026-12-13/inkling_skip_reasoning_lengths`) | 143 / 137 (4.2%; 1.4% and 6.9%) | 50 | ~17,550 (~18,300 per kept patient) | 0.98 | 78 | 194–236 |
| Pilot (consult 3.0, 6 restarts), 64 workers, GCP server (`artifacts/heldout_pilots_2026-12-13/inkling_production_check_gcp_rtxpro6000`) | 131 / 130 (0.8%; 1.4% and 0%) | 50 | ~17,600 (~17,750 per kept patient) | 0.98 | 72 | 342–346 |

- **Error profile without reasoning.** The writer omits required facts less
  often ("failed" repairs 865 → 194 per corpus pair), but contradicts the
  patient's state more often (223 → 444) and states lab values the note was not
  given more often (12 → 296). Repairs fix most of these. With 2 restarts, 6 of
  30 patients with 51–100 planned notes were dropped, against none at effort 0;
  with 4 restarts, none of 27, and with 4 restarts and the length scales, 3 of
  27 (all in one corpus; 3 structure, 3 contradiction, and 1 refill failure
  across the 6 dropped patients).
- **Note lengths without reasoning** (median words, the two corpora; contract
  target ±15% in brackets): consultation 734 and 659 [850–1,150], short;
  telephone 119 and 122 and portal 122 and 118 [77–104], long; pathology 292
  and 300 [298–403], at the edge. Every other type stays within 15% of its
  target. At effort 0, every type was within range.
- **Length scales** (`--narrative-length-scale-type`, each the scale that would
  have put the restarts-4 pilot's median on the target, given each type's
  writer share): admission 1.45, consult 2.2, discharge 1.25, ed 1.3,
  inpatient_progress 1.2, imaging 1.2, interval_imaging 1.2, nursing 1.2,
  pathology 1.3, portal 0.75, primary_care 0.95, progress 1.15, telephone 0.75
  (social_work 1). With them, 12 of 13 note types fell within 15% of their
  targets (telephone 97 and 97, portal 96 and 94, admission 1,188 and 1,175,
  pathology 320 and 316); consultations rose from 734 and 659 to 860 and 788
  words, still 14% and 21% short of 1,000. Completion tokens per kept patient
  rose about 10%. With consult 3.0 (check pilot), consultations reached 904 and
  848 words (10% and 15.2% short), and the other 12 types stayed within 15% of
  their targets.
- **Check pilot** (production settings, GCP server): 6 restarts kept all 23
  patients with 51–100 planned notes and dropped 1 of 131 patients overall; 2
  of 6,519 replies had a reasoning block that the client dropped
  (`reasoning_dropped`).
- **Server throughput** (synthetic requests: ~1,800 uncached prompt tokens,
  exactly 300 completion tokens, skip-reasoning prefill): 1,812 completion
  tokens/s at 32 concurrent requests, 2,245 at 64, 2,474 at 128, 2,583 at 256,
  and 2,661 at 512. The server saturates near 2,500 tokens/s, so more
  concurrency than about 128 buys little. With speculative decoding off
  (2026-12-13): 1,429 at 32, 1,873 at 64, 2,380 at 128, 2,568 at 256, and
  2,802 at 512, so the same ceiling but 17–21% less at 64 or fewer requests.
  On the real pilot workload (about 60 concurrent patients, each writing its
  notes in sequence), the server delivered about 1,840 completion tokens/s
  with speculative decoding on and about 1,040 with it off. The GCP server
  delivered about 3,000 at the same load, with only 22% of its 385,600-token KV
  cache in use (prompts average about 1,450 tokens).
- **Projection for the held-out arms** (about 267,000 kept patients): about
  4.9 billion completion tokens and about 520 server-hours at the server's
  ceiling with `--skip-reasoning --max-restarts 4` and the length scales
  (about 4.4 billion and 490 hours without the scales), against about 22
  billion and about 2,400 server-hours at effort 0, on one server like this
  one. `validation` alone (about 68,000 kept patients) is about 1.25 billion
  tokens and 130 server-hours. Production blocks hold 1,100 patients, so
  `--workers` of 256 or more keeps the server near its ceiling. At the GCP
  server's 3,000 tokens/s (measured at 56 running requests; its ceiling with
  more is not yet measured), the arms take about 450 VM-hours (about $770 at
  the spot price) and `validation` about 115. `generate` takes one
  `--base-url`, so several VMs divide that as separate `generate` processes
  over disjoint `--corpus` lists.

## Gemma 4 and Nemotron 3.5 Super (training writers)

The [mixed production recipe](design_notes/stream_c_documentation.md)
resolves sampling after checking the served model ID and root. Gemma 4 uses
temperature 1.0, top-p 0.95 and top-k 64. Nemotron 3.5 uses temperature 1.0,
top-p 0.95 and unrestricted top-k. Both run with thinking disabled.

**Request settings.** `rich-records` sends NVIDIA's recommended Nemotron 3.5
sampling profile (`nemotron_3_5_extra_body` in `synthetic_data/llm_client.py`)
with `chat_template_kwargs: {"enable_thinking": false}`. The pilots measured 0
reasoning tokens.

**Production settings.** `--narrative-length-scale 1.5
--narrative-length-scale-type diagnostic_report=2.5
--narrative-length-scale-type social_work=2.25`. With these, the 2026-12-12
pilot (60 patients in 2 cohorts, `artifacts/rich_records/pilot_nemotron35super_2026-12-12/`)
met the contract lengths for all 11 note types and kept 59 of 60 patients, at a
median of 12,600 words per patient. The model's share of the words was 0.46.

**Cost.** About 51 requests, 13,400 completion tokens, and 94,000 prompt tokens
per patient at these settings. On the shared server, 60 workers got about 175
completion tokens per second of the server's roughly 6,000. A corpus of hundreds
of thousands of patients needs dedicated servers; pass several with repeated
`--base-url`.
