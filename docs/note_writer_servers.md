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
| Training notes: the `rich_records_v1` corpus behind Stream C | `python -m synthetic_data.cli rich-records generate` | `synthetic_data/rich_records/writer.py`: accepts gpt-oss, Nemotron, Qwen; refuses Claude and Inkling |

## Servers (checked 2026-12-12)

| Role | Base URL | Served model ID | vLLM | Context | Load |
|---|---|---|---|---|---|
| Held-out writer | `http://172.24.216.113:8001/v1` | `thinkingmachines/Inkling-2-Mini` | 0.35.0 | 1,048,576 | Idle outside our runs |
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
corpus manifest's writer identity. Without the clinical facts that
`heldout_bench` prompts supply, the model sometimes declines to write a note
when its reasoning is skipped.

**Measured.** Pilot arm (2 CLL corpora), 2026-12-12, all with
`--request-extra '{"reasoning_effort":"none"}' --max-tokens 4096`:

| Setting | Rendered / kept (drop) | Requests per rendered patient | Completion tokens per rendered patient | First-attempt fact pass | Truncated | Patients per hour |
|---|---|---|---|---|---|---|
| Effort 0, 32 workers (`artifacts/heldout_2026-12-09/pilot`) | 145 / 139 (4.1%) | 50 | ~79,000 | 0.88–0.89 | 337 | 88–98 |
| `--skip-reasoning`, 64 workers, 2 restarts (`artifacts/heldout_pilots_2026-12-12/inkling_skip_reasoning`) | 156 / 140 (10.3%; one corpus 12.3%, over the 10% limit) | 46 | ~15,200 | 0.98–0.99 | 62 | 427–442 |
| `--skip-reasoning --max-restarts 4` (`…/inkling_skip_reasoning_restarts4`, replayed through the 2-restart run's request cache) | 144 / 140 (2.8%) | 49 | ~16,100 | 0.98–0.99 | 59 | not comparable (cache hits) |

- **Error profile without reasoning.** The writer omits required facts less
  often ("failed" repairs 865 → 194 per corpus pair), but contradicts the
  patient's state more often (223 → 444) and states lab values the note was not
  given more often (12 → 296). Repairs fix most of these. With 2 restarts, 6 of
  30 patients with 51–100 planned notes were dropped, against none at effort 0;
  with 4 restarts, none of 27.
- **Note lengths without reasoning** (median words, the two corpora; contract
  target ±15% in brackets): consultation 734 and 659 [850–1,150], short;
  telephone 119 and 122 and portal 122 and 118 [77–104], long; pathology 292
  and 300 [298–403], at the edge. Every other type stays within 15% of its
  target. At effort 0, every type was within range.
- **Server throughput** (synthetic requests: ~1,800 uncached prompt tokens,
  exactly 300 completion tokens, skip-reasoning prefill): 1,812 completion
  tokens/s at 32 concurrent requests, 2,245 at 64, 2,474 at 128, 2,583 at 256,
  and 2,661 at 512. The server saturates near 2,500 tokens/s, so more
  concurrency than about 128 buys little.
- **Projection for the held-out arms** (about 267,000 kept patients): about
  4.4 billion completion tokens and about 490 server-hours with
  `--skip-reasoning --max-restarts 4`, against about 22 billion and about
  2,400 server-hours at effort 0, on one server like this one.

## Nemotron 3.5 Super (training writer)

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
