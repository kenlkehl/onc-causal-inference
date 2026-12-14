# Stream C GPU handoff plan

Keep four B200s on each writer while both have work. When one family
finishes, move its cards to the other family if enough independent work
remains to benefit. Let the existing replicas finish a handful of long charts.

## What runs today

One Spot node runs eight single-GPU vLLM servers. The [launcher](../../scripts/generate_stream_c.sh)
assigns GPUs 0–3 to Nemotron 3.5 Super VL 120B and 4–7 to Gemma 4 31B,
both NVIDIA NVFP4. The [writer](../../synthetic_data/rich_records/writer.py)
assigns each patient to one model using the patient ID and seed. All notes
and repairs for that patient use the assigned model. With seed 20261211,
109,673 patients go to Nemotron and 110,327 to Gemma.

The [generator](../../synthetic_data/rich_records/corpus.py) feeds both models
from four client processes with 240 workers each. They claim shards from
a shared list. Each vLLM replica accepts up to 128 concurrent sequences.
The [monitoring command](stream_c_documentation.md#concurrency-and-monitoring)
reports throughput and cache pressure separately for each model.
A worker writes one chart in sequence. Both writers have patients in the
final shard. A slower writer can occupy more workers throughout the run.
An idle GPU between note requests gives no evidence that its family is done.

The current launcher and controller have a fixed list of endpoints. **Automatic
handoff requires the routing and drain support described below.** Changing a
server in place would leave clients sending requests to the wrong model.
Keep the running generator and its pinned source intact.

## When a handoff pays

Use remaining independent charts, queue depth and observed request latency
by family. Include retries. Compare the time to finish on four GPUs with the
time to finish if the original four continue serving during warm-up and
additional replicas take traffic once ready. Allow for cold caches and the
longest sequence of dependent notes. A single chart can use one replica at
a time. With a few charts and no waiting requests, finish on the existing
servers.

On December 13 the first 3,950 completed charts averaged 46.8 requests for
Nemotron and 45.3 for Gemma. Mean request latencies at the servers were
2.81 and 2.97 seconds respectively. From service launch to engine readiness
on this node took about 12½ minutes for Nemotron and 3¾ minutes for Gemma.
Those measurements include cold starts. On December 14, with the same
weights already cached on the VM and 128 sequences per GPU, all four Gemma
servers were ready within 110 seconds and all four Nemotron servers within
179 seconds. Restoring a generator also requires checking the saved shards
on durable storage. Allow for both steps when estimating an interruption.

For a check on the likely gap, we simulated the actual 1,500 patient plans
in the final cohort, `thyroid_q05`, without calling either model. We used
192 workers and a ten-shard window, measured request times including the
average retry burden, and independent lognormal variation in chart time
(log standard deviation 0.2). In 400 runs per scenario, weighting work by
note count gave a median 45-second gap and one remaining chart. Weighting
work 75% by requested narrative words and 25% by note count gave 76 seconds
and two charts. These are sensitivity estimates. They assume normal service
and omit outages, preemption and final file validation. Recompute the gap
with current concurrency and observed latency before moving any GPU.

## How to move capacity safely

1. Track pending, active and completed patients by assigned family, including
   unsubmitted shards and repairs. Declare a family finished only after
   submission closes for that family and all its workers and requests drain.
   Reconcile completion against durable shard markers on resume.
2. Use a stable local endpoint for each family with a changeable pool of
   healthy replicas. Keep the same model ID, root, generation settings,
   patient assignment and cache identity. Keep the four busy replicas serving.
3. When the time comparison favors switching, remove one drained replica from
   routing, stop its service and start the remaining model on that GPU using
   its [startup settings](../../scripts/stream_c_spot_startup.sh). Mark the GPU
   as warming in the controller so expected downtime cannot trigger teardown.
   Verify the model ID and root at `/v1/models` and run a synthetic probe
   before admitting requests. Use a separate port for the new server.
4. Send independent work to the new replica. If throughput improves and
   work still warrants it, convert the other drained GPUs. If a probe fails,
   exclude that replica and continue on the original four. Never substitute
   a different writer for a patient or restart a completed chart to fill a GPU.
5. After Spot loss, rebuild the pending set from the existing run and caches
   and start with both families available. Keep the existing job deadline.
   Verify the final manifest or inspect the QC drop report before treating
   the corpus as usable.
