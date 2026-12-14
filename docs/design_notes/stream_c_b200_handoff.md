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
from four client processes with 384 workers each. They claim shards from
a shared list. For each request the client selects the assigned model's
replica with the fewest outstanding calls across all four processes.
Each vLLM replica accepts up to 256 concurrent sequences.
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
weights already cached on the VM and 256 sequences per GPU, all four Gemma
servers were ready within 97 seconds and all four Nemotron servers within
183 seconds. Restoring a generator also requires checking the saved shards
on durable storage. Allow for both steps when estimating an interruption.

Of the final 50 charts, 24 are assigned to Nemotron and 26 to Gemma.
For an estimate of the time between writers finishing, we simulated the last
6,000 plans with 1,536 workers and a fixed replica per patient. The live
client can now change replicas between calls, so the gap may differ. We
estimated tokens from note counts and requested narrative words, using
5,000 completed charts to fit a model for each writer and resampling the
observed prediction errors. The simulation divides each GPU's measured
throughput among its active charts and varies the rate at low concurrency
and the delay between calls.

In 150 simulations per scenario, the median gap ranged from 144 to 215
seconds. The middle scenario left about 17 charts when the first writer
finished. The last few charts can only use a few GPUs. Check the number
still active after allowing for model startup before moving any capacity.
The estimates omit outages, preemption and final file validation.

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
