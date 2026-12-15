# Round 1 tabular PFN on eight GPUs

The eight RTX PRO 6000s delivered **74% of the throughput at 44% of the estimated
compute cost per update** of eight B200s. The RTX node is a good fit when compute
cost matters more than elapsed time and each study fits in one GPU's memory.

## Matched benchmark

On 15 December 2026, both runs used the same Round 1 checkpoint at step 10,500,
including AdamW state. Both ran in Dallas on single Google Cloud Spot nodes.
The B200 node was an A4 (`a4-highgpu-8g`) and the RTX PRO 6000 Blackwell Server
Edition node was a G4 (`g4-standard-384`).

| Eight-GPU node | Seconds per update | Updates per hour | USD per node-hour | USD per 1,000 updates |
| --- | ---: | ---: | ---: | ---: |
| B200 | 4.358 | 826 | 43.5968 | 52.78 |
| RTX PRO 6000 | 5.898 | 610 | 14.2766 | 23.39 |

The price columns use the [Google Cloud Spot rates](https://cloud.google.com/spot-vms/pricing?hl=en)
listed for Iowa on the benchmark date. The published table lacked a Dallas A4
rate. Multiply the hourly rate by seconds per update and divide by 3.6 to
estimate the cost per 1,000 updates. Allow extra time for setup, evaluation,
checkpoint writes and interruptions. Prices and availability vary by region.

We replayed 100 updates, discarded the first 10 for warm-up and timed steps
10,511–10,600 using differences in `elapsed_s`. These 90 updates covered 1,080
studies. Each step matched on learning rate, world size, study assignment,
mean context size and mean feature count. The window contained no periodic
evaluation. Its final timestamp preceded the last checkpoint write. The
[paired timings](tabular_pfn_gpu_timings.csv) show how performance varied
with the largest study each step assigned to a GPU.

| Largest context in a step | Timed steps | B200 seconds per step | RTX seconds per step |
| --- | ---: | ---: | ---: |
| Below 12,000 | 30 | 1.926 | 3.050 |
| 12,000–15,999 | 20 | 4.069 | 5.699 |
| 16,000–20,000 | 40 | 6.327 | 8.133 |

**Memory is tight on the RTX cards.** The highest device reading sampled every
two seconds was 97,095 of 97,887 MiB, including cached allocations. Shorter
peaks can be missed. A separate stress test forced one study on rank zero to
20,000 context patients, 128 queries and 3,500 features in each of four
consecutive updates. All four completed. PyTorch reported 92,895 MiB peak
allocated and 96,110 MiB peak reserved on that GPU. Larger studies, allocator
fragmentation and different evaluation workloads can still exhaust memory.

## Resume on a second host

Use a separate destination directory. Copy a consistent snapshot of
`checkpoint.pt`, `best_checkpoint.pt`, `train_args.json` and `metrics.jsonl`
through the checkpoint step. Verify file hashes against the source snapshot.
Keep the same source revision, preset and prior library. The benchmark used
the training code in `dd01fde`, Python 3.13, PyTorch 2.14.0+cu130 and seed 42.

On a dedicated systemd VM, the training account can lose its multiprocessing
semaphores when the last SSH session ends. We observed a worker fail in
`SemLock._rebuild` while the other ranks waited. Enable lingering for the
training account before starting its service. Run these commands as that
account on the guest.

```bash
sudo loginctl enable-linger "$(id -un)"
loginctl show-user "$(id -un)" -p Linger
```

From the repository root, set `RUN_DIR` to the destination snapshot. This
command preserves the preset's 45,000-step schedule and global batch of
12 studies. Each rank has two data workers.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m oci.tabular_pfn.cli resume --device cuda --num-workers 2 \
  --run-dir "${RUN_DIR:?Set RUN_DIR to the copied snapshot}" \
  --preset SparseTabularCausalPFN_programs_round01 --recovery-every 100
```

For a bounded replay, append `--stop-at-step 10600` when starting at 10,500.
For a transfer, set the stop step ten updates past the source checkpoint.
Verify the new checkpoint, then resume without the stop option.

1. Compare the overlapping metrics to the source schedule. Check that the
   metrics contain exactly one row per step, the expected learning rates and
   matching study sizes. Floating-point losses can differ across devices.
2. Copy the checkpoint off the VM. Verify the hashes, load the model and
   optimizer, check that weights and AdamW moments are finite and confirm the
   optimizer step matches the last metrics row. The recovery option writes
   locally. A separate backup process must copy snapshots off the Spot VM.
3. Confirm progress after the reload and after closing the SSH session. Check
   that new data workers can start. GPU utilization alone can stay high while
   ranks wait for a stalled peer.

## Round 1 run directories

The RTX continuation started at B200 step 11,300. The first ten updates
matched the B200 schedule. After the worker stall at 11,315, training resumed
from the verified 11,310 checkpoint and replayed five updates.

Under `artifacts/prior_rounds/round_01/`, the active continuation uses
`SparseTabularCausalPFN_programs_round01_rtx/`. The original Station and
`_b200` directories contain separate recovery histories. The local supervisor
records progress in `rtx_control/state.json` and the latest verified off-VM copy
in `rtx_control/verified.json`. Check the shared directory's `backup.json` for
the step available on shared storage.

Before Stage 3, verify the completed step-45,000 checkpoint. The round launcher
looks in the unsuffixed directory by default. When launching the multimodal CLI
directly, pass the completed continuation directory to `--tabular-init-dir`.
