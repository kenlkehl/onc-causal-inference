# Compute Execution Playbook: `camus` Local Burst & GCP Spot VM

Reference companion to [SKILL.md](../SKILL.md). Both **`camus` local multi-CPU/GPU burst** and **GCP Spot VM (`oci-r9-spot-cpu`)** are first-class execution paths, automated via [launch_sweep.sh](../scripts/launch_sweep.sh).

---

## 1. Universal Execution Rules (Local & Cloud)

1. **Pin native math & tokenizer threads to `1` on every worker** (prevents L3 cache thrashing across parallel Python workers):
   ```bash
   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
          NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
          RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
          HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
          PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
   ```
2. **One parallelism axis at a time (NEVER nest study workers × `n_fold_jobs=5`):**
   - **Multi-study / multi-draw sweeps & Probe 6:** set `n_fold_jobs=1` and parallelize across studies/draws (`--workers`).
   - **Single-study interactive debugging:** run 1 process with `n_fold_jobs=5`.
3. **CPU-locked determinism vs GPU dev acceleration:**
   - **Mandatory CPU lock (`CUDA_VISIBLE_DEVICES=""`, `neural_device="cpu"`):** Gate-6 invariance probes, query-batch independence (`0.0` exact parity), final pre-freeze dev validation, mandatory prior-`*_dev` backward regression, and one-shot blind `adv_rN_sealed` evaluation.
   - **Optional GPU acceleration (`neural_device="cuda"`):** Fast M2 local iterative ablations on `camus` (frozen TinyOncBERT uses `<0.25 GiB` VRAM per worker, cutting ~30–55 s/study).
4. **Drained endpoint ban:** **Strict ZERO traffic to drained hosts such as `sn4622130540`**. Never send LLM, vLLM, or health-check requests to retired/drained endpoints.
5. **Storage hygiene:** Always write outputs, checkpoints, and scratch logs to `/data1` (1.8 TiB free on `camus`) — **never `/tmp`** (historically ~98% full on local root disk).

---

## 2. Path A — `camus` Local Multi-CPU / GPU Burst

Prefer `camus` local execution whenever running directly on `camus` for unit tests, Probe 6 (~3 min), single-law ablations (≤30-min sprint time-box), targeted dev checks, or moderate sweeps where cloud cold-start/sync (~5–15 min) outweighs wall-time savings.

### Hardware & Sizing Reference (`camus`)
- **CPU:** Intel Xeon Gold 6244 (8 physical cores / 16 logical threads), **376 GiB RAM** (~200+ GiB free).
- **GPUs:** 2× NVIDIA RTX A6000 (48 GiB VRAM each; 96 GiB total).
- **Python Environment:** `/home/klkehl/thisenv/bin/python` (Python 3.13.7, PyTorch CUDA, scikit-learn, LightGBM, econml, lifelines, offline TinyOncBERT at `/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d`).

### Worker Allocation Guidelines
| Workload | Recommended Settings | Notes |
|---|---|---|
| Solo full dev sweep or prior-`*_dev` regression | `--workers 12`, `n_fold_jobs=1`, `CUDA_VISIBLE_DEVICES=""` | Leaves 4 logical threads for OS/NFS/auditors |
| Two co-running `impl-*` tracks | 6 workers each (`n_fold_jobs=1`), Track A `CUDA_VISIBLE_DEVICES=0`, Track B `CUDA_VISIBLE_DEVICES=1` | Optional core pinning (`taskset -c 0-7` / `8-15`) |
| Single-law rapid ablation | 1 study × `n_fold_jobs=5` (GPU optional) | ~2–3 min/study; fits comfortably inside 30-min sprint box |
| Gate-6 probes + Probe 6 (`d=200`, 5 seeds) | `--workers 5`, `n_fold_jobs=1`, `CUDA_VISIBLE_DEVICES=""` | ~3 min total |
| Local vLLM inference (if prose/LLM workflow used) | Verify local active port/service first; never contact `sn4622130540` | Confirm GPU VRAM headroom before co-scheduling |

### Invoking via `launch_sweep.sh`
```bash
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode local \
  --repo /data1/ken/pcori_dev/rN-freeze \
  --command "~/thisenv/bin/python scripts/swarm/run_r10_dev_sweep.py --workers 12 --out-dir /data1/ken/pcori_dev/r10_dev_sweep"
```

---

## 3. Path B — GCP Spot VM Burst (`oci-r9-spot-cpu`)

Use an ephemeral GCP Spot VM for large multi-draw sweeps (e.g., 144-job `adv_rN_dev` sweeps, 200+ job prior-`*_dev` regressions, or 768-job one-shot `adv_rN_sealed` evaluations).

### Canonical Spot Configuration
- **Project:** `profile-notes`
- **Primary CPU-Locked VM:** `oci-r9-spot-cpu` (`c3-highcpu-176`, 176 Intel Sapphire Rapids vCPUs, 352 GiB RAM, `us-central1-a`, ~$2.65/hr Spot; run `--workers 145..160` with `n_fold_jobs=1`, `CUDA_VISIBLE_DEVICES=""`).
  - Delivers ~9–11× wall-clock speedup over local `camus` (~10–15 min for 144-job dev sweep; ~25–35 min for 768-job sealed eval; ~$1–$2 total cost).
- **Optional GPU Spot Alternative (only if GPU MIL/TinyOncBERT acceleration is explicitly needed):** `g4-standard-96` (2× RTX PRO 6000, 96 vCPUs) or `g4-standard-192` (4× RTX PRO 6000, 192 vCPUs) in `us-central1-{b,c,f}`.
- **NEVER touch unrelated running VMs** in `profile-notes`.

### Mandatory Safe Lifecycle (Guaranteed `$0` Idle Burn)

1. **Always use static SCP'd launcher scripts** — NEVER pass inline `$(...)`, backticks, or `{a,b}` expansions inside `gcloud compute ssh ... --command=...` (keeps prefix-matching approvals clean and avoids shell-quoting bugs).
2. **Always checkpoint per-job artifacts atomically** (`<job>.json` + `.npz`) so Spot preemption (30 s notice) resumes cleanly with zero lost work.
3. **Standard automated sequence via `launch_sweep.sh`:**
   ```bash
   # Preview exact commands without touching GCP:
   .agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
     --mode gcp-spot \
     --vm oci-r9-spot-cpu \
     --zone us-central1-a \
     --project profile-notes \
     --workdir '~/onc-causal-inference-swarm-lab' \
     --pull-src '~/onc-causal-inference-swarm-lab/sweep_out' \
     --pull-dst /data1/ken/pcori_dev/r10_sweep_out \
     --command "~/thisenv/bin/python scripts/swarm/run_r10_dev_sweep.py --workers 160 --out-dir sweep_out" \
     --dry-run
   ```
4. **Manual step-by-step equivalent (for reference or recovery):**
   ```bash
   # 1. Start VM
   gcloud compute instances start oci-r9-spot-cpu --zone=us-central1-a --project=profile-notes

   # 2. Copy static launcher script
   gcloud compute scp /data1/ken/pcori_dev/sweep_launcher.sh oci-r9-spot-cpu:~/sweep_launcher.sh --zone=us-central1-a --project=profile-notes

   # 3. Execute static script (clean prefix-matchable shape; no $(...) or {})
   gcloud compute ssh oci-r9-spot-cpu --zone=us-central1-a --project=profile-notes --command="bash ~/sweep_launcher.sh"

   # 4. Pull artifacts (+ external one-shot claim archive for sealed eval!)
   gcloud compute scp --recurse oci-r9-spot-cpu:~/onc-causal-inference-swarm-lab/sweep_out /data1/ken/pcori_dev/r10_sweep_out --zone=us-central1-a --project=profile-notes

   # 5. Mandatory immediate STOP + TERMINATED verification ($0 idle burn)
   gcloud compute instances stop oci-r9-spot-cpu --zone=us-central1-a --project=profile-notes
   gcloud compute instances describe oci-r9-spot-cpu --zone=us-central1-a --project=profile-notes --format="value(status)"
   ```
5. **Post-run audit check:** Always record the final `TERMINATED` status timestamp in `honesty_rN.md` and run:
   ```bash
   gcloud compute instances list --project=profile-notes --filter="status=RUNNING"
   ```
   to confirm zero stray round VMs remain running.
