# Round 9 Compute, Google Colab H100 & GCP Spot (`profile-notes`) Scout Report

**Author:** `compute-scout-r9`  
**Date:** 2026-12-25  
**Scope:** Read-only local compute inventory, `UnifiedCausalPipelineV35` CPU vs. GPU bottleneck profiling, sanctioned 2026 Google Colab H100 audit, GCP project `profile-notes` Spot VM (`g4-standard-*` RTX PRO 6000 & high-CPU) quota/pricing/availability audit, and concrete Round 9 execution & local parallelization plan for Track A (`impl-calib-r9`) and Track B (`impl-support-r9`). **Zero cloud VMs provisioned; zero repo source files modified; zero secrets accessed.**

---

## Executive Summary

1. **Where Time Actually Goes in `UnifiedCausalPipelineV35` (CPU vs. GPU):**
   - Empirical Round 8 timings (`docs/swarm/round8/evidence/jobs.json`, 400 jobs at `n_ctx=1024, n_q=256`) + code audit of `oci/swarm_pipeline/unified_v3.py` prove **~87–92% of multimodal wall time (and 100% of tabular wall time) is pure single-threaded CPU computation across the 5 outer folds** (`ExactJointBlockRidgeModel`, `LogisticRegression`, `ElasticNet`/`Lasso`, Nyström RBF/Laplacian kernels, `ExtraTrees`, `LightGBM`, `HuberRegressor`, `CausalForestDML`, RMST Breslow/Poisson/IPC models, Riesz balancing, and a tiny hardcoded-CPU `ResidualMLP`).
   - Only **~8–13%** of default V3.5 multimodal wall time (frozen TinyOncBERT 6L/384d note/numeric encoding: ~30–55 s on 1 CPU thread for 1,280 patients) is GPU-accelerable—and our **2× idle local NVIDIA RTX A6000 GPUs (48 GiB VRAM each)** already drop that stage to **~1–3 s/study** at `<0.25 GiB` VRAM per worker.
   - **Key consequence:** Adding faster GPUs alone barely moves Round 9 wall time; **scaling concurrent CPU workers** (from 12 local workers up to 96–176+ vCPUs) is the lever that unlocks a **~6–13× speedup** on large multi-draw sweeps.

2. **Google Colab H100 (Gemini / AI Pro / Ultra Subscription): NOT Configured & Poor ROI for Round 9:**
   - **Host status:** Not configured (`google-colab-cli`, `colab-mcp`, and Colab OAuth tokens are absent; requires a one-time interactive human browser OAuth sign-in).
   - **2026 sanctioned path:** Google now offers the official `googlecolab/google-colab-cli` (released mid-2026, supports headless remote copy-paste OAuth and `colab run --gpu H100`) and `googlecolab/colab-mcp`, compatible with Google AI Pro (~200 CU/mo) and AI Ultra (~1,000–2,000 CU/mo).
   - **Verdict:** **Skip Colab H100 for Round 9.** A Colab H100 (`a3-highgpu-1g`: ~26 vCPUs, 80 GB H100) burns **~18.05 CU/hr** (~11 hrs total on AI Pro's 200 CU/mo) while leaving the H100 >95% idle during V3.5's CPU folds (~1.3–1.6× local CPU throughput before upload/setup friction).

3. **GCP Project `profile-notes` Spot VMs (4× RTX PRO 6000 `g4-standard-192` vs. High-CPU `c3-highcpu-176`): Abundant Quota & Massive Speedup ONLY for Large Sweeps:**
   - **Verified live in `profile-notes` (`ACTIVE` default `gcloud` project):**
     - **`PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS = 32` per region** across all major regions (`us-central1`, `us-west1`, `us-west4`, `us-east1`, `us-east4`, `europe-west1`, `europe-west4`, etc.; `GPUS_ALL_REGIONS = 12,000` global), with `g4-standard-48/96/192/384` available across **21 regions / 40+ zones**.
     - **`PREEMPTIBLE_CPUS = 10,000` per region**, `C3_CPUS = 500`, `N2D_CPUS = 3,000–5,000`.
     - Project already shows prior `TERMINATED` OCI G4 Spot VMs (`oci-r1-tabular-rtx-1215` in `us-central1-b`, `oci-r1-v4-g4-1217` in `us-west4-b`) and one unrelated active VM (`gr2-b200-1224-155741`, **do not touch**).
   - **Quantified speedup & cost:**
     - **`g4-standard-192` Spot (4× RTX PRO 6000 + 192 AMD EPYC Turin vCPUs + 720 GiB RAM, ~$5.60–$8.90/hr, avg ~$6.72/hr):** cuts a 400-job Round-8-scale sweep from **4 h 06 m local -> ~18–25 min (~10–13× faster!)** for **~$2.50–$3.50** (and a 60-job `adv_r9_dev` sweep from ~42–83 min -> **~6–12 min** for ~$1.00–$1.50). The huge gain comes primarily from its **192 Turin vCPUs**, plus 4× Blackwell GPUs for instant TinyOncBERT (or optional MIL).
     - **`c3-highcpu-176` Spot (0 GPU, 176 Intel Sapphire Rapids vCPUs + 352 GiB RAM, ~$2.65/hr):** cuts a 400-job sweep to **~22–28 min (~9–11× faster!)** for **~$1.00–$1.25 total** — **~2.5× cheaper** than `g4-standard-192` and matches Round 8's exact CPU-locked `CUDA_VISIBLE_DEVICES=""` reproducibility!
     - **`g4-standard-96` Spot (2× RTX PRO 6000 + 96 Turin vCPUs + 360 GiB RAM, ~$2.45–$4.41/hr):** middle-ground **~6–8× speedup** with GPU acceleration.
   - **Actionable Recommendation:** **Do NOT launch a cloud VM yet** (Phase 1 / inner-loop dev stays **100% local** at $0 with zero sync latency). Once `adv_r9_dev` is unlocked and Track A/B need **large multi-draw sweeps (≥40–100+ jobs)** or **final frozen `adv_r9_sealed` evaluation**, burst onto ONE ephemeral Spot VM (`c3-highcpu-176` for cheapest CPU-parity sweeps, or `g4-standard-192` / `g4-standard-96` if GPU TinyOncBERT / MIL is also desired) with per-job checkpointing and immediate teardown on completion.

4. **Operational Warning (`/tmp` 98% Full):** Local `/dev/sda2` mounted on `/tmp` has only **43–44 GiB free (98% used)**, whereas `/data1` has **1.8 TiB free**. Keep all Round 9 scratch/dev outputs on `/data1`, never `/tmp`.

---

## 1. Local Compute & Environment Inventory

### 1.1 Hardware

| Resource | Specification | Current Status / Headroom |
|---|---|---|
| **CPU** | 1× Intel Xeon Gold 6244 @ 3.60 GHz (4.40 GHz turbo), **8 physical cores / 16 logical threads (HT)**, 24.8 MiB L3, AVX-512 / AVX-512 VNNI | Single NUMA node (`0-15`); high single-thread clock |
| **System RAM** | **376 GiB** total (`2.0 GiB` swap) | **~201 GiB available** (~100 GiB free, ~139 GiB shared/cache) — ample for 12–14 concurrent Python workers |
| **GPUs** | **2× NVIDIA RTX A6000** (`49,140 MiB` / 48 GiB VRAM each; **96 GiB total**) | Driver `595.99.02` (CUDA `13.2`); **both 0% utilized** (15 MiB / 35 MiB used) |
| **Storage (`/data1`)** | `klkehl@camus:/data1` (14 TiB NFS mount) | **1.8 TiB available** (87% used) — use for all artifacts & scratch |
| **Storage (`/tmp`)** | `/dev/sda2` (1.8 TiB local disk) | **Only 43–44 GiB available (98% used!)** — **avoid large writes to `/tmp`** |

### 1.2 Software Stack (`/home/klkehl/thisenv/bin/python`)

Verified live via `/home/klkehl/thisenv/bin/python` and cross-checked against `docs/swarm/round8/lock.json` (326 locked packages):

| Package / Tool | Version / Status | Notes |
|---|---|---|
| Python | **3.13.7** | `/home/klkehl/thisenv/bin/python` |
| `torch` | **2.13.0+cu130** | `torch.cuda.is_available() == True`, CUDA `13.0`, `device_count() == 2` |
| `transformers` | **5.19.0** | Offline TinyOncBERT (6L/384d, ~22.7M params, 87 MB) at `/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d` |
| `lightgbm` | **4.7.0** | Hardcoded `n_jobs=1` in `unified_v3.py` & `round3_components.py` |
| `scikit-learn` | **1.6.1** | `ExtraTrees`, `LogisticRegression`, `ElasticNet`, `HuberRegressor`, etc. (`n_jobs=1`) |
| `joblib` | **1.5.3** | Installed; outer folds use `concurrent.futures.ProcessPoolExecutor("spawn")` |
| `scipy` / `numpy` / `pandas` | `1.15.3` / `2.3.5` / `3.0.5` | Heavy BLAS/SVD ridge & Nyström kernels on CPU |
| `econml` / `lifelines` / `numba` | `0.16.0` / `0.30.0` / `0.65.0` | `CausalForestDML` (`n_jobs=1`), survival utilities |
| `xgboost` / `catboost` | **Not installed** | Not used by `UnifiedCausalPipelineV35` |
| `colab` / `google-colab-cli` / `google.colab` | **Not installed** | Absent from `thisenv`, `uv` tools, and system `PATH` |
| `jupyter` / `jupyterlab` | `jupyter` client/core present (`thisenv/bin/jupyter`); `jupyterlab` absent | No Colab runtime bridge configured |

---

## 2. Round 9 Workload Profile: Quantifying the V3.5 CPU vs. GPU Bottleneck

### 2.1 Empirical Round 8 Timing Breakdown (`docs/swarm/round8/evidence/jobs.json` + `results/cells.csv`)

Round 8 ran **400 sealed jobs** (`n_ctx=1024, n_q=256`, 5 folds, `n_fold_jobs=1`, `neural_device="cpu"`, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, 12 concurrent worker processes) in **4 h 05 m 51 s wall clock** (**172,408 worker-seconds**, median **448.3 s** per study):

| Slice (`n_ctx=1024, n_q=256`) | Jobs | Median (s) | Mean (s) | Min–Max (s) | Primary Compute |
|---|---:|---:|---:|---:|---|
| Multimodal RMST — **early withheld** (runs TinyOncBERT + featurization + support screen; skips 5 outer folds) | 26 | **55.8 s** | 55.8 s | 46.8–65.7 s | Frozen TinyOncBERT on 1 CPU thread + support check |
| Tabular-only (`control`) — Binary | 40 | **168.0 s** | 168.8 s | 152.9–189.1 s | **100% CPU** outer folds (zero neural text) |
| Tabular-only (`control`) — Continuous | 40 | **172.4 s** | 172.2 s | 152.9–189.1 s | **100% CPU** outer folds (zero neural text) |
| Multimodal — Binary (released) | 96 | **413.0 s** | 413.6 s | — | ~10% TinyOncBERT CPU + ~90% CPU outer folds |
| Multimodal — Continuous (released) | 128 | **530.5 s** | 533.2 s | — | ~8–10% TinyOncBERT CPU + ~90–92% CPU outer folds |
| Multimodal — RMST (released) | 70 | **702.0 s** | 705.2 s | up to 823.7 s | ~7–8% TinyOncBERT CPU + ~92–93% CPU outer folds |
| Multimodal by encounter mode (released): `off` / `presence` / `bag` / `sequence` | 79 / 79 / 68 / 68 | **457.8 / 499.3 / 503.2 / 560.3 s** | 495.5 / 538.8 / 534.6 / 577.3 s | — | `+102.5 s` (`off -> sequence`) is **100% CPU** fold fitting on identical notes |

For smaller dev cases (`scripts/swarm/round8_development.py`, `docs/swarm/round8/public/development.json`, `n_ctx=480, n_q=192`, 84 runs): overall median **111.8 s** (~104–118 s for encounter-only cases; **243.4 s** for full `mixed` multimodal).

### 2.2 Code-Level CPU vs. GPU Attribution (`oci/swarm_pipeline/`)

- **GPU-accelerable stage (~8–13% of default V3.5 multimodal wall time):**
  - `FrozenClinicalNoteEmbedder` (`neural_text.py:783–850`) and `NeuralNumericMentionEncoder` (`neural_numeric.py:1190–1203`): single-pass frozen inference of TinyOncBERT (6L/384d, ~22.7M params) under `torch.inference_mode()`. Peak VRAM is **`<0.25 GiB`** in fp16 on CUDA (`batch_size <= 32`, `max_seq_len <= 384`), with immediate weight release + `torch.cuda.empty_cache()`. On 1 CPU thread this + support screening takes ~55 s for 1,280 patients; on a local **RTX A6000** it takes **~1–3 s**.
  - Note: `phrase_transport.SentenceEncoder` (`phrase_transport.py:30–46`) intentionally hardcodes `device="cpu", precision="fp32", batch_size=1` to guarantee exact query-batch invariance when `use_phrase_transport=True`.
- **Pure CPU outer-fold stage (~87–92% of multimodal wall time; 100% of tabular wall time):**
  - Inside `_fit_outer_fold_universe` (`unified_v3.py:10549`, executed $K=5$ times per study with inner CV):
    - `ExactJointBlockRidgeModel`, `_fit_l2_logistic_cv`, `_fit_sparse_l1_logistic`, `_fit_sparse_elasticnet`, `_fit_sparse_lasso_v33`, `_fit_js_isis_ridge` (NumPy/SciPy/sklearn — **CPU**)
    - `_fit_pair_spline_model`, `_ScalableNystromKernelMap`, `_fit_multiscale_rbf_laplacian_model` (NumPy/SciPy — **CPU**)
    - `ExtraTreesClassifier`/`ExtraTreesRegressor` (`n_jobs=1`), `LGBMClassifier`/`LGBMRegressor` (`n_jobs=1`), `CausalForestDML` (`n_jobs=1`), `HuberRegressor` (**CPU**; LightGBM GPU is *slower* than CPU at `n_tr ~ 800`)
    - `_RMSTArmModel`, `_ExactTimeRMSTArmModel`, `_PooledRMSTCensorModel`, `round3_components.py` Riesz/cross-modal balancing, `wide_screen.py`, `followup_support.py`, `encounter_features.py` (**100% CPU**)
    - `_fit_residual_mlp_model` (`unified_v3.py:2673–2880`): **hardcoded single-threaded CPU PyTorch** (`torch.set_num_threads(1)`, `hidden=48..64`, `n_tr ~ 800`), where CUDA kernel launch overhead would hurt rather than help.
- **Only GPU-dominated optional path (NOT in Round 9 Track A/B scope):**
  - `use_neural_mil=True` (`neural_mil.py`, default `False` at `unified_v3.py:16170`), especially `mil_mode="tier2_unfrozen"`. Round 9 Track A & B focus on arm calibration, 6-stream missingness/sparseness, numeric text mentions, cross-modal Riesz, RMST wide screening, ATE/CATE infeasibility abstention, covariate-stratified bounds, and Probe 6—all **CPU-dominated**.

---

## 3. Sanctioned Google Colab H100 Access Audit (2026)

### 3.1 Local CLI & Auth Check (Read-Only, Zero Secrets Accessed)

| Check | Result |
|---|---|
| `gcloud` (`/usr/bin/gcloud`) | Installed (`Google Cloud SDK 593.0.0`); `/home/klkehl/.config/gcloud` exists with active authenticated account; default project = **`profile-notes`** (`ACTIVE`) |
| `uv` / `gh` / `code` / `firefox` / `curl` | Installed (`uv`, `gh 2.45.0`, VS Code `1.146.0`); `uv/tools` has only `browser-use` and `mistral-vibe` |
| `colab` / `colab-cli` / `google-colab-cli` / `colab-mcp` | **NOT installed** (absent from `PATH`, `uv` tools, and `/home/klkehl/thisenv`) |
| Colab config dirs (`~/.config/colab*`, `~/.local/share/google-colab-cli`, `~/.cache/colab`) | **All absent** |

**Status:** Unattended Google Colab H100 access is **NOT currently configured** on this host.

### 3.2 Sanctioned 2026 Official Colab Tooling & Limitations

Google now offers official tools under `github.com/googlecolab` compatible with consumer **Google AI Pro** (~200 CU/mo) and **Google AI Ultra** (~1,000–2,000 CU/mo, 24 h background execution) plans:
- **`google-colab-cli`** (`googlecolab/google-colab-cli`, mid-2026): official Linux/macOS CLI (`uv tool install google-colab-cli`) with `colab new --gpu H100`, `colab run --gpu H100 script.py`, `colab exec`, `colab ssh`, `colab usage`, `colab whoami`, `colab stop`. Supports headless Linux remote copy-paste OAuth (`--auth=oauth2`) or `gcloud` ADC (`--auth=adc` with explicit `https://www.googleapis.com/auth/colaboratory` scope).
- **`colab-mcp`** (`googlecolab/colab-mcp`, 2026) and **`colab-vscode`** (`googlecolab/colab-vscode`, Nov 2025).
- **Compliance & Why Agents Cannot Self-Activate:** Legitimate ML execution via `google-colab-cli` on a paid personal subscription is sanctioned under Colab ToS (cryptomining/sharing/abuse prohibited), subject to ~12 h session caps (24 h Ultra) and H100 capacity contention—but **always requires a one-time interactive human browser OAuth sign-in**.
- **Economics vs. Local Host:** A Colab H100 (`a3-highgpu-1g`: ~26 vCPUs, ~218–234 GB RAM, 80 GB H100) burns **~18.05 CU/hr** (~11 hrs total on AI Pro's 200 CU/mo), leaving the H100 >95% idle for V3.5 CPU folds (compare Colab CPU High-RAM at **~0.14 CU/hr** for 8 vCPUs or L4 at **~1.54 CU/hr** for 12 vCPUs). **Not recommended for Round 9.**

*Optional one-time user setup (only if the user later wants Colab for GPU-heavy MIL/LLM jobs):*
```bash
uv tool install google-colab-cli
colab whoami   # interactive headless remote copy-paste OAuth (or use gcloud ADC with colaboratory scope)
colab usage
```

---

## 4. GCP Project `profile-notes` Spot VM Audit (RTX PRO 6000 `g4-standard-*` vs. High-CPU Spot)

### 4.1 Verified Live Quotas, Zones & Project State (`profile-notes`)

Queried strictly read-only via `gcloud` (`compute accelerator-types`, `compute machine-types`, `compute instances`, `compute disks`, `beta quotas info list`):

- **Project:** `profile-notes` (`ACTIVE`, default `gcloud` project).
- **Existing Instances / Disks (DO NOT TOUCH running VMs!):**
  - `gr2-b200-1224-155741` (`europe-west1-b`, `a4-highgpu-8g`, `SPOT`) — **`RUNNING`** (unrelated B200 job — do not touch).
  - `oci-r1-tabular-rtx-1215` (`us-central1-b`, `g4-standard-384`, `SPOT`, `180 GB hyperdisk-balanced`) — `TERMINATED`.
  - `oci-r1-v4-g4-1217` (`us-west4-b`, `g4-standard-384`, `SPOT`, `180 GB hyperdisk-balanced`) — `TERMINATED`.
  - `inkling-writer-rtxpro6000` (`us-west4-a`, `g4-standard-48`, `SPOT`, `300 GB hyperdisk-balanced`) — `TERMINATED`.
  - `haitham-cpu` (`us-central1-a`, `m4-megamem-28`, `SPOT`, `1000 GB`) — `TERMINATED`.
- **Live Relevant Quotas in `profile-notes`:**
  - `PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS`: **`32` per region** across all major US/EU/APAC regions (`us-central1`, `us-east1`, `us-east4`, `us-east5`, `us-west1`, `us-west3`, `us-west4`, `us-south1`, `europe-west1`, `europe-west4`, etc.) — easily fits **up to 4× RTX PRO 6000 (`g4-standard-192`)** or even multiple VMs!
  - `GPUS_ALL_REGIONS`: **`12,000` global**.
  - `PREEMPTIBLE_CPUS`: **`10,000` per region** across all major regions.
  - `C3_CPUS`: **`500` per region** (`us-central1`, `us-east1`, `us-east4`, `us-west1..4`, `europe-west1`, `europe-west4`).
  - `N2D_CPUS`: **`5,000`** (`us-central1`, `us-east1`, `us-east4`, `europe-west1`) / **`3,000`** (`us-west1`, `us-west4`).
  - `SSD_TOTAL_GB`: **`81,920 GB` per region**; `LOCAL_SSD_TOTAL_GB`: unlimited (`-1`). (`g4-standard-48/96/192` use standard `hyperdisk-balanced`, requiring no Local SSD.)
- **Verified RTX PRO 6000 (`g4-standard-*`) Availability:** Present across **21 regions / 40+ zones**, including US zones `us-central1-{b,c,f}`, `us-west1-{a,b,c}`, `us-west4-{a,b,c}`, `us-west3-a`, `us-east1-{b,d}`, `us-east4-{b,c}`, `us-east5-{a,b,c}`, `us-south1-{a,b}` and EU zones `europe-west1-{b,c,d}`, `europe-west4-{a,b,c}`, `europe-north1-{a,b,c}`.

### 4.2 Quantified Throughput & Cost Comparison (Local vs. Colab H100 vs. GCP Spot)

Estimates anchored to Round 8's empirical **172,408 worker-seconds** across **400 studies** (`n_ctx=1024, n_q=256`, median `448 s/study`, slowest RMST `~700–824 s`) and a typical **60-job Round 9 dev sweep** (~30,000 worker-seconds):

| Compute Option | vCPUs / RAM | GPUs | Est. Spot / CU Cost | Practical Concurrent Workers | 60-Job Dev Sweep Wall Time | 400-Job Sealed Sweep Wall Time | Est. Total Cost (400-Job Sweep) |
|---|---|---|---|---:|---:|---:|---:|
| **Local Host (This Machine)** | 16t (8c Xeon 6244), 376 GiB | 2× RTX A6000 (96 GiB) | **$0/hr** | 12 solo (6/track) | ~42 min solo (~83 min split) | **4 h 06 m** | **$0** |
| **Colab H100 (`a3-highgpu-1g`)** | ~26 vCPU, ~218–234 GB | 1× H100 (80 GB) | ~18.05 CU/hr (~$1.80/hr; drains 200 CU in 11 h) | ~20–22 | ~25–30 min (+sync) | ~2.2–2.5 hrs (+sync) | ~40–45 CU (~22% of monthly AI Pro) |
| **GCP `g4-standard-48` Spot** | 48 vCPU (Turin), 180 GiB | 1× RTX PRO 6000 (96 GB) | ~$1.16–$3.29/hr (avg ~$2.23/hr) | ~40–44 | ~12–15 min | ~65–75 min (~3.5×) | ~$2.40–$2.80 |
| **GCP `g4-standard-96` Spot** | 96 vCPU (Turin), 360 GiB | 2× RTX PRO 6000 (192 GB) | ~$2.45–$4.41/hr (avg ~$3.50/hr) | ~80–88 | **~8–12 min** | **~32–40 min (~6–7.5×)** | ~$1.90–$2.40 |
| **GCP `g4-standard-192` Spot** | **192 vCPU (Turin), 720 GiB** | **4× RTX PRO 6000 (384 GB)** | **~$5.60–$8.90/hr (avg ~$6.72/hr)** | **~150–170** | **~6–10 min** (straggler-bound; ~3–4 min w/ `n_fold_jobs=2`) | **~18–25 min (~10–13×)** | **~$2.20–$3.50** |
| **GCP `c3-highcpu-176` Spot** *(Best Pure-CPU Value)* | **176 vCPU (Sapphire Rapids), 352 GiB** | None (0 GPU) | **~$2.65/hr** (`us-central1`) | **~145–160** | **~8–12 min** | **~22–28 min (~9–11×)** | **~$1.00–$1.25** |
| **GCP `n2d-highcpu-128` Spot** *(Budget CPU)* | 128 vCPU (EPYC), 128 GiB | None (0 GPU) | ~$0.93–$2.21/hr | ~96–112 | ~10–14 min | ~32–40 min (~6–7.5×) | ~$0.60–$1.40 |

*Note: Spot pricing fluctuates dynamically by zone/supply and carries preemption risk (30 s notice). Any cloud batch sweep MUST checkpoint completed job files (`<case>.<draw>.<method>.json`/`.npz`) atomically to persistent disk or GCS so preemption resumes with zero lost work.*

### 4.3 Concrete Cloud Decision Rule (Do NOT Provision Yet!)

- **Stay 100% LOCAL for:**
  - All Phase 1 work (currently in progress — `adv_r9_dev` is not yet unlocked).
  - Iterative code development, unit tests, Probe 6 5-seed tabular sweeps (~3 min locally!), and small targeted debugging (`1–12` studies, ~2–10 min locally). Cold-booting a GCP VM + syncing repo + TinyOncBERT (87 MB) + Python 3.13 env takes ~5–15 min, erasing gains on short runs.
- **Burst onto ONE Ephemeral GCP Spot VM in `profile-notes` ONLY WHEN:**
  1. `adv_r9_dev` is unlocked and Track A / Track B have **large multi-draw sweeps (≥40–100+ multimodal jobs)** that would otherwise queue for 1–2+ hours locally, OR
  2. **Final frozen one-shot `adv_r9_sealed` evaluation** is ready (if Round-8-scale ~200–400 jobs: shrinks 4 h -> **~20–25 min** for **~$1–$3 total**!).
- **Which GCP Spot machine to pick when bursting:**
  - **For CPU-locked V3.5 sweeps / exact Round-8-style deterministic `adv_r9_sealed` (`CUDA_VISIBLE_DEVICES=""`):** **`c3-highcpu-176` Spot** in `us-central1-b` or `us-east1-b` (~$2.65/hr, **~2.5× cheaper** than `g4-standard-192` with ~90% of its CPU throughput!).
  - **For GPU-accelerated multimodal dev sweeps or any optional `use_neural_mil=True` GPU workload:** **`g4-standard-192` Spot** (4× RTX PRO 6000, 192 Turin vCPUs, 720 GiB RAM, ~$5.60–$8.90/hr) or **`g4-standard-96` Spot** (2× RTX PRO 6000, 96 Turin vCPUs, ~$2.45–$4.41/hr) in `us-central1-{b,c,f}`, `us-west4-{a,b,c}`, or `us-west1-{a,b,c}` (32 Spot GPU quota per region). Always use a **clean disk/clone** (do not blindly mix stale state from the terminated `oci-r1-*` disks) and delete/stop immediately upon completion.

---

## 5. Concrete Local Parallelization Plan for Round 9 (`impl-calib-r9` + `impl-support-r9`)

### 5.1 Two Critical Oversubscription Rules

1. **Pin native math/tokenizer threads to `1` on every worker** (matching `scripts/swarm/round8_factual.py`):
   ```bash
   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
          NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
          RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
          HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
          PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
   ```
   *Why:* `LightGBM`, `ExtraTrees`, `CausalForestDML`, and `_fit_residual_mlp_model` already force `n_jobs=1` / `torch.set_num_threads(1)`; leaving BLAS/OpenMP multithreaded inside parallel Python workers thrashes the 24.8 MiB L3 cache.

2. **NEVER combine study-level multiprocessing with default `n_fold_jobs=5`!**
   - `UnifiedCausalPipelineV35` defaults to `n_fold_jobs=5` (`unified_v3.py:16163`), spawning 5 `ProcessPoolExecutor("spawn")` workers per study (`unified_v3.py:12961`).
   - Running 4–6 parallel studies with default `n_fold_jobs=5` creates **20–30 processes per track** (40–60 total on 8 physical cores / 16 threads!), severely degrading wall time.
   - **Rule:** Use **one** parallelism axis at a time:
     - **Multi-study / multi-draw sweeps & Probe 6 5-seed sweeps:** set **`n_fold_jobs=1`** and parallelize across studies/seeds.
     - **Single-study interactive debugging:** set **`n_fold_jobs=5`** with **1 study process** (cuts a ~500 s multimodal study to ~120–140 s).

### 5.2 Co-Execution Resource Split (16 Logical CPUs + 2× RTX A6000)

Target **12 concurrent single-threaded Python workers total** across the machine (validated cleanly in Round 8 with 0 retries, leaving 4 logical threads for OS/NFS/auditor/pytest):

| Role | Worktree | Assigned GPU | Co-Running Worker Cap | Solo Burst Cap (Other Track Idle) | Optional Core Pin |
|---|---|---|---:|---:|---|
| **`impl-calib-r9` (Track A)** | `/data1/ken/pcori_dev/r9-impl-a` | `CUDA_VISIBLE_DEVICES=0` | **6 workers** (`n_fold_jobs=1`) OR **1 study × `n_fold_jobs=5`** | **12 workers** (`n_fold_jobs=1`) | `taskset -c 0-7` (optional) |
| **`impl-support-r9` (Track B)** | `/data1/ken/pcori_dev/r9-impl-b` | `CUDA_VISIBLE_DEVICES=1` | **6 workers** (`n_fold_jobs=1`) OR **1 study × `n_fold_jobs=5`** | **12 workers** (`n_fold_jobs=1`) | `taskset -c 8-15` (optional) |
| **`auditor-r9` / `honesty-r9` / pytest** | `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab` | CPU (or idle GPU) | **2–4 workers** (`n_fold_jobs=1`) | up to 12 workers | Unpinned |

### 5.3 `neural_device` & Fast Iteration Cadence

- **Fast iterative `adv_r9_dev` multimodal ablations:** Pass `neural_device="cuda"` with `CUDA_VISIBLE_DEVICES=0` (Track A) / `CUDA_VISIBLE_DEVICES=1` (Track B). TinyOncBERT uses `<0.25 GiB` VRAM/worker (`<3 GiB` total for 12 workers on each 48 GiB A6000), saving ~30–55 s/study (~8–12% faster end-to-end) and freeing CPU cycles for outer folds.
- **Probe 6 tabular sweeps (`d=200`, 5 seeds):** `use_neural_text=False, use_neural_numeric=False`, `n_fold_jobs=1`, 5 parallel workers -> **~3 min total** locally.
- **Query-batch invariance tests (`single vs batch == 0.0`) & Final Frozen `adv_r9_sealed`:** Keep `neural_device="cpu"` (`CUDA_VISIBLE_DEVICES=""`) to eliminate CUDA fp16 `batch_size=32` rounding drift (`~1e-5`) and match Round 8's deterministic lock.
- **Two-Stage Screening:** Screen rapidly on 1–2 draws / reduced-$n$ (`n=480, q=192`, ~2–4 min/wave on 6 workers) before launching full multi-draw `n=1024, q=256` `adv_r9_dev` checkpoints (locally or on a GCP Spot burst VM).
- **Scratch Hygiene:** Write scratch/dev outputs to `/data1/ken/pcori_dev/...` (**1.8 TiB free**), **never** `/tmp` (**98% full, 43 GiB free**), and keep `-p no:cacheprovider` on pytest.
