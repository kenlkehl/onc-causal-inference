# Round 9 Milestone 1c Internal Re-Audit Report (`internal_audit_01c_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, `tests/`)
- **Audit Date:** 2026-12-25
- **Audited M1c Commitments:**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `43822a88a14c5ec9305fba7bfe6367ecdae66130bc1f49e7f4199b6e6d2dd59f`
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `bfb1e701f31e25b6061e7b9b83e424e736439d1a6774ad0771f8a2c6c6129289`
  - `scripts/swarm/run_sealed_eval.py`: `b2d84f846690d643c50aa72fd8fc676b26334f660a794d122e53582da60f5f60`
  - `compute_r9_dev_manifest()["manifest_sha256"]`: `5a5738cef2834b027cdb07dc0bc5f4cc7d1496c82afdd21beea32fc64ae14ddd` (`26` laws × `4` draws = `104` dev studies)
  - `compute_r9_sealed_eval_manifest()["manifest_sha256"]`: `e4110f18b7587b6d7e2d6af761d083ce905379fb87bd8807d197b05b68396efb` (`26` laws × `8` draws = `208` sealed studies)
  - `docs/swarm/round9/{theory_notes_r9.md, protocol_r9.md, dgp_manifest_r9.md, honesty_r9.md}`
  - `tests/test_adversarial_healthcare_r9_dgps.py`
- **Audit Mode & Secrecy Compliance:** Strictly read-only, **ZERO estimator fits** on `adv_r9_dev`, `adv_r9_sealed`, or any retired sealed suite (`R1..R8`, `Power`). `adv_r9_sealed_runs: 0`. All sealed values below are strictly aggregate diagnostics (Standing Sealed-Split Secrecy Firewall).

---

## 1. Overall Verdict: **PASS (`[APPROVED: M1c_INTERNAL_AUDIT]` — `0` Open P0/P1 Findings)**

All remaining and newly discovered findings from External Astra Audit #1b (`P0-R01`–`P0-R09`, `P1-R01`–`P1-R10`, `P2-R01`–`P2-R06`) — plus all prior M1/M1b findings — have been independently verified closed. `auditor-r9` clears Milestone 1c for `[APPROVED: R9_DEV_UNLOCK]` pending concurrent clearance from `honesty-r9` and External Astra Audit #1c (`astra-bridge-r9`), plus a clean tracked M1c lock commit.

---

## 2. Independent M1c Verification Matrix (`52` Laws, `0` Estimator Fits)

| Audit Check | Closed Findings | Result | Independent Live Evidence |
|---|---|---|---|
| **Full M1c Unit & Anti-Shortcut Suite** | All generator/guard tests | **PASS** | `tests/test_adversarial_healthcare_r9_dgps.py`: **`142 passed in 441.10s`** (`0` failed, `0` skipped), including pinned **35** unique local tokenizer inventory |
| **Independent $N=250{,}000$ MC Oracle Audit** | All `52` laws (`26` dev + `26` sealed) | **PASS** | **`0` issues**: `max \|mc_ate - ref.ate\| / scale = 0.00304`; exact analytic ATEs (`mc_se = 0.0`) on `f5_negctrl_highdim_strong_iv`, `f5_negctrl_highdim_rct`, and `f6_wide_cont` |
| **Encounter Shortcut Battery (`P0-R01`)** | `P0-R01` | **PASS** | `f5_multiwin_positivity` 90d total + `available_day=None` + dual-system AUROC collapsed `0.756 -> 0.4397 (dev) / 0.4784 (sealed)`; `f1_crossing_rmst` `available_day=None` AUROC collapsed `0.807 -> 0.4578 / 0.5116`; `f3` `dx`-only & `proc`-only pair-presence AUROC **`0.5000 / 0.5000`** on both splits |
| **Numeric Notes Shortcut Battery (`P0-R02`)** | `P0-R02`, `M1-A2` | **PASS** | Unit-blind leading-digit sum `prop R^2` collapsed `0.4865 -> -0.0211 (dev) / -0.0051 (sealed)`; leading-digit 4-vec `R^2 = -0.0214 / -0.0167`; BoW `Tfidf+Ridge` `prop/mu0/ite R^2` all `<= -0.0356` (zero!); TinyOncBERT full-note token-length `prop R^2 = -0.0219 / -0.0020` |
| **35-Tokenizer Parity, 4-Gram & Semantic Transfer** | `P0-R03`, `P0-R04`, `M1-A1` | **PASS** | `0` isolated, per-word-vector, **all-10-fillers both-orders**, and 3-state `c5` mismatches (independently verified incl. `Inkling-2-Mini` `7f332727f9a3`, `Nemotron-3.5-Super-VL` `d0432ad8b1c2`, and `stage/v20/hub` `0614fe83cada`; all `35/35` pinned & green in pytest); **`0`** cross-sentence rendered 4-gram overlaps vs all 28 prior benchmark files (incl. `tier2b_locked.py`); frozen `TinyOncBERT` `CTX->Q` `min_all = 0.9722 (dev) / 1.0000 (sealed)`, `min_local = 1.0000 / 1.0000` |
| **Secrecy Firewall & Retired Suite Immutability** | `P0-R04`, `P0-06` | **PASS** | **`0`** sealed-token leaks across all 4 Round 9 docs (`dgp_manifest_r9.md`, `honesty_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`); **`0` mismatches** across `9/9` retired generator SHA-256s (`R1..R8`, `Power`) |
| **Anti-Cheating AST, NaN-Safe Probes & Runner** | `P0-R08`, `P1-R10` | **PASS** | `oci/swarm_pipeline` AST: **`0` violations**; **`26/26`** sealed law IDs blocked (lower & upper); all-NaN mock estimator explicitly **REJECTED** on both affine (`include_negative=True`) and swap probes (`_safe_max_finite`); `run_sealed_eval.run_laws_shard` rejects `adv_r1_sealed`, `adv_r5_sealed`, `adv_r8_sealed`, and locked `adv_r9_sealed` even with `allow_retired_regression_only=True` |
| **Sharp-Bound Reversal & Schedule Endpoints** | `P0-07`, `P2-R04` | **PASS** | Recomputed reversal errors across all `4/4` structural walls: **`sharp_err = 0.0`**, **`sched_err = 0.0`**, **`manski_err <= 1.11e-16`** |
| **F5 Operational Traps & 6 Negative Controls** | `P1-R01`, `P1-R02`, `P1-06` | **PASS** | `f5_ess_collapse`: `12/12` draws raw ESS `<= 9.93`, leave-1-out ESS `<= 8.96`, ratio `<= 0.0794`; `f5_negctrl_sparse_rmst`: `min G(H) = 0.1199 / 0.1394` (`in [0.06, 0.14]`), `min_arm_horizon_surv >= 79`; `f5_negctrl_highdim_strong_iv`: `naive_bias = 0.0, mc_se = 0.0, ate_feasible = True`; `f5_negctrl_small_n_valid`: `min_arm >= 13` across all `12/12` draws |
| **Theory & Protocol Closure (`#754`, `#761`)** | `P0-R05..P0-R09`, `P1-R03..R09` | **PASS** | Verified `protocol_r9.md` synced to `26` laws/split (`104/208` studies, `0/168` identifiable sealed draws, `G(H) in [0.06, 0.14]`, `P0-R02` wording aligned), Gate 4 zero-width loophole closed via $W^*$-normalized endpoint bounds + non-degeneracy + Jaccard $\ge 0.60$, `P0-R05` Rao–Blackwellized Gate I3/I4 arbitration, `P0-R06` outer-training-only demotion & RMST oracle alignment, and `P0-R07` exact Newcombe–Wilson/Clopper–Pearson sparse-boundary CIs |

---

## 3. Disposition

**PASS — `[APPROVED: M1c_INTERNAL_AUDIT]` (`0` Open P0/P1 Findings).**
Ready for concurrent clearance from `honesty-r9` (incl. `P2-R06` ledger sync) and External Astra Audit #1c (`astra-bridge-r9`), followed by clean M1c lock commit and `[APPROVED: R9_DEV_UNLOCK]`.
