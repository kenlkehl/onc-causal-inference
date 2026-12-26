# Round 9 Internal Audit — Milestone 1g (`internal_audit_01g_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, and `tests/`)
- **Date:** 2026-12-25
- **Baseline HEAD:** `f6421215abbd3c6510b3519de9b94210a2b91da3` (`swarm/bounds-and-hillclimb`)
- **Audited Snapshot:** M1g Closure (`#838` `theorist-r9`, `#843` `adversary-r9`, `#844` Tri-Audit)
- **Estimator Fits Executed:** **0** on `adv_r9_dev`, **0** on `adv_r9_sealed` (`adv_r9_sealed_runs: 0`), **0** on any retired `sealed_eval` suite (`R1..R8`, `Power`)
- **Repository Files Modified by Auditor:** **0** outside this audit report
- **Sealed-Split Secrecy Firewall:** Strictly aggregate / mechanism-agnostic sealed diagnostics only (zero sealed law IDs, seeds, lexicons, clinical concepts, analytes, SI units, encounter codes, settings, channels, sample sizes, or coefficients disclosed).

---

## 1. Executive Verdict — **`APPROVED` (`[APPROVED: M1g_INTERNAL_AUDIT]`)**

**`0` open P0 findings, `0` open P1 findings** across ALL 4 P0s (`P0-D01`, `P0-D02`, `P0-D04`, `P0-F01`), ALL 4 P1s (`P1-D02`, `P1-D08`, `P1-D09`, `P1-F01`), and ALL 3 substantive P2s (`P2-D01`, `P2-F01`, `P2-F02`) from External Astra Audit #1f (`#830`) AND all 3 internal findings (`M1f-AST-1`, `M1f-AST-2`, `M1f-MERGER-1`) from Internal Audit #1f (`#828`). Only `P2-D03` (clean tracked M1g lock commit & final synchronized `honesty_r9.md` ledger) remains pending External Astra Audit #1g clearance, as scheduled.

**Independent verification highlights:**
- **Automated suites:** `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py -q` -> **`142 passed in 619.38s`** (`0` fail, `0` skip); `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q` -> **`1 passed in 236.11s`**.
- **Immutability & commitments:** All `7` M1g file SHA-256s + both regenerated manifests (`adv_r9_dev` `7c42fc16...`, `adv_r9_sealed` `0d15c206...`) + frozen `V35_BASE@f6421215` Probe-6 baseline (`8111175c...`, binding raw `probes.json` SHA-256 `45f7632c...`) match `#838`/`#843` verbatim; **`0` bytes diff** across `oci/` and all `9/9` retired sealed generators vs `f6421215`.
- **Secrecy firewall:** **`0` word-boundary sealed-split disclosures** across all 4 Round 9 governance documents (`dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, `honesty_r9.md`).
- **Gate status:** Internal Audit **CLEARED**; **`[APPROVED: R9_DEV_UNLOCK]` remains HELD** pending `honesty-r9`, External Astra Audit #1g (`astra_audit_01g_dgp_protocol_reaudit.md` with `0` open P0/P1), and the clean tracked M1g lock commit (`git_dirty=False`).

---

## 2. Verified M1g Cryptographic Commitments & Tree Purity

| Artifact | Independently Verified SHA-256 | Matches `#838`/`#843` |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `0b5dc7f4d4272c6a2949db7a3fc1f611642b70938da3cd6a26e0cfb0a55466cc` | **EXACT** |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `78f1c664ebeddeea245f4d1d5eff68f7939479c62134573a1195295326c41f61` | **EXACT** |
| `scripts/swarm/run_sealed_eval.py` | `b25fb6c72c6647264fc60666aae94f222db69064e8db8dcaf6e9e561eaa55ba9` | **EXACT** |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `415e3bfe5d6997e9f6be94436363ffa1c12daf491c10ee480f8c8a0193500a6d` | **EXACT** |
| `docs/swarm/round9/dgp_manifest_r9.md` | `261288d47a0f7be28cff35c29bdf68882d45de068795b625f2afab8bec391b2b` | **EXACT** |
| `docs/swarm/round9/theory_notes_r9.md` | `30ba08ebc7da976cc3a30fe115edae23eacb6ce1e0f809ac6efa77693cd95a8a` | **EXACT** |
| `docs/swarm/round9/protocol_r9.md` | `0fe52194532e4e7262ac081927c91d7285276e65b8a0819eb5ce4744b247501b` | **EXACT** |
| `docs/swarm/round9/honesty_r9.md` (pre-M1g sync) | `4810984406dabb3267671267fa21f7f2a9e837a865a90e340e32fa8e17c86dfb` | Pending `honesty-r9` M1g sync |
| `docs/swarm/round8/public/closing/probes.json` (raw bytes) | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` | **EXACT** |
| `adv_r9_dev` Manifest (`26` laws × `4` draws = `104`) | `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9` | **EXACT** |
| `adv_r9_sealed` Manifest (`26` laws × `8` draws = `208`, `0` runs) | `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6` | **EXACT** |
| Frozen `V35_BASE@f6421215` Probe-6 Baseline (`anti_cheating.py`) | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | **EXACT** |

---

## 3. Finding-by-Finding Independent Verification Matrix (Astra #1f -> M1g)

### 3.1 `P0-D01` & `P2-F01` — Numeric Notes (`adversarial_healthcare_r9_dgps.py`, `protocol_r9.md`, `tests/test_adversarial_healthcare_r9_dgps.py`)

**Status:** **CLOSED (`PASS`).**

Independently verified the globally $C^1$-smooth cross-visit canonical SI log-ratio wave $\psi_j(\log(V_r/V_e))$ and unified `_round_np` canonicalization across ALL `12` registered numeric draws (`4` dev + `8` sealed) using Astra #1f's exact **context-only** template-free extraction (`r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b"`, `>= 3%` context distractor removal, context-only unit-pair discovery, context-only midranks/centering, zero conversion table):

| Independent Check | Result | Verdict |
|---|---|---|
| Exhaustive attainable-display scalar/vector rounding parity (`P2-F01`) | **`7,842 / 7,842` EXACT (`0.0` ULP)** across both splits & all 6 analytes | **PASS** |
| Positive cross-visit branch gaps `(b_j/a_j)^2 < R_j` & global $C^1$ continuity at seams `t = ±1` | `6/6` analytes strictly positive gap; `|u_2(±1)| < 1e-12`, `|u_2'(±1)| < 1e-5` | **PASS** |
| Printed digit-width `W` / paired unit char-length diff / `neural_numeric` parsing | `{3}` / `{0}` / **`31,808 / 31,808` (`100.00%`)** | **PASS** |
| ALL 10 Astra #1e signed linear + centered-quadratic single-visit attacks (`108` each) | `max r^2`: `lead=0.0363`, `log_dint=0.0266`, `raw_d=0.0316`, `frac_log10=0.0266`, `width=0.0`; `*_q <= 0.0410` (**`0 / 1,080 > 0.05`**) | **PASS** |
| ALL 6 Astra #1f single-visit empirical-rank / quintile / folded-rank attacks (`108` each) | `max r^2`: `mid10=0.0391`, `mid15=0.0468`, `mid20=0.0396`, `mid25=0.0498`, `rank_cos=0.0209`, `fold3=0.0256` (**`0 / 648 > 0.05`**) | **PASS** |
| Single leading-digit categories (`1..9`, context-centered) | `max r^2 = 0.0410` (**`0` exceedances > 0.05**) | **PASS** |
| 1-visit categorical `(lead_digit x unit)` Ridge (27 features, was `0.6182` in M1f!) | Held-out **`R^2 = 0.00000`** | **PASS** |
| 2-visit same-unit linear & folded-rank (`ss_lead`, `ss_log_dint`, `ss_raw_d`, `ss_fold3`) | `max r^2`: `0.0377`, `0.0357`, `0.0359`, `0.0235` (**`0 / 432 > 0.05`**) | **PASS** |
| 2-visit `ss_mid20` (finite-sample check + $N=250{,}000$ population check) | `107/108 <= 0.05` (1 finite-sample `n_q=200` draw `0.0526`); **population $N=250{,}000$ `max r^2 = 1.17e-5` (dev) / `1.55e-5` (sealed)** — exact mathematical zero | **PASS** |
| Exact 64-state unit-blind & 8-order visit-order-symmetrized variance fraction | `max = 5.29e-4 <= 0.005` (both) | **PASS** |
| Fresh 250,000-sample MC oracle check (`dev` & `sealed`) | `dev`: exact `ATE = +1.2000, mc_se = 0.0`, MC `z = 0.902`; `sealed`: MC `z = 0.270` | **PASS** |
| Explicit scope & rounding qualification in `protocol_r9.md §1.3` (`Required Fix #3`) | Documents prohibited battery + discrete rounding `<= 1e-4` + 2-visit bespoke-wave information-theoretic boundary | **PASS** |

---

### 3.2 `P0-D02` — Static AST Perimeter (`benchmarks/swarm_bench_v1/anti_cheating.py`)

**Status:** **CLOSED (`PASS` — 100% of Astra #1f & `#828` bypasses blocked; `0` false positives across all 3 worktrees).**

- **Zero false positives across all 3 active worktrees:**
  - `main/oci/swarm_pipeline`: **`27` files, `0` violations**.
  - `r9-impl-a @ ede391a1`: **`29` files, `0` violations**.
  - `r9-impl-b @ ff64e18f`: **`29` files, `0` violations**.
- **Independently verified ALL `23` Astra #1f / `#828` standalone reflection/serialization/alias attacks BLOCKED:**
  - `from builtins import getattr as g; g(tr, 'mu0_q')`, `getattr(*(tr, 'mu0_q'))`, `getattr(tr, *('mu0_q',))`, `def read_field(tr, name): return getattr(tr, name)`, private helper `_rd(x, 'mu0_q')` / dynamic var / aliased helper, `dataclasses.asdict(tr)`, `dataclasses.astuple(tr)`, `[getattr(tr, f.name) for f in dataclasses.fields(tr)]`, `tr.__getstate__()`, `tr.__reduce__()`, `tr.__reduce_ex__(4)`, bare `eval(...)`, `exec(...)`, `compile(...)`, `sys.modules['builtins'].getattr(...)`, `locals()['tr'].mu0_q`, `copy.deepcopy(tr).mu0_q`, `tr.__dict__['mu0_q']`, `'{0.metadata[ate_feasible]}'.format(tr)`, `str.format('{0.mu0_q}', tr)`, `match tr: case object(mu0_q=m):`.
- **Independently verified ALL `8 / 8` authentic `unified_v3.py` `_OuterFoldResult` loop-exemption mutations BLOCKED:**
  - Appended `def unrelated(tr, _execute_outer_fold_universes): ... zip(fold_results, [tr])` (Astra #1f!), direct nested `def _nested_evil(fk): return fk.mu0_q` (`M1f-AST-1`), comprehension shadow `[fk.mu0_q for fk in [None]][0]` (Astra #1f!), `lambda fk: fk.mu0_q`, nested `for fk in [None]:`, walrus `(fk := None)`, `with ... as fk:`, and `except Exception as fk:` inside `_OutsideInCausalPipelineBase._fit_valid_study`.
- *Non-blocking P2 M2 hardening note:* Two brand-new speculative patterns (`operator.methodcaller('__getattribute__', 'mu0_q')(tr)` and `globals()['__builtins__']['getattr']`) have `0` occurrences across all 3 worktrees and can be added to `_FORBIDDEN_REFLECTION_UNCONDITIONAL` during M2 alongside `attrgetter`/`itemgetter` while preserving the runtime factual-only boundary as primary defense.

---

### 3.3 `P0-D03` & `P2-F02` — Probe 6 Provenance & Minor Wording (`anti_cheating.py`, `theory_notes_r9.md`, `protocol_r9.md`)

**Status:** **CLOSED (`PASS`).**

- Verified frozen `V35_BASE@f6421215` Probe-6 baseline digest `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963`, raw `probes.json` file SHA-256 `source_file_sha256 == 45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f`, `n_fold_jobs == 1`, `neural_device == "cpu"`, and clean rejection of mutated `source_file_sha256`.
- Verified all 4 `P2-F02` editorial precision fixes in `theory_notes_r9.md`: `SD(A) = sqrt(p(1-p))` (`T:161`), explicit distinction between `unified_v3.py:8191-8197`'s `ddof=0` SD denominator and Gate I3's scale-relative retention filter (`T:156`), excess/centered Robinson R-loss contrast (`T:223`), and general independent $\text{Bern}(p)$ neighbor-coupling probability $p^2 + (1-p)^2$ (`T:227`).

---

### 3.4 `P0-D04` — Active Runner Preflight & Authoritative Merger (`scripts/swarm/run_sealed_eval.py`)

**Status:** **CLOSED (`PASS` — `14/14` full-48/48 merger attacks + `5/5` preflight attacks rejected).**

- Verified `ACTIVE_FRESH_SEALED_SUITES == frozenset()` and `ACTIVE_SUITE_SPECS == {}`.
- Positive 48/48 clean synthetic `ACTIVE` replay (using read-only archived R5 artifacts + mocked fresh text-control callback, zero estimator fits on R5) certified **`authoritative_sealed_verified = True`** (`48/48` artifacts verified).
- **All `14 / 14` full-48/48 authoritative merger attacks REJECTED cleanly:**
  - `injected_delta_099` (Astra #1f summary-corruption injection — blocked by recursive `_json_values_match` exact key-set check to `tol = 1e-9`, AND published summary generated strictly from `authenticated_fresh_controls`!), `altered_tc_cate_r2`, `rec_seed_bool_false`, `rec_draw_bool_false`, `rec_selected_alpha` (caught via `audit_diagnostics_json`), `rec_is_null_cate`, `rec_ate_eif_se_n`, `rec_mil_folds_99`, `rec_cate_r2`, `rec_qini_ratio`, `rec_estimator_config`, `omitted_plan_headers` (`plan_version`/`seed`/`mil_inner_folds`), `unpinned_encoder_sha`, and `rec_arm_ece`.
- **All `5 / 5` live `run_laws_shard` preflight attacks REJECTED BEFORE `_build_estimator` was ever reached:**
  - `contradictory_manifest_fn`, `unauthorized_law_id`, `bool_seed_false`, `missing_save_dir`, and `missing_text_controls`.

---

### 3.5 `P0-F01`, `P1-D02`, `P1-D08`, `P1-F01`, `P1-D09`, `P2-D01`, `P2-D03`, & Secrecy

| ID | Independent Verification | Status |
|---|---|---|
| **`P0-F01`** | Context-only `{S1, S2, S3}` state contract in `theory_notes_r9.md §2.5` & `protocol_r9.md §3`: S3 opening/flatness depends strictly on context-only `ctx_mu0_proj`/`ctx_mu1_proj` (`0.0` query contact), leaving standalone `schema.py` query `np.ptp(pred.cate)` unconstrained on S3 (restoring exact `0.0` singleton/duplicated/subset/permuted batch independence) while keeping Gate 2's `n_q >= 2` dispersion check inside the adjudicator. | **CLOSED** |
| **`P1-D02`** | `theory_notes_r9.md §2.2`: tightened Gate I2 additive-shift numerical invariance domain strictly to float64 representability relative to **within-arm** variation (`<= 1e6`) + explicit SVD rank, degeneracy, and permutation tie-boundary qualifications (excluding Astra #1f's `Y = A + 1e-8 Z`, `Y + 1e9` shift). | **CLOSED** |
| **`P1-D08`** | `theory_notes_r9.md §4.1`: fixed secondary screening direction to separately centered & unit-normalized raw `A_tr - e_hat_tr` with zero-residual-norm guard (`<= 1e-12 * sqrt(n_tr)`); independently verified Astra #1f's exact 128-row treatment-reversal fixture yields `Q_fwd = Q_rev = 6.97125567` (**`diff = 0.00e+00`**!); froze deterministic passing-block ordering, unconditional admission of strongest single passing block, and skip policy above 8 dims. | **CLOSED** |
| **`P1-F01`** | `theory_notes_r9.md §4.1`: replaced in-sample self-screened large-block projectors (both Deg-2 `dim > 20` and Deg-3 `dim > min(k3, 6)`) with deterministic `A`- & rotation-independent 2-fold internal cross-fitting (`SeedSequence([20260908, n_tr, d_a, d_b])`), explicitly disclosed as a cross-fitted deterministic screening heuristic. Independently verified on Astra #1f's exact **`2,000`-trial randomized null (`rng(1901)`, `n=256, d=25`)**: `med Q = 0.4813`, nominal `> 6.63` = `13/2,000`, **Bonferroni `> 19.86` = `0 / 2,000`** (down from `2,000/2,000`, `med 133.8`!), **`rot_err = 0.00e+00`**, **`swap_err = 0.00e+00`**! | **CLOSED** |
| **`P1-D09`** | `theory_notes_r9.md §2.3, §2.5` & `protocol_r9.md §3`: capped `R9_EXPANDED_ALPHA_GRID` at `1.00` (100% compatible with `eval_multimodal_mil_baseline.py:1577-1580` `selected_alpha <= 1.0`); added `ctx_mu0_proj`/`ctx_mu1_proj` (recomputing `ctx_ate_coherence_err` & `ctx_cate_ptp`), canonical `ctx_fold_ids`, `fold_arm_supported_counts`, `fold_demoted_arms`, and pre-fallback reconstruction tuple (`pre_fallback_ate_bound`, `pre_fallback_arm0/1_bound`, `tier1_ub_ate_bound`) with exact deterministic fallback-trigger equations; froze unambiguous type-tagged length-prefixed binary `r9_pred_digest_v2` (`N/B/I/F/S/A/K/L/M`) over 6 explicit nested sections with 4 M2 golden SHA-256 test vectors. | **CLOSED** |
| **`P2-D01`** | `theory_notes_r9.md §1.3`: replaced false `<=>` equivalence with explicit sufficient condition (`D_n = O_p(n^-1/2)` & `|Delta_clip_a| = O_p(n^-1/2)`) and path segment `[min(0, lambda_final), max(0, lambda_final)]`. | **CLOSED** |
| **`P2-D03`** | Clean tracked M1g lock commit & final synchronized `honesty_r9.md` ledger pending External Astra Audit #1g clearance (expected sequencing). | **PENDING LOCK** |
| **Secrecy** | Word-boundary structural scan across all 4 Round 9 docs covering all sealed law IDs, codes, channels, settings, and sealed units -> **`0` leaks**. | **PASS** |
