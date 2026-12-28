# Astra — Round 10 Audit #1e: Milestone 1e Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `c144396069f35340ef7883e7d93d0a506a6115e0`**

## Executive Gate 1e Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active.**

All **12/12 artifact and manifest commitments matched**, all **81/81 requested pytest cases passed**, all **57/57 isolated test-function selections passed**, and all **52/52 independently interrupted synthetic archives** in the requested and expanded recovery matrices completed and passed both verification modes.

The M1e remediation is substantial. Every specifically requested Audit #1d scoring mutation now fails closed under the ordinary authenticated inputs.

Independent verification nevertheless identified three remaining M1-level findings.

1. **P0-03 — Production oracle authentication makes successful adjudication impossible.** All 24 regenerated structural-wall draws legitimately have infinite EIF standard errors. The production serializers encode that evidence as `null`, while the new canonical oracle comparison rejects both the serialized and original representations. An otherwise passing scorecard consequently changes from `11111` to `00000` on both profiles. This failure is reproducible without modifying any prediction.
2. **P0-01 — The exact invariant-information contract remains mathematically inconsistent.** The registered numerical defenses pass. Several displayed generating sigma-algebras are nevertheless proper subalgebras of the simultaneous fixed-point sigma-algebras to which the protocol assigns them. The sixth class is a neutral event without a specified global involution. The substantive conditional-mean arguments survive, but the claimed exact permission boundary requires correction.
3. **AUD10-M1E-P1-01 — The production sealed worker has an uncovered interruption window before ledger recording.** A published prediction without its job JSON is requeued and can be overwritten. A published prediction and job JSON without the individual commitment persistently prevent recovery. Both states arise from ordinary process termination during the production publication sequence.

The second and third findings are independently material to the requested mathematical and one-shot custody contracts. The first finding alone requires withholding development unlock.

### Consolidated severity

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 development-unlock blockers | **2** | **1** | 0 |
| Secondary pre-M3 hardening | 0 | 0 | **4** |
| **Total distinct open findings** | **2** | **1** | **4** |

The production EIF defect affects both P0-03 and P1-03 and is counted once. The newly identified worker-publication defect is separate from the successfully repaired M1b-03 progress and turnover matrix.

**All 13 previously closed findings retain their scoped closures.** `AUD10-M1D-P2-01` also closes.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `c144396069f35340ef7883e7d93d0a506a6115e0` |
| M1d ancestor | `4644f7654b2abad24902314512fdba5f06d6e406` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1e `git diff … -- oci` | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other files created, modified or deleted under `/data1/ken/pcori_dev/` | **0** |
| Python | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claims | **0 / 0** |
| Production sealed claim registry | Absent at final inspection |
| Prohibited prose-suite access | **0** |
| Sealed-specific disclosures in this report | **0** |
| Pytest cache | `/tmp/pytest_astra_r10_m1e` removed, absence verified |
| Independent synthetic custody archives | Disposable `/tmp` directories, removed after testing |

The previous external audit's SHA-256 independently reproduced as `f680ffcd4faa36d4ba6e7abf48e1797123a0affd7055b7d936afa7edd8515462`.

I reviewed the M1d report and the 12-file remediation delta comprising 3,596 insertions and 341 deletions.

The read-only sandbox required elevated execution for temporary-directory creation by pytest, synthetic archive writers and an offline Python dependency. Those executions used `/tmp` for temporary storage. No audited workspace changes were made.

### 1.1 Test execution

| Execution | Result |
|---|---:|
| Combined adjudicator and sealed-runner pytest | **81/81 passed** |
| Isolated adjudicator test-function selections | **36/36 passed** |
| Isolated sealed-runner test-function selections | **21/21 passed** |
| Total isolated `-k` selections | **57/57 passed** |
| Regenerated and validated factual studies | **360/360** |
| Law-level reproducibility and query-prefix checks | **60/60** |
| Capture-shift full/prefix distinctions | **12/12** |
| Numeric control transformations | **72/72** |
| Complete production numeric parser checks | **290,880/290,880** |
| Requested single interruptions | **9/9** |
| Requested ordered interruption pairs | **9/9** |
| Combined progress and turnover interruptions | **16/16** |
| Additional mid-Phase-1 interruptions | **18/18** |
| Verification calls across the 52 recovered archives | **104/104** |
| Negative custody checks | **18/18 rejected** |
| Sealed `--dry-run-plan` | Successful, 768 planned jobs |

The combined pytest execution completed in 255.56 seconds. Every pytest invocation used the prescribed cache directory.

I separately exercised non-fitting portions of the generator tests, including the mathematical, parser, numeric-screening, reversal, reproducibility and reference-verification checks. Fitted scientific-performance assertions were deliberately excluded.

---

## 2. Artifact and manifest commitments

### 2.1 File commitments and citation key

I independently hashed the working-tree files and verified byte equality with their corresponding pinned Git objects.

The abbreviations below identify repository-relative files throughout this report.

| Ref | Artifact | Recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `75f38873ddc0689fdea98229f6f9e6d9189dc02f27cea6c63d12b44ca9d604d7` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `133e76bd973c71fcf41cc62101397a39b94f549ab93bf52020695cfa7e088100` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `d58e67b78c0170f6cc9d07b227717bcf695ef1a2d0ac7f687a191d3bbfc65f96` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `4131435fba274deec119c0db09cdfffd664e0110ceb772e450ee92831ff468ee` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `81cd7f96e472af5132e0c96d35520cc8c76c1fe8bd856a7160310b32b9c808ac` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `2e25ccc215b58e76b407ec5d297bdc306d391b8aeec1a502245cebf2154530f6` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `0bc83722821b6dd8d35f1ada73d5982c1f449aef90514b9771632ac7b40ba02c` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `4f328d88f5ee3d44d10f46dea6b0a0db27bcf151dca99b707d39905d57cc13a1` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |

### 2.2 Live manifest commitments

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both canonical JSON payloads independently reproduced their returned SHA-256 values. Both vocabulary commitments matched the manifest documentation.

The two live manifests remain bit-identical to the M1c and M1d commitments.

### 2.3 Executable generator immutability

The generator diff consists of nine inserted and five removed lines within the `_eval_numeric_law` documentation string.

I parsed the M1d and M1e Git blobs independently, removed only that function's documentation-string node from each AST and compared the complete resulting AST dumps.

| Check | Result |
|---|---|
| Documentation strings differ | Confirmed |
| Executable AST equality | **Exact** |
| Shared normalized AST SHA-256 | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Generator behavioral changes identified | **0** |

D:2314–2343,4240–4320. M:21–30.

**Artifact and manifest commitment verdict — 12/12 PASS.**

---

## 3. Complete nine-item Audit #1d remediation disposition matrix

Each disposition assesses the original M1d item. Residual issues whose demonstrated impact is confined to secondary pre-M3 hardening are distinguished explicitly.

| ID | Severity | Disposition | Independent evidence |
|---|---|---|---|
| **P0-01** | P0 | **PARTIAL** | All requested numerical sentinels and symmetry checks pass. Six exact-grid recoverability checks pass. The protocol still conflates three proper generating subalgebras with global fixed-point sigma-algebras and leaves the sixth global class undefined. P:45. M:64. D:2314–2343. T:1268–1390,1592–1669. |
| **P0-03** | P0 | **PARTIAL** | The copied-baseline, JSON-number, metadata, tiny-perturbation, oracle-substitution and Git-object attacks all fail on both profiles. Genuine M1e HEAD passes. However, **24/24** real structural-wall oracle records fail canonical authentication. Both passing profiles become `00000`. R:3894–3958,4235–4339,4469–4495,4600–4635. S:688–738,1775–1809. |
| **P1-03** | P1 | **PARTIAL** | All **22/22** requested profile-specific mutations fail. The unconditional positive-finite EIF requirement independently rejects all eight development wall releases in a no-fit producer/consumer experiment. This shares the P0-03 root cause. R:2796–2805,2836–2858,2952–2976,4667–4705. J:2872–2902. |
| **P1-04** | P1 | **PARTIAL — pre-M3 residual** | All ten requested strict-state mutations fail for both strict variants on both profiles, **40/40**. Legacy collapsed-query routing succeeds. A one-ULP strict S2 ATE discrepancy still passes score-only validation in **4/4** constructions. R:1643–1684,2850–2858,3141–3232. J:2904–3003. |
| **P1-05** | P1 | **CLOSED** | Joint query-dimension and mask shortening fails `00000`. Contradictory absent-CI evidence and all four infinite wall-summary mutations fail Gate 4 on both profiles, **12/12** rejected. R:3484–3528,3583–3641,4253–4285,5590–5612. |
| **P1-06** | P1 | **CLOSED — pre-M3 structural note** | Fabricated full and prefix expectations rejected against synthetic and genuine law authorities. All four profile-specific contradictory drift summaries yield `11110`. Prefix identity is bound into production and full-rescore checkpoint digests. Structural-only loading has a narrower residual weakness. R:826–843,2089–2102,2321–2348,3995–4028. S:1580–1593,4570–4650. |
| **P1-07** | P1 | **CLOSED** | Four single-missing-job subgroup constructions reconcile. Nine-job metadata attacks preserve independent counts. Malformed list JSON produces structured `SealedVerificationError`. R:4383–4438,6260–6282. S:3496–3601,3665–3695,3862–3871,4045–4052. |
| **P1-08** | P1 | **PARTIAL — pre-M3 residual** | All six requested disk-manifest attacks rejected. Incorrect candidate trees and configurations rejected under normal evidence. Coordinated caller-supplied provenance and removed run metadata retain synthetic promotion in additional cases. R:2351–2432,3804–3822,4469–4495,6492–6523,7312–7332. |
| **M1b-03** | P1 | **CLOSED — supplied recovery scope** | **9/9** single, **9/9** ordered pairs, **16/16** combined and **18/18** mid-Phase-1 cases complete successfully. All **104** verification invocations pass. An additional earlier publication-window failure is registered separately. S:2445–2570,2835–2997. K:2396–2488,2590–2871. |

The table preserves the original severity labels for traceability. The consolidated register in §10 counts distinct remaining defects according to their demonstrated impact.

---

## 4. P0-01 — Numerical information boundary and sentinel verification

**Disposition — PARTIAL**

### 4.1 Audit of all seven M1d §4.8 corrections

| Required correction | M1e result |
|---|---|
| Explicit multi-role excluded information classes | **Partial.** Simultaneous involutions and the matching-unit caveat are present. Exact sigma-algebra identities remain inconsistent. |
| Replace the lossless-bijection claim | **Pass.** Many-to-one recovery is explicitly stated and independently verified across all six role-specific grids. |
| Specify the significant-digit operator | **Pass.** Leading-significand truncation and base-10 exponent are explicit. |
| Restrict empirical collapse claims and distinguish sampling scales | **Pass.** Constant scalar diagnostics, retained raw width variation, undefined Pearson correlation, null and non-null sampling scales are distinguished. |
| Register signed raw-gap and retained-column diagnostics | **Pass with coverage qualification.** The requested diagnostic and ablations are present. Four explicit pairwise diagnostics are registered. I independently expanded coverage to the remaining information classes. |
| Classify reduced-column physical-information proxies | **Pass.** The categorical, three-column mixed and reduced-column raw-gap diagnostics are explicitly permitted. |
| Recommit documentation and tests and preserve scientific commitments | **Pass.** All submitted hashes match, executable ASTs coincide and both live manifests reproduce. |

P:45. M:64. D:2332–2343. T:1253–1390,1592–1669.

### 4.2 Independent population and finite-draw results

I independently constructed the scalar diagnostics from displayed measurements and unit-assignment indicators, using separate audit randomness for the population calculations.

For each numeric law, the population screen used 250,000 rows. Each diagnostic was compared with all three registered oracle targets across all three measurement roles.

The finite-draw calculations used the actual rendered measurements extracted from the factual studies and both runtime transformations.

| Diagnostic | Population maximum \(r^2\) | Context maximum \(r^2\) | Query maximum \(r^2\) |
|---|---:|---:|---:|
| Cyclic categorical transition | 0.287325 | 0.348057 | 0.421758 |
| Three-column mixed interaction | 0.469231 | 0.537464 | 0.603691 |
| **Two-column \(F_{\rm raw}\)** | **0.133500** | **0.152434** | **0.180467** |
| Two \(F_{\rm raw}\) symmetry ablations | 0.00003397 | 0.011852 | 0.046184 |
| Four registered retained-column interactions | 0.00003203 | 0.012134 | 0.043165 |
| Seven previous ablations | 0.00003463 | 0.016851 | 0.081767 |
| Three additional invariant controls | 0.00002529 | 0.009200 | 0.069925 |

The independently evaluated reduced-column proxy was

\[
F_{\rm raw}
=
\operatorname{sign}(\mathrm{tf\_width\_raw})
\operatorname{sign}(\mathrm{tf\_ss\_raw\_lin})
\mathbf 1\{|\mathrm{tf\_ss\_raw\_lin}|<1\}.
\]

Its population maximum remains below the specified 0.20 ceiling.

Both ablations exhibit their claimed symmetries. The width-removed statistic is invariant under unit complementation. The sign-removed statistic is invariant under the specified conditional display exchange.

| Invariant battery | Population comparisons passed | Finite-draw comparisons passed |
|---|---:|---:|
| Previous seven ablations | 378/378 | 4,536/4,536 |
| Two new raw-gap ablations | 108/108 | 1,296/1,296 |
| Four registered pairwise interactions | 216/216 | 2,592/2,592 |
| Additional invariant checks | 162/162 | 1,944/1,944 |
| **Total** | **864/864** | **10,368/10,368** |

All population comparisons satisfy the 0.001 screening ceiling. All finite-draw ablation comparisons satisfy the applicable 0.05 context and 0.085 query ceilings.

The separate original 58-family battery also passed the non-fitting three-tier checks, including its tighter individual-comparison ceiling.

The four prominently registered pairwise expressions at T:1273–1276 directly exercise classes 1, 2 and 4. My additional checks exercised punctuation-and-unit information and both single-visit directions. The repository should retain this expanded coverage explicitly if it continues to describe its registered pairwise battery as spanning every class from 1 through 5.

### 4.3 Runtime-control results

| Diagnostic | Digit-blind scalar | Randomized population maximum \(r^2\) | Randomized context maximum \(r^2\) | Randomized query maximum \(r^2\) |
|---|---|---:|---:|---:|
| Cyclic categorical transition | Constant zero | 0.00004816 | 0.028619 | 0.072924 |
| Three-column mixed interaction | Constant zero | 0.00004179 | 0.017249 | 0.066346 |
| Two-column \(F_{\rm raw}\) | Constant zero | 0.00002039 | 0.011400 | 0.043206 |

Independent checks confirmed:

- **162/162** randomized population comparisons passed.
- **1,944/1,944** randomized finite-draw comparisons passed.
- All three blinded scalar diagnostics were identically zero across **234/234** population and finite-draw role/partition checks.
- The raw width diagnostic retained variation across those same **234/234** checks.
- All **72/72** transformations preserved factual study identity, treatment and observed outcomes.
- All transformed text differences were localized to the intended measurement spans.
- Each applicable randomized measurement pool preserved its multiset.
- All **290,880/290,880** factual measurement spans passed production recognition and canonical-value reconciliation.
- Both word-based and whitespace-based context/query four-gram intersections were empty across **36/36** numeric draws.

The distinction between scalar collapse and retained raw unit-direction information is correct.

The revised sampling terminology is also correct under the usual finite-moment and nondegeneracy conditions. Under a population null, squared sample correlation is \(O_p(n^{-1})\). For fixed nonzero population correlation, its deviation from the population squared correlation is generally \(O_p(n^{-1/2})\).

### 4.4 Exact recovery and simultaneous symmetry checks

I enumerated the attainable display-pair grids and checked recovery using reduced integer ratios, signed display gaps and the corresponding floating-point stripped-log differences.

| Check | Result |
|---|---:|
| Exact rational-grid recoverability | **6/6 passed** |
| Float64 tuple recoverability on the enumerated grids | **6/6 passed** |
| Common-rescaling counterexamples to reverse uniqueness | **6/6 confirmed** |
| Leading-significand and exponent interpretation | **6/6 passed** |
| Joint additive columns under \(\tilde\tau_4\) | **648/648 byte-identical** |
| Joint same-sign columns under \(\tau_2\) | **396/396 byte-identical** |
| Simultaneous target-reflection checks | **30/30 passed** |
| Maximum absolute centered-response discrepancy | \(5.60\times10^{-12}\) |

The independent joint-feature experiment used 8,192 rows per numeric law and separately reconstructed all registered feature columns.

The many-to-one description correctly handles the common decimal rescaling counterexample from Audit #1d. The matching-unit caveat also correctly acknowledges that zero unit direction does not recover the common absolute assignment.

The independent numerical smoothness, canonicalization, analytic-reference and treatment-reversal checks passed. The six-lock wave remains even under whole-visit exchange.

**No new generator behavior, empirical shortcut breach or oracle-wave defect was identified.**

### 4.5 Remaining mathematical defect — Fixed-point sigma-algebras

P:45 defines the excluded classes as

\[
\mathcal F_m
=
\{E\in\mathcal B(\Omega):\tau_m^{-1}(E)=E\}.
\]

It then presents several explicit generated sigma-algebras under those class names.

For a single simultaneous involution acting across multiple roles, those displayed generated fields are generally smaller than the complete invariant field.

I verified strict inclusion by constructing finite-state witnesses independently for each of the following three classes.

| Class | Invariant information omitted by the displayed generator |
|---|---|
| \(\mathcal F_1\) | An early-visit decimal indicator is unchanged when only the recent decimal indicators flip. The stated decimal-blind generator omits it. |
| \(\mathcal F_2\) | Equality of early unit assignments between two roles is preserved by simultaneous unit complementation. Role-local unit-agreement indicators do not determine it. |
| \(\mathcal F_3\) | Relative orientation of two non-tied mantissa pairs is preserved when both pairs reverse simultaneously. Separate unordered pairs do not determine that relative orientation. |

For example, consider the event

\[
E=\{U_{1,e}=U_{2,e}\}.
\]

Simultaneous complementation preserves \(E\). Two configurations can have identical displayed values and identical within-role unit-agreement indicators while differing in \(E\). Consequently, the displayed class-2 generating field cannot equal the entire simultaneous fixed-point field.

An analogous class-3 witness is

\[
\mathbf 1\{
(M_{1,r}-M_{1,e})(M_{2,r}-M_{2,e})>0
\}.
\]

This remains unchanged when both mantissa pairs reverse, while separate unordered pairs discard the relative orientation.

The class-6 issue is distinct. The all-matching-unit neutral event describes a restricted subspace. It does not, by itself, specify a global sigma-algebra or a global measure-preserving involution.

There is also an overlap in the named transformations. The recent-decimal transformation used for class 1 coincides with the transformation fixing the early-visit class. Their complete fixed-point fields therefore coincide even though their intended observable feature sets differ.

**Scientific consequence.** The centered conditional-mean-zero proof remains valid for the genuine invariant fields and their subfields. The ambiguity affects the exact classification of which engineered statistics fall inside the formally excluded information boundary.

This is material because P:45 expressly makes non-membership in every excluded field the permission criterion.

### 4.6 Required correction

The next pin should:

1. Distinguish the complete invariant fields from the smaller observable generating fields by explicit inclusion statements.
2. Define the single-visit classes as observable subfields and identify the involutions that establish their null properties.
3. State the same-unit result as a conditional neutral-subspace theorem, or provide a precise global invariant-field definition.
4. Add the three finite-state strict-inclusion witnesses to the mathematical regression tests.
5. Preserve the existing generator behavior and scientific commitments.

A change to the generator's executable mathematics is unnecessary on the evidence collected here.

**P0-01 remains PARTIAL pending an exact, internally consistent information-class contract.**

---

## 5. P0-03 — Baseline identity, anti-aliasing and canonical oracle authentication

**Disposition — PARTIAL, RELEASE BLOCKING**

Five-digit strings denote Gates 1–5 in order.

### 5.1 Complete independent M1d false-pass reproduction

I constructed copied baseline maps with the expected variant identity, strict validation flags, configuration commitments and rebuilt checkpoint commitments. The copied released records passed the ordinary finite-metric and coherence checks before the distinctness challenge.

| Construction | Dev | Strict | Promotion |
|---|---|---|---|
| Untouched passing fixture | `11111` | `11111` | Yes |
| Genuine M1e HEAD with matching archival tree and explicit expected commits | `11111` | `11111` | Yes |
| Exact V35 copy in R9 role | `00000` | `00000` | No |
| Equivalent JSON endpoint `14.0 → 14` | `00000` | `00000` | No |
| Equivalent endpoint through disk-based scorecard | `00000` | `00000` | No |
| Released reason changed to empty string | `00000` | `00000` | No |
| Released reason changed to arbitrary string | `00000` | `00000` | No |
| One `ate_se` changed by \(10^{-10}\) | `00000` | `00000` | No |
| One CI endpoint changed by \(10^{-10}\) | `00000` | `00000` | No |
| One ATE changed by \(10^{-12}\), derived metrics reconciled | `00000` | `00000` | No |
| One arm entry changed by \(10^{-14}\) | `00000` | `00000` | No |
| R9 oracle ATE substituted and derived errors and coverage reconciled | `00000` | `00000` | No |
| Root Git tree supplied as execution commit | `00000` | `00000` | No |

The revised comparison normalizes numerical point-prediction differences by outcome scale and ordinarily requires material differences on at least two commonly released identified draws.

The previous serialization-only and single-perturbation failures are closed.

R:312–355,407–471,4497–4635. J:2775–2870.

### 5.2 Genuine commit, sealed provenance and deterministic fields

| Check | Result |
|---|---|
| Actual clean M1e provenance with an isolated explicit matching freeze expectation | Accepted |
| Unrelated valid-format estimator tree | Rejected |
| Git root tree presented as execution HEAD | Rejected |
| Required baseline configuration provenance | Enforced |
| `overrides` in deterministic rescore keys | Present |
| `manifest_sha256` | Present |
| `oci_tree_sha1` | Present |
| `estimator_config_sha256` | Present |
| `checkpoint_config_sha256` | Present |
| `capture_shift_batch_indep` | Present |
| Genuine production M3 freeze authorization | **False, correctly unpinned** |

The explicit matching freeze expectation was supplied only to the read-only provenance predicate. Production authorization constants remained unchanged.

S:586–738,1775–1809,4535–4650.

### 5.3 Decisive production regression — Legitimate infinite EIF evidence

The generator deliberately represents unsupported point-identification settings through infinite EIF variance.

D:2747–2762 returns that reference state. D:4220–4221 propagates it to `truth.eif_se_n`.

The development record producer at R:1948–1953 retains the floating-point value. R:482–506 serializes nonfinite floating-point values as JSON `null`. The sealed runner applies the same convention at S:226–243.

The new authority recovery at R:3943–3948 retains the original floating-point infinity.

The canonical comparator at R:4236–4243 accepts two nulls, two finite matching numbers, or compatible sequences. Its application at R:4259–4262 therefore rejects both relevant representations:

\[
\operatorname{pair\_close}(\mathrm{null},+\infty)
=\mathrm{False},
\qquad
\operatorname{pair\_close}(+\infty,+\infty)
=\mathrm{False}.
\]

This predicate applies to every successful job, including valid S1 abstentions.

#### Independent real-law verification

I exercised the actual law-authority recovery path using regenerated studies, genuine input digests, canonical dimensions and oracle metadata. I inspected the scorer's authority predicate before calculating any performance gates.

| Real-law check | Result |
|---|---:|
| Structural-wall factual draws with legitimately infinite EIF standard error | **24/24** |
| Original floating-point representation accepted by canonical comparison | **0/24** |
| Development JSON representation accepted | **0/24** |
| Sealed JSON representation accepted | **0/24** |
| Production-recovered authority comparisons after isolated normalization of the legitimate sentinel | **24/24 accepted** |

The diagnostic normalization was performed in memory. No production source or persisted evidence was changed.

#### Independent development producer/consumer experiment

I supplied fixed, manually constructed prediction arrays to `_evaluate_single_prediction` on all 120 development factual studies. These arrays required no training or estimator invocation.

| Result | Count |
|---|---:|
| Prediction validation succeeded | **120/120** |
| Correctly routed collapsed-query legacy releases | **120/120** |
| Structurally identified records accepted by released-metric checks | **112/112** |
| Structural-wall records rejected solely on `oracle.eif_se_n` | **8/8** |
| Additional hard-coherence discrepancies | **0** |

This establishes a second independent rejection path at R:2796–2805.

#### Complete synthetic scorecard isolation

I modified only the synthetic law's wall EIF authority and the corresponding submitted oracle field to reproduce the genuine production convention.

| Construction | Dev | Strict |
|---|---|---|
| Original passing records | `11111` | `11111` |
| Canonical infinity and matching in-memory infinity | **`00000`** | **`00000`** |
| Canonical infinity and serialized null | **`00000`** | **`00000`** |
| Serialized null through `compute_dev_scorecard()` | **`00000`** | **`00000`** |

All three candidate and baseline authentication predicates fail under the production convention.

The defect propagates through R:4310–4339,4487–4495,4600–4635 and the common authentication requirements for all five gates.

### 5.4 Why the passing tests missed this defect

J:75–110 supplies synthetic wall oracle expectations with a positive finite EIF standard error.

Those fixtures appropriately exercise finite-denominator corruption but omit the genuine structural non-identification convention.

The submitted 81-test pass is authentic. Its positive fixtures do not establish production adjudicator compatibility.

### 5.5 Required correction

The scorer needs a canonical, explicit representation of EIF availability.

- Preserve strict finite-positive validation for identified records where the EIF denominator is defined and applicable.
- Preserve the strengthened F4 denominator authentication.
- Represent structural non-identification through a canonical unavailable value and independently authenticated applicability state.
- Apply the same representation in development production, sealed production, loading, canonical comparison, cross-role comparison and fresh rescore.
- Ensure legitimate wall abstentions and historical baseline releases remain scoreable.
- Add no-fit integration tests using real regenerated oracle metadata, including every structural-wall draw and both serialization paths.

A blanket acceptance of nonfinite numbers would reintroduce the original P1-03 defect.

**P0-03 remains PARTIAL. This is a deterministic M1 gate blocker.**

---

## 6. P1 mandatory correction verification

### 6.1 P1-03 — F4 scaling, calibration evidence and query dispersion

| Mutation | Dev | Strict |
|---|---|---|
| F4 `eif_se_n=+inf` | `00000` | `00000` |
| F4 `eif_se_n="Infinity"` | `00000` | `00000` |
| F4 `eif_se_n=0.0` | `00000` | `00000` |
| F4 arbitrarily enlarged finite denominator | `00000` | `00000` |
| Remove applicable `binary_slope0` | `00000` | `00000` |
| Remove applicable `binary_slope1` | `00000` | `00000` |
| Remove applicable `binary_citl0` | `00000` | `00000` |
| Remove applicable `binary_citl1` | `00000` | `00000` |
| False zero `q_ptp` | `00000` | `00000` |
| False zero `q_mu0_ptp` | `00000` | `00000` |
| False zero `q_mu1_ptp` | `00000` | `00000` |

**22/22 requested mutation checks passed.**

The repaired applicable-metric checks are effective. The unconditional EIF validation must be corrected together with the canonical production-oracle defect in §5.

**Disposition — PARTIAL, shared M1 blocker with P0-03.**

### 6.2 P1-04 — Complete S2/S3 contract and legacy V35 routing

I independently applied every required residual mutation to both strict variants on both threshold profiles.

| Mutation | Candidate dev / strict | R9 dev / strict |
|---|---|---|
| Constant S2 CATE differing materially from ATE, derived metrics reconciled | Rejected / rejected | Rejected / rejected |
| S2 positive context dispersion | Rejected / rejected | Rejected / rejected |
| S3 zero context dispersion | Rejected / rejected | Rejected / rejected |
| Missing S2 CATE abstention reason | Rejected / rejected | Rejected / rejected |
| Non-null S3 CATE abstention reason | Rejected / rejected | Rejected / rejected |
| Removed context ATE coherence error | Rejected / rejected | Rejected / rejected |
| Removed query arm-subtraction error | Rejected / rejected | Rejected / rejected |
| Declared context discrepancy \(5\times10^{-7}\) | Rejected / rejected | Rejected / rejected |
| Declared query discrepancy \(5\times10^{-9}\) | Rejected / rejected | Rejected / rejected |
| Contradictory validation issues | Rejected / rejected | Rejected / rejected |

**40/40 mandatory rejection checks passed.**

#### `AUD10-M1D-P2-01` — CLOSED

The revised legacy branch at R:1680–1684 classifies positive selected alpha as S3 even when query CATE dispersion collapses.

The registered legacy test passed. The independent 120-study development experiment also confirmed the corrected routing and absence of hard-coherence errors.

The strict-schema requirements remain active for both unified variants.

#### Secondary score-only discrepancy

The strict schema at `oci/swarm_pipeline/schema.py:1627–1642` requires exact constant S2 CATE equality to the reported ATE.

R:2850–2858 and R:3181–3189 instead allow a magnitude-scaled numerical tolerance.

I moved one synthetic S2 ATE to its adjacent representable floating-point value and reconciled the derived metrics. The unchanged constant CATE vector then differed from the reported ATE.

All four strict-variant/profile combinations returned `11111` and retained synthetic promotion eligibility.

The genuine strict prediction validator remains stronger. This is a score-only consistency discrepancy with negligible numerical magnitude.

**Disposition — Original material mutations repaired. Residual classified P2, pre-M3.**

### 6.3 P1-05 — Manski, wall evidence and support dimensions

| Mutation | Dev | Strict |
|---|---|---|
| Jointly shorten `n_q` and both wall masks | `00000` | `00000` |
| Contradictory absent-CI summary with valid raw interval | `11101` | `11101` |
| Infinite `w_star` | `11101` | `11101` |
| Infinite `w_manski` | `11101` | `11101` |
| Infinite `err_l_norm` | `11101` | `11101` |
| Infinite `err_u_norm` | `11101` | `11101` |

**12/12 rejected.**

The genuine law-authority path reconstructs the expected dimensions and applicable oracle masks. Summary absence is reconciled with both raw and summarized interval evidence.

The previous near-boundary coverage, malformed-mask and stale released-coverage checks also passed.

R:3484–3528,3540–3641,4253–4285,5572–5612. J:2635–2695,3005–3057.

**P1-05 CLOSED.**

### 6.4 P1-06 — Full and prefix identity

| Check | Result |
|---|---|
| Fabricated expected prefix matching a substituted record | Rejected on both profiles |
| Fabricated expected control digest matching a substituted record | Rejected on both profiles |
| Fabricated prefix expectations against genuine law recovery | Rejected on both profiles |
| Fabricated control expectations against genuine law recovery | Rejected on both profiles |
| `max_pred_diff=1.0` despite exact arrays | `11110` on both profiles |
| `max_cate_diff=1.0` despite exact arrays | `11110` on both profiles |
| Changed prefix with stale checkpoint digest | Rejected on both profiles |
| Changed prefix with stale checkpoint during disk loading | Rejected on both profiles |

#### Checkpoint-commitment tracing

| Path | Prefix binding |
|---|---|
| Canonical checkpoint construction | R:852–890 |
| Development producer | R:2077–2102 |
| Development loader | R:2321–2348,2496–2509 |
| Development scoring | R:4139–4150 |
| Sealed producer | S:1544–1593 |
| Sealed fresh reconstruction | S:4570–4637 |
| Sealed deterministic comparison | S:4639–4650 |

The production commitment calculations now include the applicable prefix identity.

#### Independent synthetic prefix archives

| Construction | Structural verification | Full rescore |
|---|---|---|
| Intact canonical prefix and checkpoint | PASS | PASS |
| Changed prefix NPZ bytes | REJECT | REJECT |
| Missing prefix NPZ | REJECT | REJECT |
| Internally consistent substituted prefix identity | PASS | REJECT |
| Correct prefix NPZ with stale checkpoint digest | PASS | REJECT |

The first substituted-identity distinction is consistent with structural verification's limited access to canonical study evidence.

The final row identifies a narrower issue. Structural verification already has sufficient local evidence to rebuild the checkpoint commitment but currently omits that check. Full rescore correctly detects it.

S:3364–3463,4273–4289,4570–4650,4933–4946.

**P1-06 CLOSED for canonical adjudication and authoritative rescore. Structural-only hardening is registered separately at P2.**

### 6.5 P1-07 — Exclusive accounting and malformed archive handling

The single uncheckpointed-error reproductions now reconcile exactly.

| Removed job | Subgroup missing | Subgroup execution errors | Total missing | Total execution errors |
|---|---:|---:|---:|---:|
| Factual, dev | 0 | 1 | 0 | 1 |
| Ablation, dev | 0 | 1 | 0 | 1 |
| Factual, strict | 0 | 1 | 0 | 1 |
| Ablation, strict | 0 | 1 | 0 | 1 |

The revised scorer separately represents unallocated execution errors when their subgroup cannot be inferred unambiguously.

#### Nine-job synthetic archive

| Submitted metadata | Authoritative expected | Attempted | Failed | Authoritative `n_errors` |
|---|---:|---:|---:|---:|
| `n_errors=999`, nine-key authority | 9 | 9 | 9 | 0 |
| `n_jobs_expected=999`, no caller roster or count | Unknown | 9 | 9 | 0 |
| Both values 999, no caller roster or count | Unknown | 9 | 9 | 0 |

The submitted 999 values survive only in the explicitly labeled submitted-metadata fields. Each construction fails verification.

A top-level JSON list in a job file produced a structured `SealedVerificationError` identifying the invalid object shape. The authoritative expected count remained nine. No `AttributeError` escaped.

The previously repaired late-oracle and final-scorecard accounting cases passed the requested regression tests.

R:4383–4438,6260–6282. S:3496–3601,3665–3695,3862–3871,4045–4052.

**P1-07 CLOSED.**

### 6.6 P1-08 — Mandatory provenance and score-only custody

#### Requested reproductions

| Construction | Dev | Strict |
|---|---|---|
| Intact completed score-only directories | `11111` | `11111` |
| Remove `jobs` metadata map | Rejected | Rejected |
| Mutate job and remove entire jobs manifest | Rejected | Rejected |
| Rebuild manifest with stale recorded aggregate | Rejected | Rejected |
| Substitute candidate estimator tree with rebuilt checkpoints and matching synthetic Gate 6 declaration | `00000` | `00000` |
| Substitute candidate configuration with retained original Gate 6 evidence | Rejected | Rejected |
| Substitute uniform manifest across roles with retained explicit-law authority | Rejected | Rejected |

All ordinary requested reproductions are repaired.

#### Secondary pre-M3 findings

Three additional coordinated constructions remained accepted on both profiles.

| Construction | Dev | Strict |
|---|---|---|
| Mutate a job, rebuild its jobs manifest and remove `run_meta.json` | `11111` | `11111` |
| Substitute uniform candidate configuration and omit its optional Gate 6 configuration declaration | `11111` | `11111` |
| Substitute uniform manifest across roles and separately supply that same digest as the explicit expected manifest | `11111` | `11111` |

The first construction bypasses the recorded aggregate comparison because R:2422–2431 performs it only when run metadata exists.

The second exploits the absence of an implemented live candidate factory in this M1 checkout, combined with optional Gate 6 configuration metadata at R:7322–7332.

The third concerns caller authority. R:3804–3822 accepts an explicit syntactically valid manifest expectation without reconciling it against an independently available law manifest.

The normal production sealed path supplies independently pinned constants. No authoritative production sealed false pass was established by these constructions.

**Disposition — PARTIAL, residuals classified as pre-M3 P2 hardening.**

---

## 7. M1b-03 — Two-phase crash-safe recovery

**Disposition — CLOSED for the specified recovery matrix**

### 7.1 Independent fault-injection method

I used separate child processes, genuine process termination and the production durable-write helpers. No synthetic PID substitutions were needed for the independent matrix.

For each recovered archive, I checked:

1. Persisted nonce-history validity.
2. External claim and local mirror agreement.
3. Preservation of previously ledgered progress.
4. Completion of a synthetic three-variant archive.
5. Structural `verify_sealed_run`.
6. Full `verify_sealed_run` with synthetic oracle and rescore hooks.
7. Archive snapshots before and after each verifier.

The hooks establish harness behavior without granting production sealed certification.

### 7.2 All nine single-boundary interruptions

| Interrupted artifact | After temporary-file fsync | After replacement | After directory fsync |
|---|---|---|---|
| External ledger head | PASS | PASS | PASS |
| External claim | PASS | PASS | PASS |
| Local mirror | PASS | PASS | PASS |

**9/9 completed, 18/18 verifier calls passed.**

### 7.3 All nine ordered resume pairs

| First interruption | Second after head | Second after claim | Second after mirror |
|---|---|---|---|
| After head | PASS | PASS | PASS |
| After claim | PASS | PASS | PASS |
| After mirror | PASS | PASS | PASS |

**9/9 completed, 18/18 verifier calls passed.**

### 7.4 All sixteen combined progress and turnover sequences

| Original progress interruption | Uninterrupted resume | Resume after head | Resume after claim | Resume after mirror |
|---|---|---|---|---|
| After durable ledger append | PASS | PASS | PASS | PASS |
| After progress head | PASS | PASS | PASS | PASS |
| After progress claim | PASS | PASS | PASS | PASS |
| After progress mirror | PASS | PASS | PASS | PASS |

**16/16 completed, 32/32 verifier calls passed.**

All six persistent M1d failure sequences are repaired.

### 7.5 Mid-Phase-1 interruption expansion

I additionally interrupted each reachable outstanding progress-reconciliation write at all three durable-write boundaries.

| Original progress interruption | Reachable reconciliation artifacts | Cases passed |
|---|---|---:|
| After ledger append | Head, claim and mirror | 9/9 |
| After progress head | Claim and mirror | 6/6 |
| After progress claim | Mirror | 3/3 |
| **Total** | | **18/18** |

All 18 archives retained the originally committed job and passed both verification modes.

**36/36 additional verifier calls passed.**

The two-phase ordering at S:2835–2997 correctly reconciles the authenticated watermark before beginning the next nonce transition.

### 7.6 Negative custody checks

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain anchor | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating the claim | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative checks failed closed.**

The separate excess-tail and missing-ledger regression tests also passed.

### 7.7 Consolidated recovery result

| Matrix | Archives completed | Structural | Full |
|---|---:|---:|---:|
| Single interruptions | 9/9 | 9/9 | 9/9 |
| Ordered pairs | 9/9 | 9/9 | 9/9 |
| Combined progress/turnover | 16/16 | 16/16 | 16/16 |
| Phase-1 expansion | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

All 104 verifier invocations preserved the inspected archive contents.

**M1b-03's original ledger-progress and nonce-turnover defect is closed.**

---

## 8. New finding — AUD10-M1E-P1-01

### Production worker publication is not recoverable across all adjacent write boundaries

**Severity — P1, M1 custody blocker**

The successful §7 matrix starts after a completed job's prediction, job JSON and individual commitment exist.

The production worker publishes those artifacts through separate operations before the parent records the completed job in the ledger.

The relevant sequence is:

1. Produce and publish the prediction NPZ.
2. Construct the job and individual emission commitment.
3. Durably publish the job JSON.
4. Durably publish the individual commitment.
5. Return the result for parent-side ledger recording.

S:1496–1510,1595–1606. The prediction publication uses `os.replace` at S:960.

I independently interrupted this earlier sequence using child-process termination and synthetic prediction artifacts.

### 8.1 Observed results

| Interruption point | Durable state | Recovery result |
|---|---|---|
| After prediction publication, before job JSON | Prediction only | **Job requeued. Existing prediction can be overwritten.** |
| After job JSON, before individual commitment | Prediction and job JSON | **Persistent recovery failure across two successive attempts.** |
| After individual commitment, before ledger append | Complete unrecorded checkpoint | **Adopted successfully. Both verifiers passed.** |

In the prediction-only case, I verified the existing prediction's round-trip digest and study identity before recovery. The adoption helper returned one remaining task and zero adopted tasks.

I then used another synthetic emission to demonstrate replacement of the published NPZ. The resulting three-variant archive passed both verification modes. No estimator was invoked.

In the job-without-commitment case, both successive recovery attempts terminated with the incomplete-unrecorded-checkpoint error.

### 8.2 Causal mechanism

S:2380–2385 enters the adoption path only when a job JSON or commitment exists. A prediction-only artifact therefore escapes adoption and reaches the remaining-task roster at S:2426–2427.

The production worker's corresponding checks at S:1450–1456 also inspect only the job and commitment paths. With both absent, ordinary execution reaches the estimator call at S:1498–1499.

For a partially published JSON pair, both adoption and worker recovery explicitly refuse to proceed.

The new two-phase progress reconciliation operates later in the lifecycle and cannot resolve these earlier publication states.

### 8.3 Severity rationale

This finding is distinguishable from hypothetical local JSON tampering.

- Both states arise from ordinary worker termination.
- The prediction-only state allows previously emitted output to be replaced without preserving the original execution evidence.
- The job-only publication state leaves a legitimate interrupted execution unrecoverable.
- Neither defect requires fabricated caller-supplied manifest expectations.

The production unseal guard remains effective. No real sealed execution or unauthorized claim occurred.

### 8.4 Required correction

Introduce a recoverable per-job publication protocol that binds the prediction, job, individual commitment and applicable prefix artifact before exposing a completed checkpoint.

The implementation should:

1. Preserve claim and nonce identity across interrupted publication.
2. Recognize previously published prediction artifacts before scheduling fresh execution.
3. Authentically complete or adopt recoverable partial publications without re-fitting completed work.
4. Fail closed on inconsistent, missing or contradictory authenticated evidence.
5. Exercise each adjacent publication boundary through subsequent archive completion and both verifier modes.

The passing 52-archive matrix should remain a required regression suite.

---

## 9. Regression verification of all 13 prior closures

### 9.1 Audit #1 closures

| ID | Independent M1e result |
|---|---|
| **P0-02** | **CLOSED retained.** All 72 numeric transformations preserve factual identity, treatment, observed outcomes and intended replacement localization. D:3591–3752. P:75–78. |
| **P1-01** | **CLOSED retained.** Direct identifier registration covers 117/117 scientific declarations. All 31 production pipeline files pass AST auditing with zero violations. The negative law-ID and import fixtures pass. A:183–216,2960–2985. T:2285–2359. |
| **P1-02** | **CLOSED retained.** All 290,880 factual measurement spans passed production parser recognition and canonical-value reconciliation. T:1409–1494. |
| **P1-09** | **CLOSED retained.** No attributable protected disclosure in the scoped public-file scan. Both rendered four-gram checks pass across all 36 numeric draws. T:624–646. |
| **P1-10** | **CLOSED retained.** Four strict v2 golden payloads independently reproduce their exact reference bytes and SHA-256 values. `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`. |
| **P2-01** | **CLOSED retained.** Canonical timestamp acceptance and rejection tests pass, including negative custody timestamps. S:360–395. K:813–854. |
| **P2-02** | **CLOSED retained.** RMST normalization and zero-range calibration guard regressions pass. R:1158–1205. J:1597–1618. K:1171–1194. |
| **P2-04** | **CLOSED retained.** Each suite retains 28 structurally identified and 25 operationally ATE-feasible laws. Matched blinded support holds across all eight applicable traps. P:65. T:399–436. |

### 9.2 Audit #1c closures

| ID | Independent M1e result |
|---|---|
| **M1b-01** | **CLOSED retained.** Analytic smoothness and registered mapped-join numerical checks pass. D:2354–2378. T:1088–1176. |
| **M1b-02** | **CLOSED retained.** Complete nine-probe authentication, contradictory-attestation rejection and repeated normalization regressions pass. J:2210–2331. R:7199–7433. |
| **P2 control wording** | **CLOSED retained.** P:77 accurately separates literal runtime blinding from the punctuation-retaining mathematical probe. |
| **P2 ledger metadata** | **CLOSED retained.** All 18 independent negative nonce, anchor, metadata and timestamp checks fail closed. S:2298–2347,2445–2570. |

### 9.3 Audit #1d closure

| ID | Independent M1e result |
|---|---|
| **P2-03** | **CLOSED retained.** The six-lock helper, learnability threshold, even whole-visit symmetry and test descriptions remain synchronized. D:2314–2343,2354–2378,2816–2818. T:10–11. |

**Prior closure regression result — 13/13 retained.**

### 9.4 Firewall, immutable defaults and permanent retirement

| Check | Result |
|---|---|
| Direct scientific identifier registration | **117/117** |
| Production pipeline AST scan | **31/31** |
| AST violations | **0** |
| Active/new pipeline modules free of `np.empty(` | **26/26** |
| Retired generator SHA-256 commitments | **10/10 matched** |
| Legacy retired-suite execution guards | **10/10 rejected** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Frozen v2 golden payloads | **4/4 bit-exact** |
| Archival estimator-tree delta | **0 bytes** |
| Production default | `V35_BASE` preserved |

I exercised each retired execution guard with an empty law roster. No retired estimator execution occurred.

L:61–86,1300–1334. `docs/swarm/round10/honesty_r10.md:114–123`. R:1352–1391.

### 9.5 Frozen configuration, Probe-6 and tokenizer custody

| Commitment | Independently recomputed SHA-256 | Result |
|---|---|---|
| V35 default configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| R9 default configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Frozen V35 Probe-6 record | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | MATCH |
| Raw Probe-6 source | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` | MATCH |
| Raw tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | MATCH |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | MATCH |
| Encoder weights | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` | MATCH |

R9-02's two tokenizer conventions remain distinct and correctly authenticated.

A:4210–4235,4328–4358. S:96–115,417–425,514–526. K:725–810.

### 9.6 Public-material secrecy

I scanned the public remediation delta, the larger archival-to-M1e public delta and a wider tracked source/text inventory. Protected generator source and prohibited prose-suite materials were excluded from the public-file scan.

| Scan | Result |
|---|---:|
| M1d-to-M1e changed public artifacts | 11 |
| Archival-to-M1e changed public artifacts | 17 |
| Wider tracked source/text inventory | 1,042 |
| Attributable protected disclosure in changed public artifacts | **0** |
| Attributable protected disclosure established by the wider scan | **0** |
| Protected generated-language four-gram matches in changed public materials | **0** |
| Numeric context/query rendered four-gram intersections | **0 across 36/36 draws** |
| Protected disclosures in this report | **0** |

The wider scan returned isolated generic identifier and pre-existing clinical terminology coincidences. Contextual review did not establish disclosure of protected Round 10 configurations.

This is scoped negative evidence. It does not certify exhaustive semantic disjointness across every historical or external artifact.

### 9.7 Sealed dry-run plan

`run_r10_sealed_eval.py --dry-run-plan` completed successfully.

| Check | Result |
|---|---|
| Planned jobs | 768 |
| Working tree | Clean |
| Estimator-tree identity | Archival match |
| Generator and manifest commitments | Match |
| Encoder and tokenizer commitments | Match |
| Frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production execution | None |
| Production claim creation | None |

S:5407–5522.

The pre-freeze launch constraint remains effective.

---

## 10. Consolidated open severity register

### 10.1 M1 development-unlock blockers

#### P0 — Two

| ID | Finding | Required acceptance evidence |
|---|---|---|
| **P0-01** | Exact invariant-information boundary conflates proper observable subfields with complete simultaneous fixed-point fields. The neutral subspace lacks a consistent global-field definition. | Corrected mathematical definitions and explicit finite-state inclusion witnesses. Preserve the passing numerical battery and generator immutability. |
| **P0-03**, including the shared P1-03 regression | Genuine structural-wall EIF evidence makes canonical candidate and baseline authentication fail universally and independently invalidates legitimate historical baseline releases. | Real-law, no-fit oracle integration tests across all applicable draws, both serializers, both scoring profiles and both in-memory and disk paths. Retain all F4 denominator rejection checks. |

#### P1 — One

| ID | Finding | Required acceptance evidence |
|---|---|---|
| **AUD10-M1E-P1-01** | Production prediction and job publication can be interrupted before completion-ledger recording, producing either requeue-and-replacement or persistent refusal to recover. | Recoverable authenticated publication across prediction, job and commitment boundaries, followed by complete verification in both modes. |

#### P2 — None

No P2 item independently blocks M1 development unlock.

### 10.2 Secondary pre-M3 harness hardening

These findings require correction before authoritative pre-freeze certification. I do not classify them as independent development-unlock blockers.

| ID | Priority | Finding | Required action |
|---|---|---|---|
| **AUD10-M1E-P2-01** | P2 | Score-only strict S2 equality tolerates an adjacent float64 ATE despite the schema's exact equality requirement. | Reuse the exact schema predicate during score-only adjudication. |
| **AUD10-M1E-P2-02** | P2 | Structural-only sealed verification accepts a stale checkpoint digest when the prefix artifact itself remains valid. | Rebuild and compare the applicable checkpoint digest during structural loading. |
| **AUD10-M1E-P2-03** | P2 | Removing `run_meta.json` after rebuilding the jobs manifest suppresses aggregate reconciliation. | Require completed-directory run metadata and its retained aggregate commitment. |
| **AUD10-M1E-P2-04** | P2 | Coordinated explicit manifest expectations and optional candidate-configuration evidence can retain synthetic promotion. The present checkout cannot demonstrate future candidate-tree independence of historical baseline implementations. | Reconcile all available independent manifest authorities, require candidate configuration binding for promotion and establish archival baseline implementation equivalence at candidate freeze. |

The final item includes the future-freeze identity qualification at R:445–463 and S:4535–4559. The current byte-identical archival estimator tree passes. A future changed tree will require additional independent evidence.

**Pre-M3-only P0 — None.**  
**Pre-M3-only P1 — None.**

---

## 11. Required acceptance evidence for the next remediation pin

A subsequent external audit should establish the following before M1 approval.

### A. Mathematical information contract

- Correct observable-subfield and complete-invariant-field relationships.
- Explicit treatment of the neutral restricted event.
- Preservation of all passing raw-gap, symmetry, pairwise, blinding and permutation checks.
- Unchanged executable generator AST and unchanged scientific manifest commitments unless a separately justified scientific revision is proposed.

### B. Production-compatible gate adjudication

- Acceptance of legitimate structural non-identification evidence through all record representations.
- Positive-finite, independently authenticated F4 denominators.
- Successful canonical oracle reconciliation on every applicable real-law draw.
- A passing no-fit scorecard integration fixture containing the genuine wall EIF convention.
- Rejection of every previously reported copied-baseline, identity, oracle, metric and mask mutation.

### C. One-shot sealed custody

- Recovery or authenticated completion across the newly identified publication windows.
- No silent replacement of previously emitted predictions.
- Preservation of all 52 passing progress and turnover recovery scenarios.
- Completion and dual-mode verification of every recoverable synthetic archive.
- Preservation of all negative nonce, ledger, timestamp and metadata checks.

### D. Governance

- Clean, tracked remediation commit.
- Zero estimator fits during the independent re-audit.
- Preserved production default and archival retirement commitments.
- Updated artifact hashes and explicit disposition of the four secondary hardening items.

---

## 12. Final independent disposition

M1e successfully repairs the original copied-baseline representation defect, the requested material adjudication mutations and all six previously failing combined progress/turnover sequences.

The numerical generator is executable-AST identical to M1d. Its independently verified sentinels satisfy the registered screening limits.

The decisive remaining issue is the incompatibility between the genuine structural-wall oracle convention and the new adjudicator. **A valid production dataset cannot currently satisfy the mandatory authentication predicates.** This finding is independent of candidate quality and requires no hypothetical local evidence tampering.

The mathematical permission-boundary inconsistency and the earlier worker-publication interruption window also require remediation.

No fitted causal performance, fitted numeric recovery accuracy, candidate superiority, exhaustive historical fitted regression pass or production sealed performance is certified by this audit.

# **Final Gate 1e verdict — BLOCK**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 2 P0, 1 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 4 P2.**

**Final execution integrity — exact pinned HEAD, zero-byte estimator-tree diff, zero-byte pre/post repository status, zero repository changes, zero estimator fits, zero production sealed claims, zero protected report disclosures and temporary pytest cache removed.**