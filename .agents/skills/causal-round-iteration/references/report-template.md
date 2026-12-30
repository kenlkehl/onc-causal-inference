# Naive-Reader Technical Report Blueprint & Frozen-Commit Verifier

Reference companion to [SKILL.md](../SKILL.md). Every user-facing report MUST be a self-contained scientific document readable by a technically educated newcomer (biostatistician, clinical ML researcher, or physician-scientist) while preserving complete provenance, custody, and disclosure rigor.

---

## 1. Strict Style, Clarity & Disclosure Rules

1. **Zero internal swarm/process jargon:**
   - **NEVER** include agent handles (`impl-ric-r10`, `honesty-r10`, `auditor-r10`, `astra-bridge`, `adversary-r10`, `theorist-r10`), message-board numbers (`#1384`), internal worktree names (`r10-freeze`, `r10-impl-a`), or milestone/audit sub-cycle codes (`M1k`, `M3f`, `Audit #2f`, `P1-02F`, `AUD10-*`).
   - Translate governance events into plain scientific English without hiding substance (e.g., *"pre-registered blind prospective benchmark executed once on a frozen code commit"*, *"scoped development-only exception while sealed-runner infrastructure was finalized"*).
2. **Unambiguous metric wording (MANDATORY):**
   - Express error changes strictly as **`−18.4% error`**, **`+6.2% error`**, or **`0.0% error`** (never ambiguous `+18.4% gain`, `−18.4% improvement`, or `+18.4% better` with either ASCII `-` or Unicode `−`).
   - Express rate changes in percentage points (`+2.4 pp`, `−6.0 pp`) and calibration slope changes in target-distance units (`+0.045 |slope−1|`).
   - Include direction/target indicators (`↓`, `↑`, `target = 1.00`), pre-registered thresholds, absolute values for ALL three models (`V35_BASE`, prior champion, candidate), BOTH paired comparisons, eligible & common-support denominators, and missingness/abstention counts.
3. **Verified frozen-commit `file://` links:**
   - Every code link MUST use `[basename.py](file:///abs/path/file.py#Lstart-Lend)` pointing strictly inside the frozen commit's tracked files, with line ranges verified to contain any adjacent backtick-quoted symbol name.
4. **Strict Sealed Disclosure Control (MANDATORY):**
   - **NEVER** publish active or retired sealed benchmark internals (seeds, RNG roots, clinical lexicons, templates, ICD-10-CM/CPT codebooks, SI unit pairs, sample-size schedules, wall orientations, functional coefficients, or prohibited per-law sealed internals) in text, tables, figures, appendices, filenames, or links.
   - Require an independent pre-publication disclosure review confirming zero sealed leaks before release.
5. **Verified API honesty:**
   - Document **ONLY** APIs independently demonstrated to exist at the frozen commit (e.g., `UnifiedCausalPipelineV35.fit_predict()`, `.fit()`, `.predict()`, `.save()`, `.load()`, `compute_saved_state_digest()`, and named archival presets `v35_base()`, `round9_unified()`, `round10_unified()`). Label any unimplemented future interface explicitly as prospective/not yet shipped.

---

## 2. Mandatory Report Structure (All Sections Required)

```markdown
# Technical Guide & Evaluation Report: Round <N> Multimodal Clinical Causal Inference Pipeline

## 1. Executive Overview & Deployment Status
- Plain-language summary of clinical causal estimands (ATE, CATE, calibrated arm
  predictions, partial-identification bounds across binary, continuous, and RMST
  endpoints from 6 pre-index EHR streams).
- Clear separation of development evidence, historical diagnostic evidence, and
  blind prospective evidence.
- Explicit **Deployment Decision** box stating transparently:
  (a) the verbatim pre-registered strict gate tally (`d8_strict`/`rN_strict`),
  (b) whether the candidate passed hard integrity & safety floors and achieved blind-sealed dominance,
  (c) independent Final Audit #4 determinations (including any qualifications), and
  (d) whether explicit human promotion authorization (`docs/swarm/round<N>/promotion_auth_r<N>.json`) promoted the candidate to default `UnifiedCausalPipelineV35()` under the Safety-Floor + Blind-Dominance Ratchet (preserving prior champions & `v35_base()` as named archival presets) or kept the prior default.

## 2. End-to-End Architecture & Component Walkthrough
- Mermaid `flowchart TD` diagram + Stage-to-Source-File table with verified
  frozen-commit `file://` links (`#Lstart-Lend`).
- Plain-language + concise mathematical walkthrough of each pipeline stage and
  exact mathematical invariances (query-batch independence, treatment-swap
  equivariance, continuous affine equivariance, RMST horizon scaling).

## 3. Blind Prospective Evaluation (`adv_r<N>_sealed`) — Gates 1–6
- High-level study design (aggregate counts/outcomes/families ONLY — zero sealed
  internals!) and dual paired baseline comparison (`V35_BASE` + prior champion).
- Complete gate tables covering ALL 6 gates:
  - Gate 1: ATE paired scaled error, orthogonal RIC bias, 95% CI coverage, clean controls
  - Gate 2: CATE paired PEHE, null/underpowered gating, calibration slope, release rate
  - Gate 3: Binary excess Brier/ECE/bias, continuous/RMST RMSE/ECE/slope, exact coherence
  - Gate 4: ATE abstention FPR, literal primary-reason trap recall, bounds CI & sharpness, query support specificity
  - Gate 5: Whole-modality MNAR, capture-state shift, paired numeric ablations
  - Gate 6: All 8 strict invariance probes + monotone Probe 6 + raw evidence digest + all 3 companion attestations (`static_source_audit_passed`, `legacy_regression_passed`, `golden_v2_digests_passed`)
- Every table includes: Direction/Target, Pre-registered Threshold, `V35_BASE`,
  Prior Champion, Candidate, vs `V35_BASE`, vs Prior Champion, Common/Eligible
  Denominators, Abstention/Missingness, Statistical Uncertainty, and Status (`PASS`/`FAIL`/`UNAVAILABLE`).

## 4. Historical Prior-Round Diagnostics (`*_dev` Suites Only)
- Explicitly states these runs are **diagnostic-only** and were strictly excluded
  from candidate tuning or model selection.
- Lists the approved historical dev inventory, explicitly documents excluded
  historical rounds/stress banks (e.g., R6–R8) with rationale, reports ALL THREE
  possible diagnostic outcomes (`COMPLETE_NO_FLAGS` / `REVIEW_REQUIRED` /
  `INVALID_OR_INCOMPLETE` — flagging invalid/incomplete evidence as a blocker),
  paired common-support suite tables (with metric-specific common denominators,
  both reference & candidate absolutes, relative error `%`, coverage/rate `pp`,
  calibration `|slope−1|`, and zero-reference absolute deltas), every pre-registered
  material-change flag, and the recorded human review disposition.

## 5. Custody, Independent Verification & Permanent Retirement
- Authorization record digest, one-shot execution accounting (`runs: 0 -> 1`),
  external claim + hash-chained ledger verification, artifact manifest completeness,
  offline verification confirming `authoritative_sealed_verified == True` and
  `authoritative_missing_requirements == []`, permanent retirement commit in
  `RETIRED_CONSUMED_SEALED_SUITES`, independent final approvals, and verified
  cloud compute `TERMINATED` timestamp.

## 6. Known Limitations, Exceptions & Negative Results
- Honest concrete limitations observed under blind testing.
- Transparent plain-language disclosure of any failed gates, missing comparisons,
  scoped waivers (e.g., M1 dev-only exception), or human escalation decisions and
  their deployment consequences.

## 7. Verified Usage & Reproducibility Provenance Appendix
- Verified API snippet matching actual implemented methods at the frozen commit.
- Complete cryptographic provenance table: Execution Commit, Frozen Estimator
  Commit, Candidate & Baseline `oci` tree SHA-1s, Effective Config SHA-256s,
  Protocol / Manifest / Adjudicator / Firewall SHA-256s, Software/Python/CPU-lock
  settings, Verification Report & Gate-6 digests, and Pre-Publication Disclosure
  Review sign-off.
```

---

## 3. Pre-Publication Frozen-Commit Link, Symbol & Language Verifier

Run this read-only verifier against the frozen commit before publishing any report (requires `--report`, `--repo`, and `--commit`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -c '
import argparse, ast, hashlib, pathlib, re, subprocess, sys, urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("--report", type=pathlib.Path, required=True)
ap.add_argument("--repo", type=pathlib.Path, required=True)
ap.add_argument("--commit", required=True)
args = ap.parse_args()

repo = args.repo.resolve()
text = args.report.read_text(encoding="utf-8")

# 1. Enumerate tracked files at frozen commit
tracked = set(
    subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", args.commit],
        text=True,
    ).splitlines()
)

def blob_sha(rel: str) -> str:
    data = subprocess.check_output(["git", "-C", str(repo), "show", f"{args.commit}:{rel}"])
    return hashlib.sha256(data).hexdigest()

def symbol_in_range(src: str, sym: str, s: int, e: int) -> bool:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    parts = [p for p in sym.split(".") if p]
    if len(parts) == 2:
        cls_name, meth_name = parts
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                c_ln, c_end = getattr(node, "lineno", 0), getattr(node, "end_lineno", 0)
                if not (c_end < s or c_ln > e):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_name:
                            m_ln, m_end = getattr(item, "lineno", 0), getattr(item, "end_lineno", 0)
                            if not (m_end < s or m_ln > e):
                                return True
        return False
    leaf = parts[-1]
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", None)
        end_ln = getattr(node, "end_lineno", ln)
        if ln is None or end_ln is None or end_ln < s or ln > e:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == leaf:
            return True
        if isinstance(node, ast.Name) and node.id == leaf:
            return True
        if isinstance(node, ast.Attribute) and node.attr == leaf:
            return True
    return False

bad_links = []
link_re = re.compile(
    r"(?:`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`\s*\()?"
    r"\[([^\]]+)\]\(file://([^)#\s]+)(#[^)\s]*)?\)"
)
inner_sym_re = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`")

for m in link_re.finditer(text):
    adj_sym, label_txt, raw_path, raw_frag = m.group(1), m.group(2), m.group(3), m.group(4)
    if not adj_sym:
        im = inner_sym_re.search(label_txt)
        adj_sym = im.group(1) if im else None
    canon = pathlib.Path(urllib.parse.unquote(raw_path)).resolve()
    try:
        rel = canon.relative_to(repo).as_posix()
    except ValueError:
        bad_links.append((raw_path, "OUTSIDE_FROZEN_REPO"))
        continue
    if rel not in tracked:
        bad_links.append((rel, "NOT_TRACKED_IN_FROZEN_COMMIT"))
        continue
    if not canon.is_file():
        bad_links.append((rel, "MISSING_ON_DISK"))
        continue
    if hashlib.sha256(canon.read_bytes()).hexdigest() != blob_sha(rel):
        bad_links.append((rel, "WORKING_FILE_MISMATCHES_FROZEN_BLOB"))
        continue
    src = canon.read_text(encoding="utf-8")
    n_lines = len(src.splitlines())
    if canon.suffix == ".py" and not raw_frag:
        bad_links.append((rel, "MISSING_REQUIRED_SOURCE_LINE_ANCHOR"))
        continue
    if raw_frag:
        fm = re.fullmatch(r"#L(\d+)(?:-L(\d+))?", raw_frag)
        if not fm:
            bad_links.append((f"{rel}{raw_frag}", "MALFORMED_LINE_ANCHOR"))
            continue
        s, e = int(fm.group(1)), int(fm.group(2) or fm.group(1))
        if s < 1 or e < s or e > n_lines:
            bad_links.append((f"{rel}#L{s}-L{e}", f"OUT_OF_BOUNDS(1..{n_lines})"))
            continue
        if adj_sym and canon.suffix == ".py":
            if not symbol_in_range(src, adj_sym, s, e):
                bad_links.append((f"{adj_sym}@{rel}#L{s}-L{e}", "SYMBOL_NOT_FOUND_IN_RANGE"))

# 2. Normalize Unicode signs & screen banned jargon + ambiguous metric phrasing
norm = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
jargon_hits = re.findall(
    r"(?<![A-Za-z0-9_])(?:astra-bridge|honesty-r\d+|auditor-r\d+|impl-[a-z0-9_-]+-r\d+|adversary-r\d+|theorist-r\d+|"
    r"r\d+-(?:freeze|impl-[a-z]|adv)|M[1-4][a-z]|Audit\s*#\d+[a-z]?|AUD\d+-[A-Z0-9-]+|P[0-2]-\d+[A-Z]|#[0-9]{3,5})(?![A-Za-z0-9_])",
    norm,
)
ambig_hits = re.findall(
    r"[+-]\s*\d+(?:\.\d+)?%\s*(?:gain|improvement|better|worse)\b",
    norm,
    re.I,
)

print(f"bad_links={len(bad_links)} jargon_hits={len(jargon_hits)} ambig_metric_hits={len(ambig_hits)}")
for item in bad_links[:25]:
    print("  BAD LINK:", item)
if jargon_hits:
    print("  JARGON:", sorted(set(jargon_hits))[:25])
if ambig_hits:
    print("  AMBIGUOUS METRICS:", ambig_hits[:25])
sys.exit(1 if (bad_links or jargon_hits or ambig_hits) else 0)
' --report /path/to/report.md --repo /data1/ken/pcori_dev/rN-freeze --commit <EXEC_HEAD>
```
