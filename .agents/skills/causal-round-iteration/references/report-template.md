# Naive-Reader Technical Report Blueprint

Reference companion to [SKILL.md](../SKILL.md). Every round's user-facing report MUST be a self-contained technical document written for a **naive-but-educated reader** (e.g., a biostatistician, clinical ML researcher, or physician-scientist encountering the system for the first time).

---

## 1. Strict Style & Clarity Rules

1. **Zero internal swarm/process jargon:**
   - **NEVER** include agent roster names (`impl-ric-r10`, `honesty-r10`, `auditor-r10`, `astra-bridge`), message-board indices (`#1384`), milestone/audit cycle codes (`M1k`, `Audit #2f`, `P1-02F`), or internal worktree names (`r10-impl-a`, `r10-freeze`).
   - Translate governance concepts into plain scientific English (e.g., *"pre-registered blind prospective benchmark evaluated once on a frozen commit"*, *"independent code and statistical audit"*).
2. **Unambiguous metric wording (MANDATORY):**
   - **ALWAYS** express error deltas explicitly with sign and metric noun: **`−18.4% error`** (improvement) or **`+6.2% error`** (regression).
   - **NEVER** write ambiguous phrases like `+18.4% gain`, `−18.4% improvement`, or `+18.4% better`.
   - Annotate table headers with direction arrows: `(↓ lower is better)`, `(↑ higher is better)`, or `(target ≈ 1.00)`.
   - Report both absolute values AND relative deltas against **both** baselines (`V35_BASE` and the prior round champion).
3. **Verified clickable `file://` links:**
   - Link every referenced source file and function using `[basename.py](file:///absolute/path/to/file.py#Lstart-Lend)`.
   - **Mandatory link verification:** Before finalizing the report, run an automated check confirming EVERY `file://` link resolves to an existing file in the frozen commit AND that every `#Lstart-Lend` range lies within that file's actual line count and matches the named symbol.

---

## 2. Canonical Report Structure

```markdown
# Technical Guide & Evaluation Report: Round <N> Multimodal Clinical Causal Inference Pipeline

## 1. Executive Overview
- One-paragraph plain-language summary of what the pipeline estimates (ATE, CATE,
  calibrated arm outcomes, and partial-identification bounds across binary,
  continuous, and right-censored RMST endpoints from 6 EHR streams).
- Headline blind prospective evaluation summary (pass/fail across all 6
  pre-registered gates vs BOTH `V35_BASE` and the prior champion, plus default
  promotion status).
- One-paragraph summary of the key methodological upgrades introduced in Round <N>.

## 2. End-to-End Architecture & Data Flow
- Mermaid `flowchart TD` diagram showing inputs -> pre-fit gates -> cross-fitting ->
  multimodal featurization -> nuisance/Riesz/survival learners -> calibration &
  coherence projection -> feasibility arbitration -> 3 decision states -> validation.
- Stage-to-source-file mapping table with verified clickable `file://` links.

## 3. Component-by-Component Walkthrough
- Plain-language + concise mathematical explanation of each pipeline stage,
  highlighting what changed in Round <N> and why each design choice preserves
  fold honesty and exact mathematical invariances (query-batch independence,
  treatment-swap equivariance, continuous affine equivariance, RMST horizon scaling).

## 4. Blind Prospective Evaluation Results (`adv_r<N>_sealed`)
- Study design summary (number of laws, independent draws, outcome types,
  stress families, dual paired baselines, strict one-shot execution).
- Gate-by-gate summary table (Gates 1–6) showing:
  | Gate / Metric (Direction) | `V35_BASE` | Prior Champion | Round `<N>` Candidate | vs `V35_BASE` | vs Prior Champion | Gate Status |
  |---|---:|---:|---:|---:|---:|---|
  | Scaled ATE MAE (↓) | ... | ... | ... | `−X.X% error` | `−Y.Y% error` | PASS |
- Paired numeric-note ablation table (factual vs digit-blind vs value-randomized).
- Exact public invariance & high-dimensional do-no-harm probe table.

## 5. Historical Backward-Regression Audit (All Prior `*_dev` Suites)
- Single read-only diagnostic pass across every prior round's `*_dev` suite
  (explicitly confirming 0 retired sealed suites were executed).
- Per-suite summary table showing `V35_BASE`, Prior Champion, Round `<N>` Candidate,
  and relative error deltas (`−X% error` / `+X% error`).
- Explicit callout listing every suite or law exceeding the `5%` regression review
  threshold (or confirming `0` regressions >5%), along with plain-language diagnosis.

## 6. Known Strengths, Remaining Limitations & Deployment Guidance
- Concrete strengths validated under blind testing.
- Honest, specific remaining limitations observed on blind evaluation.
- Exact instantiation snippet (`UnifiedCausalPipelineV35()` vs opt-in preset),
  `.fit()` / `.predict()` / `.save()` / `.load()` usage, and production default policy.
```

---

## 3. Pre-Publication Link & Jargon Verification Snippet

Run this read-only check before finalizing any user-facing report:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -c '
import pathlib, re, sys

report = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")

# 1. Verify every file:// link and optional #Lstart-Lend range
bad_links = []
for m in re.finditer(r"file://(/[^)#\s]+)(?:#L(\d+)(?:-L(\d+))?)?", report):
    fpath = pathlib.Path(m.group(1))
    if not fpath.is_file():
        bad_links.append((m.group(0), "FILE_NOT_FOUND"))
        continue
    if m.group(2):
        n_lines = len(fpath.read_text(encoding="utf-8").splitlines())
        s = int(m.group(2))
        e = int(m.group(3) or s)
        if s < 1 or e < s or e > n_lines:
            bad_links.append((m.group(0), f"LINE_RANGE_OUT_OF_BOUNDS(1..{n_lines})"))

# 2. Screen for banned internal jargon & ambiguous metric phrasing
jargon_hits = re.findall(
    r"\b(?:astra-bridge|honesty-r\d+|auditor-r\d+|impl-[a-z]+-r\d+|adversary-r\d+|M[1-4][a-z]\b|#[0-9]{3,5})\b",
    report,
)
ambig_hits = re.findall(r"[+-]\d+(?:\.\d+)?%\s*(?:gain|improvement|better)\b", report, re.I)

print(f"bad_links={len(bad_links)} jargon_hits={len(jargon_hits)} ambig_metric_hits={len(ambig_hits)}")
for item in bad_links[:20]:
    print("  BAD LINK:", item)
if jargon_hits:
    print("  JARGON:", sorted(set(jargon_hits))[:20])
if ambig_hits:
    print("  AMBIGUOUS METRICS:", ambig_hits[:20])
sys.exit(1 if (bad_links or jargon_hits or ambig_hits) else 0)
' /path/to/report.md
```
