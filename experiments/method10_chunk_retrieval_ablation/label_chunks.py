"""Evaluation-only chunk labels L_ijm for the Method 10 retrieval ablation.

Rules were fixed before any query was trained or evaluated (protocol section 2).
A chunk is positive for modifier m when it explicitly mentions m:

* histology  - a named NSCLC histologic type or its negation (adenocarcinoma,
  squamous / non-squamous, large-cell, adenosquamous, sarcomatoid, pleomorphic,
  NOS / not otherwise specified, poorly differentiated or undifferentiated
  carcinoma). Bare "NSCLC" and IHC markers alone do not count.
* egfr       - the token "EGFR" (case-sensitive, so kidney "eGFR" never counts).
  EGFR-TKI drug names alone do not count.
* nlr        - "NLR" / neutrophil-to-lymphocyte ratio, or a neutrophil count and
  a lymphocyte count in the same chunk (enough to state the ratio).
* brain_mets - brain / intracranial / cerebral / cerebellar / leptomeningeal /
  CNS status, brain imaging, or brain-directed therapy (SRS, WBRT, craniotomy).
  "Brain natriuretic peptide" does not count.
* hemoglobin - hemoglobin / Hgb / Hb or anemia. Hemoglobin A1c does not count.
* pdl1       - PD-L1 / PDL1 / programmed death-ligand 1 / tumor proportion score
  (TPS) / PD-L1 assay clone names (22C3, SP263, SP142, 28-8). PD-1 inhibitor
  drug names alone do not count.

Negated mentions ("no brain metastases", "EGFR negative") and historical
mentions are positive: they state the modifier's value. A match inside a
family-history statement is dropped. Drug-class or drug-property phrases
("PD-1/PD-L1 blockade", "CNS penetration") are not patient mentions.
Synonyms are those listed above. Rules v2: finalized after the blind LLM audit
of a stratified sample and before any retrieval result was computed.

The labels never reach query fitting, tuning, or stopping; they are joined to
frozen held-out rankings only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

MODIFIER_SETS = {
    "five_conf_five_mod": ("histology", "egfr", "nlr", "brain_mets", "hemoglobin"),
    "one_conf_one_mod": ("pdl1",),
}
MIN_INFORMATIVE_CHUNK_ALNUM_CHARS = 12  # oci.models.concept_embedding_utils

_HYPHENS = re.compile("[‐-―−­]")
_I = re.IGNORECASE
PATTERNS = {
    "histology": [
        re.compile(
            r"adeno-?carcinoma|\badeno-?ca\b|squamous|large[- ]cell(?!\s+lymphoma)"
            r"|adenosquamous|sarcomatoid|pleomorphic carcinoma|not otherwise specified"
            r"|(poorly|un)[- ]?differentiated\s+(non-small[- ]cell\s+)?(lung\s+)?carcinoma",
            _I,
        ),
        re.compile(r"\bNOS\b"),
    ],
    "egfr": [re.compile(r"\bEGFR\b")],
    "nlr": [
        re.compile(r"\bNLR\b"),
        re.compile(r"neutrophil[\s_/-]*(to[\s_-]*)?lymphocyte[\s_-]*ratio|\bN/L ratio", _I),
    ],
    "brain_mets": [
        re.compile(
            r"\bbrain\b(?!\s+natriuretic)|intracranial(?!\s+(penetra|activity|efficacy|response rate))"
            r"|\bcerebral\b|cerebell|leptomening"
            r"|radiosurgery|craniotomy|intra-axial",
            _I,
        ),
        re.compile(r"\bCNS\b(?![\s-]+(penetra|activity|efficacy|response rate))|\bSRS\b|\bWBRT\b"),
    ],
    "hemoglobin": [
        re.compile(r"ha?emoglobin(?!\s*A1c)|anaemi|anemi", _I),
        re.compile(r"\bHgb\b|\bHGB\b|\bHb\b(?!\s*A1c)"),
    ],
    "pdl1": [
        re.compile(
            r"(?<!PD-1/)(?<!anti-)\bPD-?L1\b(?![\s-]+(blockade|inhibit|monotherapy|therap|axis|agent|antibod|directed))"
            r"|\bPDL-?1\b|programmed (cell )?death[- ]ligand[- ]1|tumou?r proportion score",
            _I,
        ),
        re.compile(r"\bTPS\b|\b22C3\b|\bSP263\b|\bSP142\b|\b28-8\b"),
    ],
}
_NEUTROPHIL = re.compile(r"\bANC\b|neutrophil|\bneuts?\b", _I)
_LYMPHOCYTE = re.compile(r"\bALC\b|lymphocytes?\b|\blymphs?\b(?![\s-]*(node|nodal|vascular|atic))", _I)
_FAMILY = re.compile(r"family history", _I)
# A family-history statement ends at a sentence, bullet, table cell, or section break.
_FAMILY_END = re.compile(r"[.\n|#;]|\*\*|\s-\s")


def normalize(text: str) -> str:
    return _HYPHENS.sub("-", str(text or ""))


def informative(text: str) -> bool:
    return sum(ch.isalnum() for ch in str(text or "")) >= MIN_INFORMATIVE_CHUNK_ALNUM_CHARS


def _in_family_history(text: str, start: int) -> bool:
    """True when the match follows "family history" with no statement break between."""
    window = text[max(0, start - 160) : start]
    hits = list(_FAMILY.finditer(window))
    if not hits:
        return False
    tail = window[hits[-1].end() :]
    return _FAMILY_END.search(tail.lstrip(" :*-")) is None


def _first_match(text: str, patterns) -> str | None:
    for pattern in patterns:
        for match in pattern.finditer(text):
            if not _in_family_history(text, match.start()):
                return match.group(0)
    return None


def label_text(raw: str, modifiers) -> dict:
    text = normalize(raw)
    out = {}
    for modifier in modifiers:
        patterns = PATTERNS[modifier]
        hit = _first_match(text, patterns)
        if modifier == "nlr" and hit is None:
            neut = _first_match(text, [_NEUTROPHIL])
            lymph = _first_match(text, [_LYMPHOCYTE])
            hit = f"{neut} + {lymph}" if neut and lymph else None
        out[f"L_{modifier}"] = hit is not None
        out[f"match_{modifier}"] = hit
    out["L_any"] = any(out[f"L_{m}"] for m in modifiers)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", required=True, help="embedding cache dir with chunk_texts.jsonl")
    parser.add_argument("--out", required=True, help="output parquet")
    parser.add_argument("--cohort", required=True, choices=sorted(MODIFIER_SETS))
    args = parser.parse_args()
    cache = Path(args.cache_dir)
    modifiers = MODIFIER_SETS[args.cohort]
    rows = []
    with open(cache / "chunk_texts.jsonl", encoding="utf-8") as handle:
        for patient_row, line in enumerate(handle):
            for chunk_index, text in enumerate(json.loads(line)["chunks"]):
                rows.append(
                    {
                        "patient_row": patient_row,
                        "chunk_index": chunk_index,
                        "informative": informative(text),
                        **label_text(text, modifiers),
                        "chunk_text": text,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.insert(0, "chunk_id", range(len(frame)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    rules_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary = {
        "cohort": args.cohort,
        "modifiers": list(modifiers),
        "chunks": len(frame),
        "informative_chunks": int(frame.informative.sum()),
        "labeler_sha256": rules_hash,
        "positive_rate_informative": {
            col: float(frame.loc[frame.informative, col].mean())
            for col in [f"L_{m}" for m in modifiers] + ["L_any"]
        },
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
