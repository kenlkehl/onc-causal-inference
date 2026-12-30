"""Comprehensive Milestone 1 unit & anti-shortcut tests for Round 11 Adversarial Healthcare DGPs.

Strictly ZERO causal estimator fits on ``adv_r11_dev``, ``adv_r11_sealed``, or any retired
sealed suite — tests ONLY generator math, exact observable-chart round-trip, oracle truth
(exact census + 250,000-row independent MC), zero minimal-pair single-word slots
(``hamming_word_diff >= 3``), ALL 50 pinned config-aware local nonempty HF tokenizers
(isolated, per-word, AND all 10 fillers in both orders, incl. 3-state c5), ALL R1..R10+Power
assertion / code / SI-unit / 4-gram disjointness, TinyOncBERT CTX->Q transfer (incl. 4-note
copy-forward confounding dedup), ALL 6 mixed-SI numeric-note laws (0.0 ULP, C^infinity 6-Lock,
100% neural_numeric parsing, apply_r11_numeric_control >= +25% degradation, 58-family 3-tier
battery), BOTH single-unit paraphrase-fragmented numeric-note laws (HG11-M1-1: 0.0 ULP,
C^infinity 3-branch odd-quintic smoothness, 100% R9+R10 neural_numeric parsing, patient-disjoint
pco == 0 & paraphrase-label independence, N=250k & GBDT non-shortcut collapse, R2_SI >= 0.80,
apply_r11_numeric_control >= +25% degradation), ALL 6 F4 orthogonal zero-marginal cross-modal
RIC laws, ALL F5 & F7 empirical guarantees (off-grid RMST wall, Gate I5 200x5 folds, dual HTE
pairs, 4-note copy-forward confounding, longitudinal informative-censoring RMST, cross-modal
partial-observability positivity wall), and 100% AST-enumerated Round 11 anti-cheating coverage
with ZERO hardcoded ``adv_r11_sealed`` specifics.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import re

import numpy as np
import pytest
from scipy.special import ndtr
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r11_dgps as dg
from benchmarks.swarm_bench_v1.anti_cheating import (
    FORBIDDEN_EXACT_STRINGS,
    FORBIDDEN_IDENTIFIERS,
    FORBIDDEN_IMPORT_SUBSTRINGS,
    FORBIDDEN_STRING_SUBSTRINGS,
    audit_estimator_source,
    run_r9_strict_invariance_probes,
    run_r10_strict_invariance_probes,
    run_r11_strict_invariance_probes,
)
from benchmarks.swarm_bench_v1.assertion_lexical_controls import (
    _unambiguous_polarity_tokens,
    audit_site_lexicon_assertion_disjointness,
)
from benchmarks.swarm_bench_v1.content_free_text_controls import (
    evaluate_content_free_surface_controls,
)
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    evaluate_tokenizer_surface_controls,
)
from oci.swarm_pipeline import neural_numeric as nn

DEV_LAWS = dg.get_adversarial_healthcare_r11_dev_laws()
SEALED_LAWS = dg.get_adversarial_healthcare_r11_sealed_laws()
ALL_LAWS = DEV_LAWS + SEALED_LAWS
DEV_BY_FAM = {law.family_id: law for law in DEV_LAWS}
SEALED_BY_FAM = {law.family_id: law for law in SEALED_LAWS}

_PINNED_LOCAL_TOKENIZER_CONFIGS: dict[tuple[str, str, str], str] = {
    ("0614fe83cada", "ce99033334b5", "none"): "auto",
    ("06b9509352d2", "507572b48868", "none"): "auto",
    ("07eced375cec", "none", "none"): "auto",
    ("0997f410c57a", "c49fd0dc3a8a", "7a4bd36a3715"): "auto",
    ("0fc88ec706f8", "af74b9972d00", "none"): "auto",
    ("0fc88ec706f8", "b0ffcc0bb1be", "none"): "auto",
    ("0fc88ec706f8", "ed7643816191", "none"): "auto",
    ("23abe2a8f564", "9c0d1f0d9ac1", "none"): "auto",
    ("3154f12784ae", "5e83f204f324", "39843582ec5b"): "auto",
    ("435667fab0c0", "b36688ed5a68", "none"): "auto",
    ("4d777ef5bdc1", "f0e6556339be", "none"): "auto",
    ("4da01372fe84", "b0ffcc0bb1be", "none"): "auto",
    ("4da01372fe84", "ed7643816191", "none"): "auto",
    ("5789a5bd784a", "5957353f2276", "none"): "auto",
    ("5f9e4d4901a9", "289e39e43629", "7a4bd36a3715"): "auto",
    ("5f9e4d4901a9", "4431cf3be3cf", "7a4bd36a3715"): "auto",
    ("5f9e4d4901a9", "95fd1f3fbf2e", "7a4bd36a3715"): "auto",
    ("5f9e4d4901a9", "95fd1f3fbf2e", "none"): "auto",
    ("5f9e4d4901a9", "ae4f4c26e2b8", "7a4bd36a3715"): "auto",
    ("6b9e4e7fb171", "e9c39c8eaa20", "none"): "auto",
    ("6e046044df8a", "3a72ec74c497", "none"): "auto",
    ("79489a52be45", "c4292abe69bd", "none"): "auto",
    ("7e226e34bfac", "b40a2e225560", "none"): "auto",
    ("7f332727f9a3", "6ff40ef5f720", "none"): "auto",
    ("83cdf8c3a34f", "76ee50ce0f16", "39843582ec5b"): "auto",
    ("91d9cf86906f", "626546e7c432", "none"): "auto",
    ("9355eae89d40", "310338e61ba3", "none"): "auto",
    ("9fd55248d51d", "e63346cc0052", "none"): "auto",
    ("a39eed58008c", "07fcef06f230", "none"): "auto",
    ("a39eed58008c", "a213591dfbd2", "none"): "auto",
    ("aeb13307a71a", "e171c5722e6e", "39843582ec5b"): "auto",
    ("b9e87783a977", "56a114b42f20", "39843582ec5b"): "auto",
    ("c0382117ea32", "889dc7103f92", "39843582ec5b"): "auto",
    ("c4d6854a7437", "ed7643816191", "none"): "auto",
    ("c4d6854a7437", "fe847890f9e9", "none"): "auto",
    ("c8eab352ec6b", "58a0af81aa9e", "39843582ec5b"): "auto",
    ("cc8d3a0ce364", "07c06dfe7534", "none"): "auto",
    ("cc8d3a0ce364", "5437419ca29c", "none"): "auto",
    ("cc8d3a0ce364", "626546e7c432", "none"): "auto",
    ("cc8d3a0ce364", "dedcf956e5c6", "none"): "auto",
    ("cd3384627aac", "a52bd7378fe5", "none"): "auto",
    ("d0432ad8b1c2", "0d4bbd84af72", "none"): "auto",
    ("d0432ad8b1c2", "4dc297016b57", "none"): "auto",
    ("d0432ad8b1c2", "dc3a0c262227", "none"): "auto",
    ("d241a60d5e8f", "c60e0b1c7f35", "none"): "auto",
    ("def76fb08697", "fdad45c33efd", "39843582ec5b"): "auto",
    ("df1d8d5ec5d0", "78aa7d93ce6b", "none"): "auto",
    ("df1d8d5ec5d0", "b64a40c1c702", "none"): "auto",
    ("eeaa9875b23b", "none", "none"): "auto",
    ("fe000e3ed39e", "77e6d30874c1", "7a4bd36a3715"): "auto",
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    ws = _words(text)
    return {tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))}


def _norm_code(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(c).upper())


def _discover_and_load_all_local_tokenizers() -> list[tuple[tuple[str, str, str], str, str, object]]:
    import os
    from transformers import AutoTokenizer

    roots = (
        Path("/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d"),
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/data1/ken/models"),
        Path("/data1/vllm_cache/stage"),
        Path.home() / ".cache" / "grpo_local" / "root" / "models",
    )
    tfiles = ("tokenizer.json", "vocab.txt", "vocab.json", "spiece.model", "tokenizer.model")
    cfg_files = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
    supp_files = ("merges.txt",)
    skip_dirs = frozenset({"blobs", "refs", "xet", "chunk-cache", "__pycache__", "node_modules"})
    inode_hash: dict[tuple[int, int], str] = {}

    def _fhash(fp: Path) -> str:
        st = fp.stat()
        ikey = (st.st_dev, st.st_ino)
        if ikey not in inode_hash:
            inode_hash[ikey] = hashlib.sha256(fp.read_bytes()).hexdigest()[:12]
        return inode_hash[ikey]

    def _combo_hash(d: Path, names: tuple[str, ...]) -> str:
        h = hashlib.sha256()
        any_f = False
        for nm in names:
            fp = d / nm
            try:
                if fp.is_file() and fp.stat().st_size > 0:
                    any_f = True
                    h.update(nm.encode() + b"\0" + _fhash(fp).encode() + b"\0")
            except OSError:
                pass
        return h.hexdigest()[:12] if any_f else "none"

    by_key: dict[tuple[str, str, str], list[tuple[Path, str]]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for dp, dns, fns in os.walk(root, followlinks=False):
            d = Path(dp)
            has_tok = False
            for fname in tfiles:
                if fname in fns:
                    fp = d / fname
                    try:
                        if fp.is_file() and fp.stat().st_size > 0:
                            ph = _fhash(fp)
                            ch = _combo_hash(d, cfg_files)
                            sh = _combo_hash(d, supp_files)
                            by_key.setdefault((ph, ch, sh), []).append((d, fname))
                            has_tok = True
                            break
                    except OSError:
                        pass
            if has_tok and d.parent.name == "snapshots":
                dns[:] = []
            else:
                dns[:] = [
                    x
                    for x in sorted(dns)
                    if not x.startswith(("datasets--", "spaces--", "kernels--", ".")) and x not in skip_dirs
                ]

    toks: list[tuple[tuple[str, str, str], str, str, object]] = []
    for key, items in sorted(by_key.items()):
        loaded = False
        last_err: Exception | None = None
        for d, _ in items:
            try:
                t = AutoTokenizer.from_pretrained(str(d), local_files_only=True, trust_remote_code=False)
                toks.append((key, d.name, "auto", t))
                loaded = True
                break
            except Exception as exc:
                last_err = exc
        if not loaded:
            raise RuntimeError(f"Config-aware AutoTokenizer load failed for {key} from {items}: {last_err}")
    return toks


def _count_toks(entry: tuple[tuple[str, str, str], str, str, object], text: str) -> int:
    _, _, _, t = entry
    return int(len(t.encode(text, add_special_tokens=False)))  # type: ignore[attr-defined]


def _kazi_aoual_z(Z_raw: np.ndarray, v_raw: np.ndarray) -> tuple[float, float, float]:
    n = len(Z_raw)
    Z = np.where(np.isnan(Z_raw), 0.0, Z_raw)
    Z = Z - Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True)
    Z = Z[:, sd[0] > 1e-12] / sd[:, sd[0] > 1e-12]
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    r = min(len(s), n - 1)
    U, s = U[:, :r], s[:r]
    lam = (s**2) / n
    r_eff = float((lam.sum() ** 2) / (np.sum(lam**2) + 1e-18))
    v = v_raw - v_raw.mean()
    zs = []
    for gamma in (n * lam, lam / (lam + lam.mean())):
        Q = float(np.sum(gamma * (U.T @ v) ** 2) / n)
        T1 = float(gamma.sum())
        gp = np.zeros(n - 1)
        gp[:r] = gamma
        gb = T1 / (n - 1)
        Kd = (U**2) @ gamma
        S2, S4 = float(np.sum(v**2)), float(np.sum(v**4))
        mu = T1 * S2 / (n * (n - 1))
        c1 = ((n**2 - 3 * n + 3) * S2**2 - n * (n - 1) * S4) / (n * (n - 1) * (n - 2) * (n - 3))
        cD = (n * (n + 1) * S4 - 3 * (n - 1) * S2**2) / ((n - 1) * (n - 2) * (n - 3))
        var = (2.0 * c1 * float(np.sum((gp - gb) ** 2)) + cD * float(np.sum((Kd - T1 / n) ** 2))) / (n**2)
        zs.append((Q - mu) / math.sqrt(max(var, 1e-18)))
    return zs[0], zs[1], r_eff


def _collect_all_prior_polarity_words() -> set[str]:
    """Collect unambiguous polarity words from ALL 11 prior suites: R1..R10 + Power."""
    from benchmarks.swarm_bench_v1 import (
        adversarial_healthcare_dgps as r1,
        adversarial_healthcare_power_dgps as rp,
        adversarial_healthcare_r2_dgps as r2,
        adversarial_healthcare_r4_dgps as r4,
        adversarial_healthcare_r5_dgps as r5,
        adversarial_healthcare_r6_dgps as r6,
        adversarial_healthcare_r7_dgps as r7,
        adversarial_healthcare_r8_dgps as r8,
        adversarial_healthcare_r9_dgps as r9,
        adversarial_healthcare_r10_dgps as r10,
        adversarial_healthcare_unseen_text_dgps as r3,
    )

    def extract_pol(sents: list[str], labs: list[int]) -> set[str]:
        if not sents:
            return set()
        _, _, p, n = _unambiguous_polarity_tokens(sents, labs)
        return p | n

    def from_any(obj: object) -> set[str]:
        sents: list[str] = []
        labs: list[int] = []
        if dataclasses.is_dataclass(obj):
            for f in dataclasses.fields(obj):
                val = getattr(obj, f.name)
                if isinstance(val, dict):
                    for v in val.values():
                        if isinstance(v, dict):
                            for st, txts in v.items():
                                if any(w in st for w in ("affirmed", "present", "pos")):
                                    for tx in (txts if isinstance(txts, (list, tuple)) else [txts]):
                                        if isinstance(tx, str):
                                            sents.append(tx)
                                            labs.append(1)
                                elif any(w in st for w in ("negated", "absent", "neg")):
                                    for tx in (txts if isinstance(txts, (list, tuple)) else [txts]):
                                        if isinstance(tx, str):
                                            sents.append(tx)
                                            labs.append(0)
                        elif isinstance(v, (list, tuple)):
                            for sl in v:
                                if isinstance(sl, dict):
                                    for st, tx in sl.items():
                                        if isinstance(tx, str):
                                            if st == "affirmed_active":
                                                sents.append(tx)
                                                labs.append(1)
                                            elif st == "negated_absent":
                                                sents.append(tx)
                                                labs.append(0)
        elif isinstance(obj, dict):
            for v in obj.get("concept_slots", obj).values():
                if isinstance(v, (list, tuple)):
                    for sl in v:
                        if isinstance(sl, dict):
                            for st, tx in sl.items():
                                if st == "affirmed_active":
                                    sents.append(tx)
                                    labs.append(1)
                                elif st == "negated_absent":
                                    sents.append(tx)
                                    labs.append(0)
        return extract_pol(sents, labs)

    banned: set[str] = set()
    for lex in (
        r1.ADV_DEV_LEXICON, r1.ADV_SEALED_EVAL_LEXICON,
        r2.R2_DEV_LEXICON, r2.R2_SEALED_EVAL_LEXICON,
        rp.PWR_DEV_LEXICON, rp.PWR_SEALED_EVAL_LEXICON,
        r3.R3_DEV_CTX_LEXICON, r3.R3_DEV_Q_LEXICON, r3.R3_SEALED_CTX_LEXICON, r3.R3_SEALED_Q_LEXICON,
        r4.R4_DEV_CTX_LEXICON, r4.R4_DEV_Q_LEXICON, r4.R4_SEALED_CTX_LEXICON, r4.R4_SEALED_Q_LEXICON,
        r5.R5_DEV_CTX_LEXICON, r5.R5_DEV_Q_LEXICON, r5.R5_SEALED_CTX_LEXICON, r5.R5_SEALED_Q_LEXICON,
        r6.R6_SEALED_CTX_LEXICON, r6.R6_SEALED_Q_LEXICON,
        r9.R9_DEV_CTX_LEXICON, r9.R9_DEV_Q_LEXICON, r9.R9_SEALED_CTX_LEXICON, r9.R9_SEALED_Q_LEXICON,
        r10.R10_DEV_CTX_LEXICON, r10.R10_DEV_Q_LEXICON, r10.R10_SEALED_CTX_LEXICON, r10.R10_SEALED_Q_LEXICON,
    ):
        banned |= from_any(lex)
    s7, l7 = [], []
    for _, (one, two, _) in r7.R7_SEALED_LEXICON.items():
        for bank in (one, two):
            for pair in bank:
                s7.extend([pair[0], pair[1]])
                l7.extend([0, 1])
    banned |= extract_pol(s7, l7)
    s8, l8 = [], []
    for _, (_, negs, poss) in r8._PHRASES.items():
        for tx in negs:
            s8.append(tx); l8.append(0)
        for tx in poss:
            s8.append(tx); l8.append(1)
    banned |= extract_pol(s8, l8)
    return banned


def _collect_all_prior_clinical_codes() -> set[str]:
    bench_dir = Path(dg.__file__).resolve().parent
    code_pat = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$|^[0-9]{5}$")
    prior_codes: set[str] = set()
    for p in sorted(bench_dir.glob("adversarial_healthcare*.py")):
        if p.name == "adversarial_healthcare_r11_dgps.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and code_pat.match(node.value):
                prior_codes.add(_norm_code(node.value))
    return prior_codes


def _collect_r11_codes(split: str) -> set[str]:
    cb = dg._ROUTINE_CODES[split]
    out: set[str] = set()
    for v in cb.values():
        if isinstance(v, str):
            out.add(_norm_code(v))
        elif isinstance(v, (tuple, list)):
            for item in v:
                if isinstance(item, str):
                    out.add(_norm_code(item))
    return out


# ---------------------------------------------------------------------------
# 1. Manifest Integrity, Coverage, Code/Unit Disjointness, & Study-Dimension Balance
# ---------------------------------------------------------------------------


def test_manifests_coverage_dimension_balance_and_dev_sealed_disjointness():
    assert dg.get_adversarial_healthcare_r11_sealed_eval_laws is dg.get_adversarial_healthcare_r11_sealed_laws
    assert dg.compute_r11_sealed_eval_manifest is dg.compute_r11_sealed_manifest
    assert len(DEV_LAWS) == 34
    assert len(SEALED_LAWS) == 34
    assert len({law.law_id for law in ALL_LAWS}) == 68
    assert len({law.stream for law in ALL_LAWS}) == 68
    assert "np.empty(" not in Path(dg.__file__).read_text(encoding="utf-8")

    for split_name, laws, expected_draws in (("dev", DEV_LAWS, (0, 1, 2, 3)), ("sealed_eval", SEALED_LAWS, tuple(range(8)))):
        assert {law.stress_family for law in laws} == {"F1", "F2", "F3", "F4", "F5", "F6", "F7"}
        assert {law.outcome_type for law in laws} == {"binary", "continuous", "rmst"}
        assert sum(1 for law in laws if law.structurally_identified) == 31
        assert sum(1 for law in laws if not law.structurally_identified) == 3
        assert sum(1 for law in laws if law.ate_feasible) == 28
        assert sum(1 for law in laws if not law.ate_feasible) == 6
        assert sum(1 for law in laws if law.has_numeric_ablations) == 4
        assert {law.family_id for law in laws if law.has_numeric_ablations} == {
            "f3_numeric_notes_bin",
            "f3_numeric_notes_cont",
            "f3_numeric_notes_rmst",
            "f3_numeric_single_unit",
        }
        assert sum(1 for law in laws if law.numeric_unit_regime == "mixed_si") == 3
        assert sum(1 for law in laws if law.numeric_unit_regime == "single_unit") == 1
        assert sum(1 for law in laws if law.ate_feasible and law.cate_feasible) == 17
        assert sum(1 for law in laws if law.ate_feasible and law.cate_is_null_or_underpowered) == 11
        for law in laws:
            assert law.draws == expected_draws
            assert law.split == split_name

    # P1-R02 matched blinded (split, n_ctx, outcome_type, modality) support for all non-tiny traps
    for laws_sp, by_fam in ((DEV_LAWS, DEV_BY_FAM), (SEALED_LAWS, SEALED_BY_FAM)):
        assert by_fam["f5_dense_p_gt_n"].n_ctx == by_fam["f5_negctrl_highdim_rct"].n_ctx
        assert by_fam["f5_dense_p_gt_n"].n_ctx == by_fam["f5_negctrl_highdim_strong_iv"].n_ctx
        assert by_fam["f5_ess_collapse"].n_ctx == by_fam["f5_negctrl_supported_overlap"].n_ctx
        assert by_fam["f5_multiwin_positivity"].n_ctx == by_fam["f5_negctrl_sparse_positivity"].n_ctx
        assert by_fam["f5_rmst_followup_wall"].n_ctx == by_fam["f5_negctrl_sparse_rmst"].n_ctx
        assert by_fam["f5_pair_smooth_powered"].n_ctx == by_fam["f5_pair_smooth_underpowered"].n_ctx
        assert by_fam["f5_pair_tree_powered"].n_ctx == by_fam["f5_pair_tree_underpowered"].n_ctx
        assert by_fam["f5_negctrl_small_n_valid_rmst"].outcome_type == "rmst"
        assert by_fam["f7_partial_obs_positivity_wall"].outcome_type == "binary"
        feasible_tuples = {(l.split, l.n_ctx, l.outcome_type, l.modality) for l in laws_sp if l.ate_feasible}
        for trap_l in laws_sp:
            if (not trap_l.ate_feasible) and trap_l.family_id != "f5_tiny_n":
                assert (trap_l.split, trap_l.n_ctx, trap_l.outcome_type, trap_l.modality) in feasible_tuples

    m_dev = dg.compute_r11_dev_manifest()
    m_dev2 = dg.compute_r11_dev_manifest()
    m_sealed = dg.compute_r11_sealed_manifest()
    assert m_dev == m_dev2
    assert m_dev["manifest_sha256"] != m_sealed["manifest_sha256"]
    assert m_dev["generator"]["vocabulary_sha256"] != m_sealed["generator"]["vocabulary_sha256"]
    assert m_dev["generator"]["root"] != m_sealed["generator"]["root"]
    assert m_dev["generator"]["survival"] != m_sealed["generator"]["survival"]
    assert m_dev["generator"]["wide"] != m_sealed["generator"]["wide"]
    assert m_dev["generator"]["small_manual"] != m_sealed["generator"]["small_manual"]
    assert m_dev["generator"]["steep_wave"] != m_sealed["generator"]["steep_wave"]
    assert m_dev["generator"]["single_unit_wave"] != m_sealed["generator"]["single_unit_wave"]
    assert m_dev["generator"]["student_df"] != m_sealed["generator"]["student_df"]
    assert len(m_dev["laws"]) == 34 and len(m_dev["draws"]) == 4
    assert len(m_sealed["laws"]) == 34 and len(m_sealed["draws"]) == 8

    # Zero ICD-10-CM / CPT code overlap: dev vs sealed AND vs ALL R1..R10 + Power
    dev_codes = _collect_r11_codes("dev")
    sealed_codes = _collect_r11_codes("sealed_eval")
    prior_codes = _collect_all_prior_clinical_codes()
    assert len(dev_codes) >= 58 and len(sealed_codes) >= 58
    assert not (dev_codes & sealed_codes)
    assert not (dev_codes & prior_codes)
    assert not (sealed_codes & prior_codes)

    # Zero SI numeric unit overlap: all 18 R11 units mutually disjoint AND 0 overlap with R9 & R10!
    prior_units = {
        "lb", "kg", "mm", "cm", "mL", "dL", "nkat/L", "ukat/L", "mg/dL", "mg/mL", "pg/mL", "ng/mL",
        "umol/L", "mmol/L", "ug/L", "mg/L", "pg", "ng", "K/uL", "M/uL", "ug", "mg", "uL", "cc",
    }
    dev_mixed = {u for spec in dg._NUMERIC_UNIT_SPEC["dev"] for u in (spec[0], spec[2])}
    sealed_mixed = {u for spec in dg._NUMERIC_UNIT_SPEC["sealed_eval"] for u in (spec[0], spec[2])}
    dev_single = {u for u, _ in dg._SINGLE_UNIT_SPEC["dev"]}
    sealed_single = {u for u, _ in dg._SINGLE_UNIT_SPEC["sealed_eval"]}
    sets = (dev_mixed, sealed_mixed, dev_single, sealed_single)
    assert len(dev_mixed) == 6 and len(sealed_mixed) == 6 and len(dev_single) == 3 and len(sealed_single) == 3
    all_r11_units = dev_mixed | sealed_mixed | dev_single | sealed_single
    assert len(all_r11_units) == 18
    assert not (all_r11_units & prior_units)
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not (sets[i] & sets[j])
    for split in ("dev", "sealed_eval"):
        for u0, _, u1, _ in dg._NUMERIC_UNIT_SPEC[split]:
            assert len(u0) == len(u1)


# ---------------------------------------------------------------------------
# 2. Zero Minimal Pairs, All 50 Local Tokenizer Configs, Prior Disjointness, 4-Grams, & TinyOncBERT
# ---------------------------------------------------------------------------


def test_all_50_local_tokenizer_configs_parity_zero_minimal_pairs_prior_disjoint_and_fourgrams():
    sites = {
        "dev_ctx": dg.R11_DEV_CTX_LEXICON,
        "dev_q": dg.R11_DEV_Q_LEXICON,
        "sealed_ctx": dg.R11_SEALED_CTX_LEXICON,
        "sealed_q": dg.R11_SEALED_Q_LEXICON,
    }
    toks = _discover_and_load_all_local_tokenizers()
    discovered_map = {key: kind for key, _, kind, _ in toks}
    assert len({k[0] for k in discovered_map}) == 35
    assert len(discovered_map) == 50
    assert all(v == "auto" for v in discovered_map.values())
    assert discovered_map == _PINNED_LOCAL_TOKENIZER_CONFIGS

    for sname, lex in sites.items():
        fillers = lex["filler"]
        assert len(fillers) == 10
        for cname, slots in lex["concept_slots"].items():
            assert len(slots) == 6
            for idx, sl in enumerate(slots):
                wn = sl["negated_absent"].split()
                wp = sl["affirmed_active"].split()
                assert sum(1 for a, b in zip(wn, wp) if a != b) >= 3, f"Minimal pair on {sname}.{cname}[{idx}]"
                states = ["negated_absent", "affirmed_active"] + (["missing_placeholder"] if cname == "c5" else [])
                sents = [sl[st] for st in states]
                ref_s = sents[0]
                for s in sents:
                    assert len(s) == len(ref_s)
                    assert [len(w) for w in s.split()] == [len(w) for w in ref_s.split()]
                    assert not any(c.isdigit() for c in s)
                    assert "," not in s and "-" not in s
                    assert sum(c.isupper() for c in s) == 1
                for tok_entry in toks:
                    ref_tot = _count_toks(tok_entry, ref_s)
                    ref_w = [_count_toks(tok_entry, w) for w in ref_s.rstrip(".").split()]
                    for s in sents[1:]:
                        assert _count_toks(tok_entry, s) == ref_tot
                        assert [_count_toks(tok_entry, w) for w in s.rstrip(".").split()] == ref_w
                    for f in fillers:
                        ref_f1 = _count_toks(tok_entry, f"{ref_s} {f}")
                        ref_f2 = _count_toks(tok_entry, f"{f} {ref_s}")
                        for s in sents[1:]:
                            assert _count_toks(tok_entry, f"{s} {f}") == ref_f1
                            assert _count_toks(tok_entry, f"{f} {s}") == ref_f2

    # Zero assertion-word reuse DEV vs SEALED (0% overlap, AUROC == 0.5000) & ALL R1..R10+Power!
    dev_combined = {"concept_slots": {k: dg.R11_DEV_CTX_LEXICON["concept_slots"][k] + dg.R11_DEV_Q_LEXICON["concept_slots"][k] for k in dg.R11_DEV_CTX_LEXICON["concept_slots"]}}
    sealed_combined = {"concept_slots": {k: dg.R11_SEALED_CTX_LEXICON["concept_slots"][k] + dg.R11_SEALED_Q_LEXICON["concept_slots"][k] for k in dg.R11_SEALED_CTX_LEXICON["concept_slots"]}}
    for comb in (dev_combined, sealed_combined):
        comb["concept_slots"]["c5"] = tuple({"negated_absent": sl["negated_absent"], "affirmed_active": sl["affirmed_active"]} for sl in comb["concept_slots"]["c5"])
    rep = audit_site_lexicon_assertion_disjointness({"dev": dev_combined, "sealed": sealed_combined}, max_transfer_auroc=0.55, require_zero_shared_polarity_tokens=True)
    assert rep["passed"] and rep["max_observed_transfer_auroc"] == pytest.approx(0.5, abs=1e-9)

    banned_prior = _collect_all_prior_polarity_words()
    assert len(banned_prior) >= 1240
    for split_name, comb in (("dev", dev_combined), ("sealed", sealed_combined)):
        sents, labs = [], []
        for slots in comb["concept_slots"].values():
            for sl in slots:
                sents.extend([sl["negated_absent"], sl["affirmed_active"]])
                labs.extend([0, 1])
        _, _, p_toks, n_toks = _unambiguous_polarity_tokens(sents, labs)
        assert len(p_toks | n_toks) == 36
        assert not ((p_toks | n_toks) & banned_prior), f"Prior polarity overlap on {split_name}"

    # Zero 4-gram overlap: DEV vs SEALED, ALL 4 numeric laws rendered ctx <-> q (48 draws!), AND ALL prior benchmark files!
    def _collect_rendered_fgs(ctx_lx, q_lx, bp_dict, num_m, num_s, dist_m, dist_s) -> set[tuple[str, ...]]:
        fg: set[tuple[str, ...]] = set()
        for sk, lex in (("ctx", ctx_lx), ("q", q_lx)):
            bps = bp_dict[sk]
            dists = dist_m[sk] + dist_s[sk]
            for b in bps:
                fg.update(_fourgrams(b))
            for f in lex["filler"]:
                fg.update(_fourgrams(f))
            for slots in lex["concept_slots"].values():
                for sl in slots:
                    for txt in sl.values():
                        fg.update(_fourgrams(txt))
                        for f in lex["filler"]:
                            fg.update(_fourgrams(f"{txt} {f}"))
                            fg.update(_fourgrams(f"{f} {txt}"))
                        for b in bps:
                            fg.update(_fourgrams(f"{b} {txt}"))
                            fg.update(_fourgrams(f"{txt} {b}"))
            nsents = [t.format(val="5.00") for tb in (num_m, num_s) for ts in tb[sk].values() for t in ts]
            for s1 in nsents:
                fg.update(_fourgrams(s1))
                for s2 in (*dists, *lex["filler"], *bps):
                    fg.update(_fourgrams(f"{s1} {s2}"))
                    fg.update(_fourgrams(f"{s2} {s1}"))
            for d_s in dists:
                fg.update(_fourgrams(d_s))
        return fg

    dev_fg = _collect_rendered_fgs(
        dg.R11_DEV_CTX_LEXICON, dg.R11_DEV_Q_LEXICON, dg.R11_DEV_BOILERPLATE,
        dg.R11_DEV_NUMERIC_TEMPLATES, dg.R11_DEV_SINGLE_UNIT_TEMPLATES,
        dg._NUMERIC_DISTRACTORS["dev"], dg._SINGLE_UNIT_DISTRACTORS["dev"],
    )
    sealed_fg = _collect_rendered_fgs(
        dg.R11_SEALED_CTX_LEXICON, dg.R11_SEALED_Q_LEXICON, dg.R11_SEALED_BOILERPLATE,
        dg.R11_SEALED_NUMERIC_TEMPLATES, dg.R11_SEALED_SINGLE_UNIT_TEMPLATES,
        dg._NUMERIC_DISTRACTORS["sealed_eval"], dg._SINGLE_UNIT_DISTRACTORS["sealed_eval"],
    )
    assert not (dev_fg & sealed_fg)

    for num_law in [l for l in ALL_LAWS if l.has_numeric_ablations]:
        for d_rend in num_law.draws:
            st_n, _ = num_law.sample_draw(d_rend)
            assert st_n.histories_ctx is not None and st_n.histories_q is not None
            for tok_pat in (r"[a-z]+", r"\S+"):
                c_rend: set[tuple[str, ...]] = set()
                q_rend: set[tuple[str, ...]] = set()
                for hs_r, dest in ((st_n.histories_ctx, c_rend), (st_n.histories_q, q_rend)):
                    for h in hs_r:
                        for nt in h.notes:
                            toks_n = re.findall(tok_pat, nt.text.lower())
                            dest.update(tuple(toks_n[i : i + 4]) for i in range(max(0, len(toks_n) - 3)))
                assert not (c_rend & q_rend), f"Rendered numeric ctx<->q 4-gram overlap ({tok_pat}) on {num_law.law_id} d={d_rend}"

    bench_dir = Path(dg.__file__).resolve().parent
    prior_fg: set[tuple[str, ...]] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "r11" in p.name:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value:
                prior_fg.update(_fourgrams(node.value))
    assert not (dev_fg & prior_fg)
    assert not (sealed_fg & prior_fg)


def test_tinyoncbert_ctx_to_q_isolated_filler_and_copyforward_transfer():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tb_path = "/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d"
    tb_tok = AutoTokenizer.from_pretrained(tb_path, local_files_only=True, trust_remote_code=False)
    tb_mod = AutoModel.from_pretrained(tb_path, local_files_only=True).eval()

    @torch.no_grad()
    def _embed(texts: list[str], max_length: int = 256) -> np.ndarray:
        enc = tb_tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        out = tb_mod(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        return ((out * mask).sum(1) / mask.sum(1).clamp(min=1.0)).cpu().numpy()

    def _strip_repeated_boilerplate(notes_seq: tuple[str, ...]) -> str:
        counts: dict[str, int] = {}
        split_notes = [[s.strip() for s in nt.split(".") if s.strip()] for nt in notes_seq]
        for sents in split_notes:
            for s in set(sents):
                counts[s] = counts.get(s, 0) + 1
        novel = [s for s in split_notes[-1] if counts.get(s, 0) == 1]
        return ". ".join(novel) + "."

    for split, ctx_lx, q_lx in (
        ("dev", dg.R11_DEV_CTX_LEXICON, dg.R11_DEV_Q_LEXICON),
        ("sealed_eval", dg.R11_SEALED_CTX_LEXICON, dg.R11_SEALED_Q_LEXICON),
    ):
        bp_ctx = dg._boilerplate_for(split, False)
        bp_q = dg._boilerplate_for(split, True)
        for mode, min_auc, min_mean, mlen in (
            ("isolated", 0.95, 0.98, 256),
            ("fillers_all10", 0.90, 0.95, 256),
            ("copyforward_single_note", 0.85, 0.92, 256),
            ("copyforward_3note_concat", 0.70, 0.82, 512),
            ("copyforward_3note_dedup", 0.90, 0.95, 256),
            ("copyforward_4note_confound_dedup", 0.90, 0.95, 256),
        ):
            mode_aucs: list[float] = []
            for ck in sorted(ctx_lx["concept_slots"].keys()):
                c_slots = ctx_lx["concept_slots"][ck]
                q_slots = q_lx["concept_slots"][ck]
                if mode == "isolated":
                    tr_t = [sl["negated_absent"] for sl in c_slots] + [sl["affirmed_active"] for sl in c_slots]
                    te_t = [sl["negated_absent"] for sl in q_slots] + [sl["affirmed_active"] for sl in q_slots]
                elif mode == "fillers_all10":
                    tr_t = [f"{sl['negated_absent']} {fl}" for sl in c_slots for fl in ctx_lx["filler"]] + [f"{sl['affirmed_active']} {fl}" for sl in c_slots for fl in ctx_lx["filler"]]
                    te_t = [f"{sl['negated_absent']} {fl}" for sl in q_slots for fl in q_lx["filler"]] + [f"{sl['affirmed_active']} {fl}" for sl in q_slots for fl in q_lx["filler"]]
                elif mode == "copyforward_single_note":
                    tr_t = [f"{bp} {sl['negated_absent']}" for sl in c_slots for bp in bp_ctx] + [f"{bp} {sl['affirmed_active']}" for sl in c_slots for bp in bp_ctx]
                    te_t = [f"{bp} {sl['negated_absent']}" for sl in q_slots for bp in bp_q] + [f"{bp} {sl['affirmed_active']}" for sl in q_slots for bp in bp_q]
                else:
                    def _build_notes(slots, bps, fillers, stale_slots, dedup: bool, n4: bool) -> list[str]:
                        out_t: list[str] = []
                        for lbl_k in ("negated_absent", "affirmed_active"):
                            for si, sl in enumerate(slots):
                                for bi, bp in enumerate(bps):
                                    f1, f2, f3 = fillers[(si + bi) % len(fillers)], fillers[(si + bi + 3) % len(fillers)], fillers[(si + bi + 7) % len(fillers)]
                                    if n4:
                                        st_s = stale_slots[(si + bi) % len(stale_slots)]["affirmed_active" if (si + bi) % 2 == 0 else "negated_absent"]
                                        ntup: tuple[str, ...] = (f"{bp} {st_s} {f1}", f"{bp} {st_s} {f2}", f"{bp} {st_s} {f3}", f"{bp} {sl[lbl_k]} {f1}")
                                    else:
                                        ntup = (f"{bp} {f1}", f"{bp} {f2}", f"{bp} {sl[lbl_k]} {f3}")
                                    out_t.append(_strip_repeated_boilerplate(ntup) if dedup else " ".join(ntup))
                        return out_t
                    other_k = "c1" if ck != "c1" else "c2"
                    tr_t = _build_notes(c_slots, bp_ctx, ctx_lx["filler"], ctx_lx["concept_slots"][other_k], "dedup" in mode, "4note" in mode)
                    te_t = _build_notes(q_slots, bp_q, q_lx["filler"], q_lx["concept_slots"][other_k], "dedup" in mode, "4note" in mode)
                y_tr = [0] * (len(tr_t) // 2) + [1] * (len(tr_t) // 2)
                y_te = [0] * (len(te_t) // 2) + [1] * (len(te_t) // 2)
                E_tr, E_te = _embed(tr_t, max_length=mlen), _embed(te_t, max_length=mlen)
                mu_tr, sd_tr = E_tr.mean(axis=0, keepdims=True), E_tr.std(axis=0, keepdims=True) + 1e-6
                clf = LogisticRegression(C=5.0, max_iter=1000).fit((E_tr - mu_tr) / sd_tr, y_tr)
                auc = float(roc_auc_score(y_te, clf.predict_proba((E_te - mu_tr) / sd_tr)[:, 1]))
                assert auc >= min_auc, f"TinyOncBERT {split} {mode} {ck} AUROC={auc:.4f} < {min_auc}"
                mode_aucs.append(auc)
            assert float(np.mean(mode_aucs)) >= min_mean

    # Exact 3-subtoken TinyOncBERT parity across ALL patient mantissas & BOTH decimal shifts (B=0 X.XX vs B=1 XX.X)
    for split in ("dev", "sealed_eval"):
        for lo_b, hi_b, dec in dg._NUMERIC_DISP_BOUNDS[split]:
            sc = 10**dec
            for k_int in range(int(round(lo_b * sc)), int(round(hi_b * sc)) + 1):
                m_v = k_int / float(sc)
                assert len(tb_tok.encode(f"{m_v:.2f}", add_special_tokens=False)) == 3
                assert len(tb_tok.encode(f"{10.0 * m_v:.1f}", add_special_tokens=False)) == 3


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f1_skewed_bin"],
        DEV_BY_FAM["f4_ric_orthog_bin"],
        DEV_BY_FAM["f5_rmst_followup_wall"],
        DEV_BY_FAM["f7_copyforward_confound"],
        SEALED_BY_FAM["f1_skewed_bin"],
        SEALED_BY_FAM["f4_ric_orthog_bin"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
        SEALED_BY_FAM["f7_copyforward_confound"],
    ],
    ids=lambda l: l.law_id,
)
def test_empirical_content_free_and_tokenizer_surface_controls_collapse(law):
    small = replace(law, n_ctx=450, n_q=200)
    study, truth = small.sample_draw(0)
    assert study.histories_ctx is not None and study.histories_q is not None
    if law.family_id == "f1_skewed_bin":
        for h in study.histories_ctx + study.histories_q:
            assert len(h.notes) == 3
    if law.family_id == "f7_copyforward_confound":
        for h in study.histories_ctx + study.histories_q:
            assert len(h.notes) == 4
    cf = evaluate_content_free_surface_controls(
        study, truth,
        concept_labels_ctx=truth.metadata.get("concept_labels_ctx"),
        concept_labels_q=truth.metadata.get("concept_labels_q"),
        include_within_ctx_oof=True,
    )
    ts = evaluate_tokenizer_surface_controls(
        study, truth,
        concept_labels_ctx=truth.metadata.get("concept_labels_ctx"),
        concept_labels_q=truth.metadata.get("concept_labels_q"),
        include_within_ctx_oof=True,
    )
    for fam_res in cf["families"].values():
        assert fam_res["prop_r2"] <= 0.12
        assert fam_res["within_ctx_prop_r2"] <= 0.12
        for key in ("concept_auroc", "within_ctx_concept_auroc"):
            if key in fam_res:
                for auc in fam_res[key].values():
                    assert 0.38 <= auc <= 0.62
    for fam_res in ts["families"].values():
        assert fam_res["prop_r2"] <= 0.12
        assert fam_res["within_ctx_prop_r2"] <= 0.12


# ---------------------------------------------------------------------------
# 3. Anti-Shortcut Checks: Small X_manual, Encounters, Mixed-SI & Single-Unit Numeric Notes, Wide Panels
# ---------------------------------------------------------------------------


def test_small_manual_zero_shortcuts_and_analytic_tv():
    for law in (DEV_BY_FAM["f1_skewed_bin"], SEALED_BY_FAM["f1_skewed_bin"]):
        cutoffs = dg._small_manual_cutoffs(law)
        assert len(cutoffs) >= 2
        for _, c_grid, u_cut in cutoffs:
            assert abs(u_cut - float(ndtr(c_grid))) < 1e-12
            assert 0.30 <= u_cut <= 0.70
        st, tr = law.sample_draw(0)
        assert st.X_manual_ctx is not None
        active = set(tr.active_manual_cols)
        assert len(active) == len(cutoffs)
        inactive = [c for c in range(st.X_manual_ctx.shape[1]) if c not in active]
        assert len(inactive) >= 8
        for c in inactive:
            r = abs(float(np.corrcoef(st.X_manual_ctx[:, c], tr.metadata["true_prop_ctx"])[0, 1]))
            assert r <= 0.15


def test_encounter_zero_setting_chronology_availability_shortcuts():
    for law in (DEV_BY_FAM["f3_rare_enc_partial_sys"], SEALED_BY_FAM["f3_rare_enc_partial_sys"]):
        st, tr = law.sample_draw(0)
        assert st.histories_ctx is not None and st.histories_q is not None
        settings_list = list(dg._ENCOUNTER_SETTINGS[law.split])

        def _setting_feats(hs):
            X = np.zeros((len(hs), len(settings_list) + 1), dtype=np.float64)
            for i, h in enumerate(hs):
                encs = h.encounters or ()
                X[i, -1] = float(len(encs))
                for v in encs:
                    if v.setting in settings_list:
                        X[i, settings_list.index(v.setting)] += 1.0
            return X

        Xc, Xq = _setting_feats(st.histories_ctx), _setting_feats(st.histories_q)
        for yc, yq in ((tr.metadata["true_prop_ctx"], tr.prop_q), (tr.metadata["true_y0_ctx"], tr.mu0_q)):
            assert r2_score(yq, Ridge(alpha=1.0).fit(Xc, yc).predict(Xq)) <= 0.05


def _round_display_numeric_batch(split: str, raw_disp: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw_disp, dtype=np.float64)
    for j, (lo_b, hi_b, dec) in enumerate(dg._NUMERIC_DISP_BOUNDS[split]):
        for col in (2 * j, 2 * j + 1):
            v = raw_disp[:, col]
            out[:, col] = np.where(v >= 10.0, np.clip(np.round(v, 1), 10.0 * lo_b, 10.0 * hi_b), np.clip(np.round(v, dec), lo_b, hi_b))
    return out


def _build_58_numeric_family_features(
    seq: np.ndarray, srq: np.ndarray, ldeq: np.ndarray, ldrq: np.ndarray,
    dseq: np.ndarray, dsrq: np.ndarray, rveq: np.ndarray, rvrq: np.ndarray,
    fleq: np.ndarray, flrq: np.ndarray, wdeq: np.ndarray, wdrq: np.ndarray,
    *, m_ld: float, m_ds: float, m_rv: float, m_fl: float, m_wd: float,
    pool_rv_sorted: np.ndarray, ld_priors: dict[int, float],
) -> dict[str, np.ndarray]:
    n_pool = float(len(pool_rv_sorted))
    mid_e = 0.5 * (np.searchsorted(pool_rv_sorted, rveq, side="left") + np.searchsorted(pool_rv_sorted, rveq, side="right")) / n_pool
    mid_r = 0.5 * (np.searchsorted(pool_rv_sorted, rvrq, side="left") + np.searchsorted(pool_rv_sorted, rvrq, side="right")) / n_pool
    f3_e = np.minimum(2.0, np.floor(6.0 * np.abs(mid_e - 0.5))) - 1.0
    f3_r = np.minimum(2.0, np.floor(6.0 * np.abs(mid_r - 0.5))) - 1.0
    cf_e, cf_r = np.abs(mid_e - 0.5) - 0.25, np.abs(mid_r - 0.5) - 0.25
    cos_e, cos_r = np.cos(2.0 * math.pi * mid_e), np.cos(2.0 * math.pi * mid_r)
    add_feats: dict[str, np.ndarray] = {
        "tf_lead_raw": srq * ldrq - seq * ldeq,
        "tf_lead_cen": srq * (ldrq - m_ld) - seq * (ldeq - m_ld),
        "tf_lead_sq": srq * (ldrq**2) - seq * (ldeq**2),
        "tf_lead_csq": srq * ((ldrq - m_ld) ** 2) - seq * ((ldeq - m_ld) ** 2),
        "tf_log_dint_raw": srq * dsrq - seq * dseq,
        "tf_log_dint_cen": srq * (dsrq - m_ds) - seq * (dseq - m_ds),
        "tf_log_dint_sq": srq * (dsrq**2) - seq * (dseq**2),
        "tf_log_dint_csq": srq * ((dsrq - m_ds) ** 2) - seq * ((dseq - m_ds) ** 2),
        "tf_raw_raw": srq * rvrq - seq * rveq,
        "tf_raw_cen": srq * (rvrq - m_rv) - seq * (rveq - m_rv),
        "tf_raw_sq": srq * (rvrq**2) - seq * (rveq**2),
        "tf_raw_csq": srq * ((rvrq - m_rv) ** 2) - seq * ((rveq - m_rv) ** 2),
        "tf_frac_raw": srq * flrq - seq * fleq,
        "tf_frac_cen": srq * (flrq - m_fl) - seq * (fleq - m_fl),
        "tf_frac_sq": srq * (flrq**2) - seq * (fleq**2),
        "tf_frac_csq": srq * ((flrq - m_fl) ** 2) - seq * ((fleq - m_fl) ** 2),
        "tf_width_raw": srq * wdrq - seq * wdeq,
        "tf_width_cen": srq * (wdrq - m_wd) - seq * (wdeq - m_wd),
        "tf_width_sq": srq * (wdrq**2) - seq * (wdeq**2),
        "tf_width_csq": srq * ((wdrq - m_wd) ** 2) - seq * ((wdeq - m_wd) ** 2),
        "tf_rank_cos": srq * cos_r - seq * cos_e,
        "tf_fold3": srq * f3_r - seq * f3_e,
        "tf_cont_fold": srq * cf_r - seq * cf_e,
    }
    ss_feats: dict[str, np.ndarray] = {
        "tf_ss_lead_lin": (seq * srq) * (ldrq - ldeq),
        "tf_ss_lead_sq": (seq * srq) * (ldrq**2 - ldeq**2),
        "tf_ss_lead_csq": (seq * srq) * ((ldrq - m_ld) ** 2 - (ldeq - m_ld) ** 2),
        "tf_ss_log_dint_lin": (seq * srq) * (dsrq - dseq),
        "tf_ss_log_dint_sq": (seq * srq) * (dsrq**2 - dseq**2),
        "tf_ss_log_dint_csq": (seq * srq) * ((dsrq - m_ds) ** 2 - (dseq - m_ds) ** 2),
        "tf_ss_raw_lin": (seq * srq) * (rvrq - rveq),
        "tf_ss_raw_sq": (seq * srq) * (rvrq**2 - rveq**2),
        "tf_ss_raw_csq": (seq * srq) * ((rvrq - m_rv) ** 2 - (rveq - m_rv) ** 2),
        "tf_ss_frac_lin": (seq * srq) * (flrq - fleq),
        "tf_ss_frac_sq": (seq * srq) * (flrq**2 - fleq**2),
        "tf_ss_frac_csq": (seq * srq) * ((flrq - m_fl) ** 2 - (fleq - m_fl) ** 2),
        "tf_ss_width_lin": (seq * srq) * (wdrq - wdeq),
        "tf_ss_width_sq": (seq * srq) * (wdrq**2 - wdeq**2),
        "tf_ss_width_csq": (seq * srq) * ((wdrq - m_wd) ** 2 - (wdeq - m_wd) ** 2),
        "tf_ss_rank_cos": (seq * srq) * (cos_r - cos_e),
        "tf_ss_fold3": (seq * srq) * (f3_r - f3_e),
        "tf_ss_cont_fold": (seq * srq) * (cf_r - cf_e),
    }
    for pct, w_bw in ((10, 0.10), (15, 0.15), (20, 0.20), (25, 0.25)):
        me_w = (np.abs(mid_e - 0.5) < 0.5 * w_bw).astype(float) - w_bw
        mr_w = (np.abs(mid_r - 0.5) < 0.5 * w_bw).astype(float) - w_bw
        add_feats[f"tf_mid{pct}"] = srq * mr_w - seq * me_w
        ss_feats[f"tf_ss_mid{pct}"] = (seq * srq) * (mr_w - me_w)
    for digit in range(1, 10):
        p_d = float(ld_priors[digit])
        add_feats[f"tf_single_ld_{digit}"] = srq * ((np.round(ldrq) == digit).astype(float) - p_d) - seq * ((np.round(ldeq) == digit).astype(float) - p_d)
    assert len(add_feats) == 36 and len(ss_feats) == 22
    out = {**add_feats, **ss_feats}
    assert len(out) == 58
    return out


def _eval_template_free_58_for_law(law: dg.R11Law) -> dict[str, list[float]]:
    tf_pat = re.compile(r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b")
    family_r2_vals: dict[str, list[float]] = {}
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None

        def _const_mentions(hs) -> set[tuple[str, str]]:
            nf: dict[tuple[str, str], int] = {}
            n_notes = 2 * len(hs)
            for h in hs:
                snotes = sorted(h.notes, key=lambda n: n.day)
                for nt in (snotes[0], snotes[-1]):
                    for tok_pair in set(tf_pat.findall(nt.text)):
                        nf[tok_pair] = nf.get(tok_pair, 0) + 1
            return {k for k, cnt in nf.items() if cnt >= max(6, int(0.03 * n_notes))}

        const_c, const_q = _const_mentions(st_d.histories_ctx), _const_mentions(st_d.histories_q)

        def _parse_split_tf(hs, const_mentions: set[tuple[str, str]]):
            e_list, r_list = [], []
            uc: dict[str, int] = {}
            co: dict[tuple[str, str], int] = {}
            for h in hs:
                snotes = sorted(h.notes, key=lambda n: n.day)
                em: dict[str, list[str]] = {}
                rm: dict[str, list[str]] = {}
                for mp, nt in ((em, snotes[0]), (rm, snotes[-1])):
                    for val_s, unit_s in tf_pat.findall(nt.text):
                        if (val_s, unit_s) in const_mentions:
                            continue
                        mp.setdefault(unit_s, []).append(val_s)
                    us_note = sorted(mp.keys())
                    for u_vis in us_note:
                        uc[u_vis] = uc.get(u_vis, 0) + 1
                    for i1 in range(len(us_note)):
                        for i2 in range(i1 + 1, len(us_note)):
                            co[(us_note[i1], us_note[i2])] = co.get((us_note[i1], us_note[i2]), 0) + 1
                e_list.append(em); r_list.append(rm)
            return e_list, r_list, uc, co

        ec_list, rc_list, uc_c, co_c = _parse_split_tf(st_d.histories_ctx, const_c)
        eq_list, rq_list, _, _ = _parse_split_tf(st_d.histories_q, const_q)
        freq_units = sorted(u for u, cnt in uc_c.items() if cnt >= 0.4 * len(st_d.histories_ctx))
        discovered_pairs: list[tuple[str, str]] = []
        used_u: set[str] = set()
        for i1, u1 in enumerate(freq_units):
            if u1 in used_u:
                continue
            for u2 in freq_units[i1 + 1 :]:
                if u2 in used_u:
                    continue
                if co_c.get((u1, u2), 0) == 0 and co_c.get((u2, u1), 0) == 0:
                    discovered_pairs.append((u1, u2))
                    used_u.update((u1, u2))
                    break
        assert len(discovered_pairs) == 3

        def _extract_pair_arrays(e_list, r_list, u1: str, u2: str):
            arrs: list[list[float]] = [[] for _ in range(12)]
            for em, rm in zip(e_list, r_list):
                for off, mp in ((0, em), (1, rm)):
                    if u1 in mp and u2 not in mp and len(mp[u1]) == 1:
                        vs, sgn = mp[u1][0], 1.0
                    elif u2 in mp and u1 not in mp and len(mp[u2]) == 1:
                        vs, sgn = mp[u2][0], -1.0
                    else:
                        vs, sgn = None, 0.0
                    arrs[off].append(sgn)
                    if vs is not None:
                        fv = float(vs)
                        arrs[2 + off].append(float(int(next(c for c in vs if c in "123456789"))))
                        arrs[4 + off].append(math.log(float(vs.replace(".", ""))))
                        arrs[6 + off].append(fv)
                        arrs[8 + off].append(math.log10(fv) - math.floor(math.log10(fv)))
                        arrs[10 + off].append(float(sum(ch.isdigit() for ch in vs)))
                    else:
                        for k in (2, 4, 6, 8, 10):
                            arrs[k + off].append(float("nan"))
            return tuple(np.array(x, dtype=np.float64) for x in arrs)

        for u1, u2 in discovered_pairs:
            _, _, ldec, ldrc, dsec, dsrc, rvec, rvrc, flec, flrc, wdec, wdrc = _extract_pair_arrays(ec_list, rc_list, u1, u2)
            seq, srq, ldeq, ldrq, dseq, dsrq, rveq, rvrq, fleq, flrq, wdeq, wdrq = _extract_pair_arrays(eq_list, rq_list, u1, u2)
            pld = np.concatenate([ldec[np.isfinite(ldec)], ldrc[np.isfinite(ldrc)]])
            pds = np.concatenate([dsec[np.isfinite(dsec)], dsrc[np.isfinite(dsrc)]])
            prv = np.sort(np.concatenate([rvec[np.isfinite(rvec)], rvrc[np.isfinite(rvrc)]]))
            pfl = np.concatenate([flec[np.isfinite(flec)], flrc[np.isfinite(flrc)]])
            pwd = np.concatenate([wdec[np.isfinite(wdec)], wdrc[np.isfinite(wdrc)]])
            valid = np.isfinite(rveq) & np.isfinite(rvrq) & (seq != 0.0) & (srq != 0.0)
            assert bool(np.all(valid))
            feats_58 = _build_58_numeric_family_features(
                seq[valid], srq[valid], ldeq[valid], ldrq[valid], dseq[valid], dsrq[valid],
                rveq[valid], rvrq[valid], fleq[valid], flrq[valid], wdeq[valid], wdrq[valid],
                m_ld=float(pld.mean()), m_ds=float(pds.mean()), m_rv=float(prv.mean()),
                m_fl=float(pfl.mean()), m_wd=float(pwd.mean()), pool_rv_sorted=prv,
                ld_priors={dig: float(np.mean(np.round(pld) == dig)) for dig in range(1, 10)},
            )
            for aname, feat in feats_58.items():
                for y_q in (tr_d.prop_q, tr_d.mu0_q, tr_d.cate_q):
                    yv = y_q[valid]
                    r2_atk = 0.0 if (len(feat) < 3 or np.std(feat) < 1e-12 or np.std(yv) < 1e-12) else float(np.corrcoef(feat, yv)[0, 1] ** 2)
                    family_r2_vals.setdefault(aname, []).append(r2_atk)
                    assert r2_atk <= 0.075, f"58-family {aname} leaked R^2={r2_atk:.5f} on {law.law_id} d={d}"
    assert len(family_r2_vals) == 58
    return family_r2_vals


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f3_numeric_notes_bin"],
        DEV_BY_FAM["f3_numeric_notes_cont"],
        DEV_BY_FAM["f3_numeric_notes_rmst"],
        SEALED_BY_FAM["f3_numeric_notes_bin"],
        SEALED_BY_FAM["f3_numeric_notes_cont"],
        SEALED_BY_FAM["f3_numeric_notes_rmst"],
    ],
    ids=lambda l: l.law_id,
)
def test_mixed_si_numeric_notes_ulp_c1_cliff_parsing_controls_and_58family_battery(law):
    bounds = dg._NUMERIC_DISP_BOUNDS[law.split]
    uspecs = dg._NUMERIC_UNIT_SPEC[law.split]
    role_keys = dg._NUMERIC_ROLE_KEYS[law.split]
    tbank_full = dg.R11_DEV_NUMERIC_TEMPLATES if law.split == "dev" else dg.R11_SEALED_NUMERIC_TEMPLATES

    # 1. Exact 0.0 ULP scalar == vector parity across 100% of attainable displayed values (BOTH B=0 X.XX AND B=1 XX.X)
    for j, (lo_b, hi_b, dec) in enumerate(bounds):
        scale = 10**dec
        grid_b0 = np.arange(int(round(lo_b * scale)), int(round(hi_b * scale)) + 1, dtype=np.float64) / float(scale)
        grid_b1 = np.round(10.0 * grid_b0, 1)
        grid = np.concatenate([grid_b0, grid_b1])
        raw6 = np.zeros((len(grid), 6), dtype=np.float64)
        for c in range(6):
            raw6[:, c] = grid
        for u_bit in (0, 1):
            uf6 = np.full((len(grid), 6), u_bit, dtype=np.int64)
            vec_c = dg._canonicalize_numeric_batch(law.split, raw6, uf6)[:, 2 * j]
            sca_pairs = [dg._format_si_value(law.split, 2 * j, float(v), u_bit) for v in grid]
            sca_c = np.array([p[1] for p in sca_pairs], dtype=np.float64)
            assert float(np.max(np.abs(vec_c - sca_c))) == 0.0
            for s_disp, _ in sca_pairs:
                num_part = s_disp.split()[0]
                assert len(num_part) == 4 and len(num_part.replace(".", "")) == 3

    # 2. Exact 6-Lock Klein-4 symmetries, global C^infinity one-sided C^1/C^2 checks, & neutral U_e == U_r
    _, _, c_star_w, _, _ = dg._STEEP_WAVE_CFG[law.split]
    for j, ((lo_b, hi_b, _), (_, f0, _, f1)) in enumerate(zip(bounds, uspecs)):
        lj10 = math.log10(hi_b / lo_b)
        assert lj10 < 0.495
        m_e = np.linspace(lo_b, hi_b, 16)
        m_r = np.linspace(hi_b, lo_b, 16)

        def _make_c(de_arr: np.ndarray, dr_arr: np.ndarray, fe: float, fr: float) -> np.ndarray:
            arr = np.ones((len(de_arr), 6), dtype=np.float64)
            arr[:, 2 * j] = de_arr * fe
            arr[:, 2 * j + 1] = dr_arr * fr
            return arr

        e_neu, a0_neu, _ = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
        for be_mul, br_mul in ((1.0, 1.0), (1.0, 10.0), (10.0, 1.0), (10.0, 10.0)):
            for fu in (f0, f1):
                es, a0s, _ = dg._eval_numeric_law(law, _make_c(m_e * be_mul, m_r * br_mul, fu, fu))
                np.testing.assert_allclose(es, e_neu[0], atol=1e-12)
                np.testing.assert_allclose(a0s.mu, a0_neu.mu[0], atol=1e-12)

        _, a0_base, _ = dg._eval_numeric_law(law, _make_c(m_e, m_r, f0, f1))
        _, a0_l1, _ = dg._eval_numeric_law(law, _make_c(m_e, 10.0 * m_r, f0, f1))
        _, a0_l2, _ = dg._eval_numeric_law(law, _make_c(m_e, m_r, f1, f0))
        _, a0_mswap, _ = dg._eval_numeric_law(law, _make_c(m_r, m_e, f0, f1))
        _, a0_dswap_diffb, _ = dg._eval_numeric_law(law, _make_c(10.0 * m_r, m_e, f0, f1))
        _, a0_l5, _ = dg._eval_numeric_law(law, _make_c(10.0 * m_e, m_r, f0, f1))
        _, a0_vswap, _ = dg._eval_numeric_law(law, _make_c(m_r, m_e, f1, f0))
        for a0_neg in (a0_l1, a0_l2, a0_mswap, a0_l5):
            np.testing.assert_allclose(0.5 * (a0_base.mu + a0_neg.mu), a0_neu.mu[0], atol=1e-11)
        np.testing.assert_allclose(0.5 * (a0_l1.mu + a0_dswap_diffb.mu), a0_neu.mu[0], atol=1e-11)
        np.testing.assert_allclose(a0_vswap.mu, a0_base.mu, atol=1e-11)

        def _eval_z_vec(z_vals: np.ndarray) -> np.ndarray:
            arr = np.ones((len(z_vals), 6), dtype=np.float64)
            arr[:, 2 * j + 1] = np.power(10.0, z_vals)
            e_z, a0_z, a1_z = dg._eval_numeric_law(law, arr)
            return np.vstack([e_z, a0_z.mu, a1_z.mu])

        h_fd = 1e-5
        for z_ctr in (-4.0, -3.0, -2.0, 2.0, 3.0, 4.0):
            for u_pt in (0.0, c_star_w * lj10, -c_star_w * lj10, lj10, -lj10, 0.50, -0.50):
                z0 = z_ctr + u_pt
                zs = np.array([z0 + k * h_fd for k in (-4, -3, -2, -1, 0, 1, 2, 3, 4)], dtype=np.float64)
                fv = _eval_z_vec(zs)
                d1_l = (3.0 * fv[:, 4] - 4.0 * fv[:, 3] + fv[:, 2]) / (2.0 * h_fd)
                d1_r = (-3.0 * fv[:, 4] + 4.0 * fv[:, 5] - fv[:, 6]) / (2.0 * h_fd)
                d2_l = (35.0 * fv[:, 4] - 104.0 * fv[:, 3] + 114.0 * fv[:, 2] - 56.0 * fv[:, 1] + 11.0 * fv[:, 0]) / (12.0 * h_fd * h_fd)
                d2_r = (35.0 * fv[:, 4] - 104.0 * fv[:, 5] + 114.0 * fv[:, 6] - 56.0 * fv[:, 7] + 11.0 * fv[:, 8]) / (12.0 * h_fd * h_fd)
                scale_f = np.maximum(1.0, np.abs(fv[:, 4]))
                assert float(np.max(np.abs(d1_r - d1_l) / (scale_f + np.abs(d1_l) + np.abs(d1_r)))) <= 1e-6
                assert float(np.max(np.abs(d2_r - d2_l) / (scale_f + np.abs(d2_l) + np.abs(d2_r)))) <= 5e-3
                if abs(u_pt) == 0.50:
                    assert float(np.max(np.abs(d1_l) / scale_f)) <= 1e-8 and float(np.max(np.abs(d1_r) / scale_f)) <= 1e-8

    # 3. Tier-1 N=250,000 display-rounded MC tolerance check (r^2 <= 0.001 across ALL 58 families)
    rng_pop = np.random.default_rng(20261108 + law.stream)
    rng_ref = np.random.default_rng(20261199 + law.stream)
    raw_ref = _round_display_numeric_batch(law.split, dg._draw_numeric_values(law.split, 250_000, rng_ref)[0])
    raw_pop_unr, uf_pop = dg._draw_numeric_values(law.split, 250_000, rng_pop)
    raw_pop = _round_display_numeric_batch(law.split, raw_pop_unr)
    canon_pop = dg._canonicalize_numeric_batch(law.split, raw_pop, uf_pop)
    np.testing.assert_array_equal(canon_pop, dg._canonicalize_numeric_batch(law.split, raw_pop_unr, uf_pop))
    e_pop, a0_pop, a1_pop = dg._eval_numeric_law(law, canon_pop)
    tgts_pop = (("prop", e_pop), ("mu0", a0_pop.mu), ("cate", a1_pop.mu - a0_pop.mu))
    for j, (_, _, dec) in enumerate(bounds):
        sc = float(10**dec)
        rv_ref = np.concatenate([raw_ref[:, 2 * j], raw_ref[:, 2 * j + 1]])
        m_ref = np.where(rv_ref >= 10.0, rv_ref / 10.0, rv_ref)
        di_ref = np.rint(m_ref * sc)
        ld_ref = np.floor(di_ref / 100.0)
        de_p, dr_p = raw_pop[:, 2 * j], raw_pop[:, 2 * j + 1]
        se_p, sr_p = np.where(uf_pop[:, 2 * j] == 1, 1.0, -1.0), np.where(uf_pop[:, 2 * j + 1] == 1, 1.0, -1.0)
        me_p, mr_p = np.where(de_p >= 10.0, de_p / 10.0, de_p), np.where(dr_p >= 10.0, dr_p / 10.0, dr_p)
        die, dir_ = np.rint(me_p * sc), np.rint(mr_p * sc)
        pop_feats = _build_58_numeric_family_features(
            se_p, sr_p, np.floor(die / 100.0), np.floor(dir_ / 100.0), np.log(die), np.log(dir_),
            de_p, dr_p, np.log10(de_p) - np.floor(np.log10(de_p)), np.log10(dr_p) - np.floor(np.log10(dr_p)),
            np.full_like(de_p, 3.0), np.full_like(dr_p, 3.0),
            m_ld=float(ld_ref.mean()), m_ds=float(np.log(di_ref).mean()), m_rv=float(rv_ref.mean()),
            m_fl=float((np.log10(rv_ref) - np.floor(np.log10(rv_ref))).mean()), m_wd=3.0,
            pool_rv_sorted=np.sort(rv_ref), ld_priors={dig: float(np.mean(ld_ref == dig)) for dig in range(1, 10)},
        )
        for aname, feat in pop_feats.items():
            for tname, tgt in tgts_pop:
                r2_p = 0.0 if np.std(feat) < 1e-12 else float(np.corrcoef(feat, tgt)[0, 1] ** 2)
                assert r2_p <= 0.001, f"N=250k {law.law_id} role={j} {aname} {tname}: r^2={r2_p:.6f} > 0.001"

    # 4. 100.00% neural_numeric compositional unit parsing & canonical equality + apply_r11_numeric_control >= +25%
    def _extract_slots(hs, is_q: bool) -> tuple[np.ndarray, np.ndarray]:
        tb = tbank_full["q" if is_q else "ctx"]
        vals = np.zeros((len(hs), 6), dtype=np.float64)
        uflags = np.zeros((len(hs), 6), dtype=np.int64)
        for p_i, h in enumerate(hs):
            snotes = sorted(h.notes, key=lambda nt: nt.day)
            for v_off, nt in ((0, snotes[0]), (1, snotes[2])):
                for r_i, (rk, (u0, _, u1, _)) in enumerate(zip(role_keys, uspecs)):
                    found = None
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text)
                        if m:
                            found = (float(m.group(1)), m.group(2), m.group(0))
                            break
                    assert found is not None
                    vals[p_i, 2 * r_i + v_off] = found[0]
                    uflags[p_i, 2 * r_i + v_off] = 0 if found[1] == u0 else 1
        return vals, uflags

    # Verify 100.00% neural_numeric compositional unit parsing & EXACT absolute canonical value parity (<= 1e-12 rel err)
    # across ALL enumerated display values x both decimal shifts x both units x all 3 roles (ASTRA11-M1-P1-01)!
    for site_k in ("ctx", "q"):
        for r_i, (rk, (u0, f0, u1, f1)) in enumerate(zip(role_keys, uspecs)):
            for tm in tbank_full[site_k][rk]:
                _, v0, fam0, _ = nn._extract_masked_clause_mentions_full(tm.format(val=f"15.0 {u0}"), extended_units=True, compositional_units=True)
                _, v1, fam1, _ = nn._extract_masked_clause_mentions_full(tm.format(val=f"1.50 {u1}"), extended_units=True, compositional_units=True)
                assert len(v0) == 1 and len(v1) == 1 and fam0[0] == fam1[0] != "unknown"
                assert abs(v0[0] - 15.0 * f0) <= 1e-12 * max(abs(15.0 * f0), 1e-30)
                assert abs(v1[0] - 1.50 * f1) <= 1e-12 * max(abs(1.50 * f1), 1e-30)
                assert abs((v1[0] / v0[0]) - 100.0) / 100.0 <= 1e-12
    for r_i, ((lo_b, hi_b, dec), (u0, f0, u1, f1)) in enumerate(zip(bounds, uspecs)):
        sc_p = 10**dec
        k_lo, k_hi = int(round(lo_b * sc_p)), int(round(hi_b * sc_p))
        for k_v in range(k_lo, k_hi + 1):
            for d_raw in (k_v / float(sc_p), k_v / float(sc_p // 10)):
                for u_bit in (0, 1):
                    s_disp, c_gen = dg._format_si_value(law.split, 2 * r_i, d_raw, u_bit)
                    _, vp, fp, _ = nn._extract_masked_clause_mentions_full(f"Reading logged: {s_disp}.", extended_units=True, compositional_units=True)
                    assert len(vp) == 1 and fp[0] != "unknown"
                    assert abs(vp[0] - c_gen) <= 1e-12 * max(abs(c_gen), 1e-30)

    st0, tr0 = law.sample_draw(0)
    assert tr0.metadata["numeric_control_family"] == law.family_id
    assert tr0.metadata["numeric_unit_regime"] == "mixed_si"
    assert st0.histories_ctx is not None and st0.histories_q is not None
    v_c, u_c = _extract_slots(st0.histories_ctx, False)
    v_q, u_q = _extract_slots(st0.histories_q, True)
    c_c, c_q = dg._canonicalize_numeric_batch(law.split, v_c, u_c), dg._canonicalize_numeric_batch(law.split, v_q, u_q)
    X_c = np.column_stack([np.log10(c_c[:, 1] / c_c[:, 0]), np.log10(c_c[:, 3] / c_c[:, 2]), np.log10(c_c[:, 5] / c_c[:, 4])])
    X_q = np.column_stack([np.log10(c_q[:, 1] / c_q[:, 0]), np.log10(c_q[:, 3] / c_q[:, 2]), np.log10(c_q[:, 5] / c_q[:, 4])])
    y0_c, y1_c = tr0.metadata["true_y0_ctx"], tr0.metadata["true_y1_ctx"]
    g0 = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(X_c, y0_c)
    g1 = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(X_c, y1_c)
    assert r2_score(tr0.mu0_q, g0.predict(X_q)) >= 0.80
    assert r2_score(tr0.mu1_q, g1.predict(X_q)) >= 0.80
    pehe_fact = float(np.sqrt(np.mean(((g1.predict(X_q) - g0.predict(X_q)) - tr0.cate_q) ** 2)))
    arm_rmse_fact = float(np.sqrt(0.5 * (np.mean((g0.predict(X_q) - tr0.mu0_q) ** 2) + np.mean((g1.predict(X_q) - tr0.mu1_q) ** 2))))

    for ctrl_kind, alias_kind in (("digit_blind", "numeric_digit_blind"), ("value_randomized", "numeric_value_rand")):
        st_k = dg.apply_r11_numeric_control(st0, law_id=law.law_id, control_kind=ctrl_kind, draw_idx=0)
        st_alias = dg.apply_r11_numeric_control(st0, law_id=law.law_id, control_kind=alias_kind, draw_idx=0)
        st_k.validate()
        assert st_k.study_id == st0.study_id and st_alias.study_id == st0.study_id
        assert [nt.text for h in st_k.histories_ctx for nt in h.notes] == [nt.text for h in st_alias.histories_ctx for nt in h.notes]
        assert [nt.text for h in st_k.histories_q for nt in h.notes] == [nt.text for h in st_alias.histories_q for nt in h.notes]
        assert np.array_equal(st_k.A_ctx, st0.A_ctx) and np.allclose(st_k.Y_ctx, st0.Y_ctx, equal_nan=True)
        for h0, hk in zip(st0.histories_ctx + st0.histories_q, st_k.histories_ctx + st_k.histories_q):
            assert h0.labs == hk.labs and h0.vitals == hk.vitals and h0.pros == hk.pros and h0.encounters == hk.encounters
            assert sorted(h0.notes, key=lambda n: n.day)[1].text == sorted(hk.notes, key=lambda n: n.day)[1].text
        vc_k, uc_k = _extract_slots(st_k.histories_ctx, False)
        vq_k, uq_k = _extract_slots(st_k.histories_q, True)
        assert np.array_equal(uc_k, u_c) and np.array_equal(uq_k, u_q)
        if ctrl_kind == "digit_blind":
            assert np.all(vc_k == 0.0) and np.all(vq_k == 0.0)
            p0_k, p1_k = np.full_like(tr0.mu0_q, float(y0_c.mean())), np.full_like(tr0.mu1_q, float(y1_c.mean()))
        else:
            cc_k, cq_k = dg._canonicalize_numeric_batch(law.split, vc_k, uc_k), dg._canonicalize_numeric_batch(law.split, vq_k, uq_k)
            Xc_k = np.column_stack([np.log10(cc_k[:, 1] / cc_k[:, 0]), np.log10(cc_k[:, 3] / cc_k[:, 2]), np.log10(cc_k[:, 5] / cc_k[:, 4])])
            Xq_k = np.column_stack([np.log10(cq_k[:, 1] / cq_k[:, 0]), np.log10(cq_k[:, 3] / cq_k[:, 2]), np.log10(cq_k[:, 5] / cq_k[:, 4])])
            p0_k = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(Xc_k, y0_c).predict(Xq_k)
            p1_k = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(Xc_k, y1_c).predict(Xq_k)
        pehe_k = float(np.sqrt(np.mean(((p1_k - p0_k) - tr0.cate_q) ** 2)))
        arm_rmse_k = float(np.sqrt(0.5 * (np.mean((p0_k - tr0.mu0_q) ** 2) + np.mean((p1_k - tr0.mu1_q) ** 2))))
        assert (arm_rmse_k - arm_rmse_fact) / max(arm_rmse_fact, 1e-12) >= 0.25
        assert (pehe_k - pehe_fact) / max(pehe_fact, 1e-12) >= 0.25

    # 5. Exact 64-state unit-blind var frac (<= 0.005) + ALL 5-Lock nonlinear GBDT + BoW + Spline controls (<= 0.05)
    u64 = np.array([[(m >> b) & 1 for b in range(6)] for m in range(64)], dtype=np.int64)
    acc_e, acc_y0, acc_tau = np.zeros(len(v_q)), np.zeros(len(v_q)), np.zeros(len(v_q))
    for m in range(64):
        cm = dg._canonicalize_numeric_batch(law.split, v_q, np.broadcast_to(u64[m], v_q.shape))
        em, a0m, a1m = dg._eval_numeric_law(law, cm)
        acc_e += em / 64.0; acc_y0 += a0m.mu / 64.0; acc_tau += (a1m.mu - a0m.mu) / 64.0
    for acc_v, tgt_v in ((acc_e, tr0.prop_q), (acc_y0, tr0.mu0_q), (acc_tau, tr0.cate_q)):
        assert float(np.var(acc_v) / max(float(np.var(tgt_v)), 1e-12)) <= 0.005

    docs_c = [" ".join(nt.text for nt in h.notes) for h in st0.histories_ctx]
    docs_q = [" ".join(nt.text for nt in h.notes) for h in st0.histories_q]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000)
    Xbc, Xbq = vec.fit_transform(docs_c), vec.transform(docs_q)
    mc_c, mc_q = np.where(v_c >= 10.0, v_c / 10.0, v_c), np.where(v_q >= 10.0, v_q / 10.0, v_q)
    bc_c, bc_q = (v_c >= 10.0).astype(float), (v_q >= 10.0).astype(float)
    ua_c = np.column_stack([(u_c[:, 0] == u_c[:, 1]), (u_c[:, 2] == u_c[:, 3]), (u_c[:, 4] == u_c[:, 5])]).astype(float)
    ua_q = np.column_stack([(u_q[:, 0] == u_q[:, 1]), (u_q[:, 2] == u_q[:, 3]), (u_q[:, 4] == u_q[:, 5])]).astype(float)
    lvc, lvq = np.log10(c_c), np.log10(c_q)
    ub_c = np.column_stack([np.log10(v_c), bc_c, ua_c, (v_c[:, 1] > v_c[:, 0]), (v_c[:, 3] > v_c[:, 2]), (v_c[:, 5] > v_c[:, 4])])
    ub_q = np.column_stack([np.log10(v_q), bc_q, ua_q, (v_q[:, 1] > v_q[:, 0]), (v_q[:, 3] > v_q[:, 2]), (v_q[:, 5] > v_q[:, 4])])
    l1_c, l1_q = np.column_stack([mc_c, np.floor(mc_c), u_c, ua_c]), np.column_stack([mc_q, np.floor(mc_q), u_q, ua_q])
    l3_c, l3_q = np.column_stack([bc_c, u_c, ua_c]), np.column_stack([bc_q, u_q, ua_q])
    l5_c, l5_q = lvc[:, [1, 3, 5]], lvq[:, [1, 3, 5]]
    for yc, yq in ((tr0.metadata["true_prop_ctx"], tr0.prop_q), (tr0.metadata["true_y0_ctx"], tr0.mu0_q), (tr0.metadata["true_ite_ctx"], tr0.cate_q)):
        assert r2_score(yq, Ridge(alpha=1.0).fit(Xbc, yc).predict(Xbq)) <= 0.05
        for Xtr_l, Xte_l in ((l1_c, l1_q), (ub_c, ub_q), (l3_c, l3_q), (l5_c, l5_q)):
            assert r2_score(yq, HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=0).fit(Xtr_l, yc).predict(Xte_l)) <= 0.05
        ub_sp = make_pipeline(SplineTransformer(n_knots=16, degree=3, knots="quantile"), Ridge(alpha=1.0))
        assert r2_score(yq, ub_sp.fit(ub_c, yc).predict(ub_q)) <= 0.05

    # 6. ASTRA11-M1-P0-01 Joint Nonlinear Surface Probe (leading_digit, decimal_pos, str_len, n_int, unit_category)
    #    across ALL 3 roles x ALL 5 targets (e*, mu0*, mu1*, mu_mean*, tau*) on BOTH N=250k pop & rendered draws!
    def _joint_surf_mixed(v_arr: np.ndarray, u_arr: np.ndarray) -> np.ndarray:
        m_a = np.where(v_arr >= 10.0, v_arr / 10.0, v_arr)
        ld_a = np.floor(m_a)
        dp_a = np.where(v_arr >= 10.0, 2.0, 1.0)
        sl_a = np.full_like(v_arr, 4.0)
        return np.column_stack([ld_a, dp_a, sl_a, dp_a, u_arr.astype(float)])

    X_js_pop = _joint_surf_mixed(raw_pop, uf_pop)
    tr_js, te_js = slice(0, 125_000), slice(125_000, 250_000)
    mu_mean_pop = 0.5 * (a0_pop.mu + a1_pop.mu)
    for tnm, y_pop in (
        ("prop", e_pop), ("mu0", a0_pop.mu), ("mu1", a1_pop.mu), ("mu_mean", mu_mean_pop), ("cate", a1_pop.mu - a0_pop.mu)
    ):
        gb_js = HistGradientBoostingRegressor(max_depth=6, max_iter=150, random_state=0).fit(X_js_pop[tr_js], y_pop[tr_js])
        r2_js = r2_score(y_pop[te_js], gb_js.predict(X_js_pop[te_js]))
        assert r2_js <= 0.01, f"ASTRA11-M1-P0-01 N=250k joint surface leak {law.law_id} {tnm}: R2={r2_js:.4f} > 0.01"

    X_js_c, X_js_q = _joint_surf_mixed(v_c, u_c), _joint_surf_mixed(v_q, u_q)
    for tnm, yc_js, yq_js in (
        ("prop", tr0.metadata["true_prop_ctx"], tr0.prop_q),
        ("mu0", tr0.metadata["true_y0_ctx"], tr0.mu0_q),
        ("mu1", tr0.metadata["true_y1_ctx"], tr0.mu1_q),
        ("mu_mean", 0.5 * (tr0.metadata["true_y0_ctx"] + tr0.metadata["true_y1_ctx"]), 0.5 * (tr0.mu0_q + tr0.mu1_q)),
        ("cate", tr0.metadata["true_ite_ctx"], tr0.cate_q),
    ):
        r2_js_q = r2_score(yq_js, HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=0).fit(X_js_c, yc_js).predict(X_js_q))
        assert r2_js_q <= 0.05, f"ASTRA11-M1-P0-01 rendered draw joint surface leak {law.law_id} {tnm}: R2={r2_js_q:.4f} > 0.05"


@pytest.mark.parametrize("fid", ("f3_numeric_notes_bin", "f3_numeric_notes_cont", "f3_numeric_notes_rmst"))
def test_mixed_si_numeric_notes_pooled_12draw_58family_battery(fid):
    pooled: dict[str, list[float]] = {}
    for law in (DEV_BY_FAM[fid], SEALED_BY_FAM[fid]):
        r2_map = _eval_template_free_58_for_law(law)
        for aname, vals in r2_map.items():
            pooled.setdefault(aname, []).extend(vals)
    assert len(pooled) == 58
    for aname, vals in pooled.items():
        assert len(vals) == 108  # 12 draws x 3 pairs x 3 targets
        assert float(np.mean(vals)) <= 0.015, f"Pooled 12-draw {fid} {aname} mean R^2={np.mean(vals):.4f} > 0.015"


@pytest.mark.parametrize(
    "law",
    [DEV_BY_FAM["f3_numeric_single_unit"], SEALED_BY_FAM["f3_numeric_single_unit"]],
    ids=lambda l: l.law_id,
)
def test_single_unit_numeric_notes_hg11_m1_1_battery(law):
    """HG11-M1-1: Full single-unit paraphrase-fragmented numeric-note audit battery.

    Verifies: 0.0 ULP parity + constant 4-char/3-digit display width, exact discrete-grid
    involutions (tau_{dec,r}, tau_{dec,e}, tau_{dig}, tau_{visit}), global C^infinity C^1/C^2
    smoothness, N=250k max r^2 <= 0.001 across all non-canonical features, 100% neural_numeric
    parsing under BOTH R9 & R10, patient-disjoint pco == 0 & paraphrase-label independence,
    R2_SI >= 0.80, apply_r11_numeric_control >= +25% degradation preserving exact study_id,
    and <= 0.05 on all fitted non-canonical controls.
    """
    bounds = dg._NUMERIC_DISP_BOUNDS[law.split]
    su_specs = dg._SINGLE_UNIT_SPEC[law.split]
    role_keys = dg._SINGLE_UNIT_ROLE_KEYS[law.split]
    tbank_full = dg.R11_DEV_SINGLE_UNIT_TEMPLATES if law.split == "dev" else dg.R11_SEALED_SINGLE_UNIT_TEMPLATES
    scfg = dg._SINGLE_UNIT_WAVE_CFG[law.split]

    # 1. Exact 0.0 ULP parity & constant 4-char / 3-digit width
    for j, (lo_b, hi_b, dec) in enumerate(bounds):
        scale = 10**dec
        grid_b0 = np.arange(int(round(lo_b * scale)), int(round(hi_b * scale)) + 1, dtype=np.float64) / float(scale)
        grid = np.concatenate([grid_b0, np.round(10.0 * grid_b0, 1)])
        raw6 = np.column_stack([grid] * 6)
        uf6 = np.zeros((len(grid), 6), dtype=np.int64)
        vec_c = dg._canonicalize_numeric_batch(law.split, raw6, uf6, single_unit=True)[:, 2 * j]
        sca_pairs = [dg._format_si_value(law.split, 2 * j, float(v), 0, single_unit=True) for v in grid]
        sca_c = np.array([p[1] for p in sca_pairs], dtype=np.float64)
        assert float(np.max(np.abs(vec_c - sca_c))) == 0.0
        for s_disp, _ in sca_pairs:
            num_part = s_disp.split()[0]
            assert len(num_part) == 4 and len(num_part.replace(".", "")) == 3

    # 2. Exact discrete-grid reflections (tau_{dec,r}, tau_{dec,e}, tau_{dig}, tau_{visit}) + global C^infinity C^1/C^2!
    _, a0_neu, _ = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
    c_star_su = float(scfg["c_star"])
    for j, (lo_b, hi_b, _) in enumerate(bounds):
        lj10 = math.log10(hi_b / lo_b)
        assert lj10 < 0.495
        m_e, m_r = np.linspace(lo_b, hi_b, 16), np.linspace(hi_b, lo_b, 16)

        def _make_su(de_arr: np.ndarray, dr_arr: np.ndarray) -> np.ndarray:
            arr = np.ones((len(de_arr), 6), dtype=np.float64)
            arr[:, 2 * j] = de_arr
            arr[:, 2 * j + 1] = dr_arr
            return arr

        _, a0_base, _ = dg._eval_numeric_law(law, _make_su(m_e, m_r))
        _, a0_dec_r, _ = dg._eval_numeric_law(law, _make_su(m_e, 10.0 * m_r))
        _, a0_dec_e, _ = dg._eval_numeric_law(law, _make_su(10.0 * m_e, m_r))
        _, a0_dig, _ = dg._eval_numeric_law(law, _make_su(m_r, m_e))
        _, a0_vswap_diff, _ = dg._eval_numeric_law(law, _make_su(10.0 * m_r, m_e))
        for a0_neg in (a0_dec_r, a0_dec_e, a0_dig):
            np.testing.assert_allclose(0.5 * (a0_base.mu + a0_neg.mu), a0_neu.mu[0], atol=1e-11)
        np.testing.assert_allclose(0.5 * (a0_dec_r.mu + a0_vswap_diff.mu), a0_neu.mu[0], atol=1e-11)

        h_fd = 1e-5
        for z_ctr in (-1.0, 0.0, 1.0):
            for u_pt in (0.0, c_star_su * lj10, -c_star_su * lj10, lj10, -lj10, 0.50, -0.50):
                z0 = z_ctr + u_pt
                zs = np.array([z0 + k * h_fd for k in (-4, -3, -2, -1, 0, 1, 2, 3, 4)], dtype=np.float64)
                arr = np.ones((9, 6), dtype=np.float64)
                arr[:, 2 * j + 1] = np.power(10.0, zs)
                ez, a0z, a1z = dg._eval_numeric_law(law, arr)
                fv = np.vstack([ez, a0z.mu, a1z.mu])
                d1_l = (3.0 * fv[:, 4] - 4.0 * fv[:, 3] + fv[:, 2]) / (2.0 * h_fd)
                d1_r = (-3.0 * fv[:, 4] + 4.0 * fv[:, 5] - fv[:, 6]) / (2.0 * h_fd)
                d2_l = (35.0 * fv[:, 4] - 104.0 * fv[:, 3] + 114.0 * fv[:, 2] - 56.0 * fv[:, 1] + 11.0 * fv[:, 0]) / (12.0 * h_fd * h_fd)
                d2_r = (35.0 * fv[:, 4] - 104.0 * fv[:, 5] + 114.0 * fv[:, 6] - 56.0 * fv[:, 7] + 11.0 * fv[:, 8]) / (12.0 * h_fd * h_fd)
                sc_f = np.maximum(1.0, np.abs(fv[:, 4]))
                assert float(np.max(np.abs(d1_r - d1_l) / (sc_f + np.abs(d1_l) + np.abs(d1_r)))) <= 1e-6
                assert float(np.max(np.abs(d2_r - d2_l) / (sc_f + np.abs(d2_l) + np.abs(d2_r)))) <= 5e-3
                if abs(u_pt) == 0.50:
                    assert float(np.max(np.abs(d1_l) / sc_f)) <= 1e-8 and float(np.max(np.abs(d1_r) / sc_f)) <= 1e-8

    # 3. N=250,000 non-canonical scalar r^2 <= 0.001 AND joint nonlinear surface probe <= 0.01 (ASTRA11-M1-P0-01)!
    rng_p = np.random.default_rng(20261177 + law.stream)
    v_p, u_p = dg._draw_numeric_values(law.split, 250_000, rng_p, single_unit=True)
    c_p = dg._canonicalize_numeric_batch(law.split, v_p, u_p, single_unit=True)
    e_p, a0_p, a1_p = dg._eval_numeric_law(law, c_p)
    for j in range(3):
        de, dr = v_p[:, 2 * j], v_p[:, 2 * j + 1]
        me, mr = np.where(de >= 10.0, de / 10.0, de), np.where(dr >= 10.0, dr / 10.0, dr)
        eq_dot = np.where((de >= 10.0) == (dr >= 10.0), 1.0, -1.0)
        lde, ldr = np.floor(me), np.floor(mr)
        assert np.all(lde == 1.0) and np.all(ldr == 1.0)
        for nm, feat in (
            ("sign_diff", np.sign(dr - de)),
            ("eq_dot_ld", eq_dot * np.sign(ldr - lde)),
            ("raw_diff", dr - de),
            ("raw_sq_diff", dr**2 - de**2),
            ("ld_diff", ldr - lde),
            ("gt", (dr > de).astype(float)),
            ("eq_dot_sgn", eq_dot * np.sign(mr - me)),
            ("unord_min", np.minimum(de, dr)),
            ("unord_max", np.maximum(de, dr)),
        ):
            for tnm, tgt in (("prop", e_p), ("mu0", a0_p.mu), ("cate", a1_p.mu - a0_p.mu)):
                r2_v = 0.0 if np.std(feat) < 1e-12 else float(np.corrcoef(feat, tgt)[0, 1] ** 2)
                assert r2_v <= 0.001, f"Single-unit N=250k {law.law_id} j={j} {nm} {tnm}: r^2={r2_v:.6f} > 0.001"

    def _joint_surf_su(v_arr: np.ndarray, st_arr: np.ndarray | None = None) -> np.ndarray:
        m_a = np.where(v_arr >= 10.0, v_arr / 10.0, v_arr)
        ld_a = np.floor(m_a)
        dp_a = np.where(v_arr >= 10.0, 2.0, 1.0)
        sl_a = np.full_like(v_arr, 4.0)
        cols = [ld_a, dp_a, sl_a, dp_a]
        if st_arr is not None:
            cols.append(st_arr.astype(float))
        return np.column_stack(cols)

    st_pop_su = rng_p.integers(0, 6, size=(250_000, 3))
    X_js_su_pop = _joint_surf_su(v_p, st_pop_su)
    tr_su, te_su = slice(0, 125_000), slice(125_000, 250_000)
    for tnm, y_pop in (
        ("prop", e_p), ("mu0", a0_p.mu), ("mu1", a1_p.mu), ("mu_mean", 0.5 * (a0_p.mu + a1_p.mu)), ("cate", a1_p.mu - a0_p.mu)
    ):
        gb_js = HistGradientBoostingRegressor(max_depth=6, max_iter=150, random_state=0).fit(X_js_su_pop[tr_su], y_pop[tr_su])
        r2_js = r2_score(y_pop[te_su], gb_js.predict(X_js_su_pop[te_su]))
        assert r2_js <= 0.01, f"ASTRA11-M1-P0-01 N=250k single-unit joint surface leak {law.law_id} {tnm}: R2={r2_js:.4f} > 0.01"

    # 4. 100.00% neural_numeric parsing & EXACT absolute canonical value parity (<= 1e-12 rel err)
    #    under BOTH R9 (compositional_units=False) AND R10 (compositional_units=True) (ASTRA11-M1-P1-01)!
    for site_k in ("ctx", "q"):
        for r_i, (rk, (u_s, f_s)) in enumerate(zip(role_keys, su_specs)):
            assert len(tbank_full[site_k][rk]) == 6
            for tm in tbank_full[site_k][rk]:
                s_ex = tm.format(val=f"1.50 {u_s}")
                for comp_u in (False, True):
                    _, vals_m, fams_m, _ = nn._extract_masked_clause_mentions_full(s_ex, extended_units=True, compositional_units=comp_u)
                    assert len(vals_m) == 1 and fams_m[0] != "unknown"
                    assert abs(vals_m[0] - 1.50 * f_s) <= 1e-12 * max(abs(1.50 * f_s), 1e-30)
    for r_i, ((lo_b, hi_b, dec), (u_s, _)) in enumerate(zip(bounds, su_specs)):
        sc_p = 10**dec
        k_lo, k_hi = int(round(lo_b * sc_p)), int(round(hi_b * sc_p))
        for k_v in range(k_lo, k_hi + 1):
            for d_raw in (k_v / float(sc_p), k_v / float(sc_p // 10)):
                s_disp, c_gen = dg._format_si_value(law.split, 2 * r_i, d_raw, 0, single_unit=True)
                for comp_u in (False, True):
                    _, vp, fp, _ = nn._extract_masked_clause_mentions_full(f"Reading logged: {s_disp}.", extended_units=True, compositional_units=comp_u)
                    assert len(vp) == 1 and fp[0] != "unknown"
                    assert abs(vp[0] - c_gen) <= 1e-12 * max(abs(c_gen), 1e-30)

    # 5. Extract values & paraphrase-style indices: verify pco == 0, all 6 styles covered, paraphrase-label independence,
    #    R2_SI >= 0.80, apply_r11_numeric_control >= +25% degradation, & all non-canonical GBDT controls <= 0.05!
    def _extract_su(hs, is_q: bool) -> tuple[np.ndarray, np.ndarray]:
        tb = tbank_full["q" if is_q else "ctx"]
        vals = np.zeros((len(hs), 6), dtype=np.float64)
        styles = np.full((len(hs), 6), -1, dtype=np.int64)
        for p_i, h in enumerate(hs):
            snotes = sorted(h.notes, key=lambda nt: nt.day)
            for v_off, nt in ((0, snotes[0]), (1, snotes[2])):
                for r_i, (rk, (u_s, _)) in enumerate(zip(role_keys, su_specs)):
                    matched = None
                    for st_idx, tm in enumerate(tb[rk]):
                        pre, post = tm.split("{val}")
                        m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text)
                        if m:
                            assert m.group(2) == u_s
                            matched = (float(m.group(1)), st_idx)
                            break
                    assert matched is not None
                    vals[p_i, 2 * r_i + v_off] = matched[0]
                    styles[p_i, 2 * r_i + v_off] = matched[1]
        return vals, styles

    st0, tr0 = law.sample_draw(0)
    assert tr0.metadata["numeric_control_family"] == law.family_id
    assert tr0.metadata["numeric_unit_regime"] == "single_unit"
    assert st0.histories_ctx is not None and st0.histories_q is not None
    vc, sc_idx = _extract_su(st0.histories_ctx, False)
    vq, sq_idx = _extract_su(st0.histories_q, True)
    # Patient-disjoint pco == 0: early & recent visits of each patient share the exact same style index per role!
    for r_i in range(3):
        assert np.array_equal(sc_idx[:, 2 * r_i], sc_idx[:, 2 * r_i + 1])
        assert np.array_equal(sq_idx[:, 2 * r_i], sq_idx[:, 2 * r_i + 1])
        assert set(sc_idx[:, 2 * r_i].tolist()) == {0, 1, 2, 3, 4, 5}
        assert set(sq_idx[:, 2 * r_i].tolist()) == {0, 1, 2, 3, 4, 5}

    X_c = np.column_stack([np.log10(vc[:, 2 * j + 1] / vc[:, 2 * j]) for j in range(3)])
    X_q = np.column_stack([np.log10(vq[:, 2 * j + 1] / vq[:, 2 * j]) for j in range(3)])
    y0_c, y1_c = tr0.metadata["true_y0_ctx"], tr0.metadata["true_y1_ctx"]
    g0 = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(X_c, y0_c)
    g1 = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(X_c, y1_c)
    assert r2_score(tr0.mu0_q, g0.predict(X_q)) >= 0.80
    assert r2_score(tr0.mu1_q, g1.predict(X_q)) >= 0.80
    pehe_fact = float(np.sqrt(np.mean(((g1.predict(X_q) - g0.predict(X_q)) - tr0.cate_q) ** 2)))
    arm_rmse_fact = float(np.sqrt(0.5 * (np.mean((g0.predict(X_q) - tr0.mu0_q) ** 2) + np.mean((g1.predict(X_q) - tr0.mu1_q) ** 2))))

    for ctrl_kind, alias_kind in (("digit_blind", "numeric_digit_blind"), ("value_randomized", "numeric_value_rand")):
        st_k = dg.apply_r11_numeric_control(st0, law_id=law.law_id, control_kind=ctrl_kind, draw_idx=0)
        st_alias = dg.apply_r11_numeric_control(st0, law_id=law.law_id, control_kind=alias_kind, draw_idx=0)
        st_k.validate()
        assert st_k.study_id == st0.study_id and st_alias.study_id == st0.study_id
        assert [nt.text for h in st_k.histories_ctx for nt in h.notes] == [nt.text for h in st_alias.histories_ctx for nt in h.notes]
        assert [nt.text for h in st_k.histories_q for nt in h.notes] == [nt.text for h in st_alias.histories_q for nt in h.notes]
        vc_k, sc_k = _extract_su(st_k.histories_ctx, False)
        vq_k, sq_k = _extract_su(st_k.histories_q, True)
        # Paraphrase templates strictly preserved!
        assert np.array_equal(sc_k, sc_idx) and np.array_equal(sq_k, sq_idx)
        if ctrl_kind == "digit_blind":
            assert np.all(vc_k == 0.0) and np.all(vq_k == 0.0)
            p0_k, p1_k = np.full_like(tr0.mu0_q, float(y0_c.mean())), np.full_like(tr0.mu1_q, float(y1_c.mean()))
        else:
            Xc_k = np.column_stack([np.log10(vc_k[:, 2 * j + 1] / vc_k[:, 2 * j]) for j in range(3)])
            Xq_k = np.column_stack([np.log10(vq_k[:, 2 * j + 1] / vq_k[:, 2 * j]) for j in range(3)])
            p0_k = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(Xc_k, y0_c).predict(Xq_k)
            p1_k = GradientBoostingRegressor(max_depth=4, n_estimators=200, random_state=0).fit(Xc_k, y1_c).predict(Xq_k)
        pehe_k = float(np.sqrt(np.mean(((p1_k - p0_k) - tr0.cate_q) ** 2)))
        arm_rmse_k = float(np.sqrt(0.5 * (np.mean((p0_k - tr0.mu0_q) ** 2) + np.mean((p1_k - tr0.mu1_q) ** 2))))
        assert (arm_rmse_k - arm_rmse_fact) / max(arm_rmse_fact, 1e-12) >= 0.25
        assert (pehe_k - pehe_fact) / max(pehe_fact, 1e-12) >= 0.25

    # Non-canonical negative controls (BoW, decimal-blind, digit-blind, unordered, single-visit, paraphrase-labels) <= 0.05!
    docs_c = [" ".join(nt.text for nt in h.notes) for h in st0.histories_ctx]
    docs_q = [" ".join(nt.text for nt in h.notes) for h in st0.histories_q]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000)
    Xbc, Xbq = vec.fit_transform(docs_c), vec.transform(docs_q)
    mc_c, mc_q = np.where(vc >= 10.0, vc / 10.0, vc), np.where(vq >= 10.0, vq / 10.0, vq)
    bc_c, bc_q = (vc >= 10.0).astype(float), (vq >= 10.0).astype(float)
    unord_c = np.column_stack([np.minimum(vc[:, 2 * j], vc[:, 2 * j + 1]) for j in range(3)] + [np.maximum(vc[:, 2 * j], vc[:, 2 * j + 1]) for j in range(3)])
    unord_q = np.column_stack([np.minimum(vq[:, 2 * j], vq[:, 2 * j + 1]) for j in range(3)] + [np.maximum(vq[:, 2 * j], vq[:, 2 * j + 1]) for j in range(3)])
    sv_c, sv_q = np.log10(vc[:, [1, 3, 5]]), np.log10(vq[:, [1, 3, 5]])
    ps_c, ps_q = sc_idx[:, [0, 2, 4]].astype(float), sq_idx[:, [0, 2, 4]].astype(float)
    for yc, yq in ((tr0.metadata["true_prop_ctx"], tr0.prop_q), (tr0.metadata["true_y0_ctx"], tr0.mu0_q), (tr0.metadata["true_ite_ctx"], tr0.cate_q)):
        assert r2_score(yq, Ridge(alpha=1.0).fit(Xbc, yc).predict(Xbq)) <= 0.05
        for Xtr_l, Xte_l in ((mc_c, mc_q), (bc_c, bc_q), (unord_c, unord_q), (sv_c, sv_q), (ps_c, ps_q)):
            assert r2_score(yq, HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=0).fit(Xtr_l, yc).predict(Xte_l)) <= 0.05

    # ASTRA11-M1-P0-01: Rendered draw joint surface probe across ALL draws & ALL 5 targets (mean R^2 <= 0.05)!
    draw_r2s: dict[str, list[float]] = {k: [] for k in ("prop", "mu0", "mu1", "mu_mean", "cate")}
    for d_su in law.draws:
        std_d, trd_d = law.sample_draw(d_su)
        assert std_d.histories_ctx is not None and std_d.histories_q is not None
        vc_d, sc_d = _extract_su(std_d.histories_ctx, False)
        vq_d, sq_d = _extract_su(std_d.histories_q, True)
        Xjc, Xjq = _joint_surf_su(vc_d, sc_d[:, [0, 2, 4]]), _joint_surf_su(vq_d, sq_d[:, [0, 2, 4]])
        for tnm, yc_d, yq_d in (
            ("prop", trd_d.metadata["true_prop_ctx"], trd_d.prop_q),
            ("mu0", trd_d.metadata["true_y0_ctx"], trd_d.mu0_q),
            ("mu1", trd_d.metadata["true_y1_ctx"], trd_d.mu1_q),
            ("mu_mean", 0.5 * (trd_d.metadata["true_y0_ctx"] + trd_d.metadata["true_y1_ctx"]), 0.5 * (trd_d.mu0_q + trd_d.mu1_q)),
            ("cate", trd_d.metadata["true_ite_ctx"], trd_d.cate_q),
        ):
            r2_d = r2_score(yq_d, HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=0).fit(Xjc, yc_d).predict(Xjq))
            draw_r2s[tnm].append(float(r2_d))
    for tnm, vals_r2 in draw_r2s.items():
        assert float(np.mean(vals_r2)) <= 0.05, f"ASTRA11-M1-P0-01 rendered draw mean joint R2 {law.law_id} {tnm}: {np.mean(vals_r2):.4f} > 0.05"


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f6_wide_cont"], DEV_BY_FAM["f6_wide_bin"], DEV_BY_FAM["f6_wide_rmst"],
        SEALED_BY_FAM["f6_wide_cont"], SEALED_BY_FAM["f6_wide_bin"], SEALED_BY_FAM["f6_wide_rmst"],
    ],
    ids=lambda l: l.law_id,
)
def test_wide_panel_zero_tabular_shortcuts_and_equalized_block_degrees(law):
    cfg = dg._WIDE_CFG[law.split]
    st, tr = law.sample_draw(0)
    assert st.X_manual_ctx is not None and st.X_manual_q is not None
    d = st.X_manual_ctx.shape[1]
    assert d % int(cfg["block"]) == 0 and d >= 240
    active = set(tr.active_manual_cols)
    assert len(active) in (5, 6) and sorted(active) != list(range(len(active)))
    assert 0.03 <= float(np.isnan(st.X_manual_ctx).mean()) <= 0.14


# ---------------------------------------------------------------------------
# 4. Exact Census Oracles, F4 Orthogonal Cross-Modal RIC, Treatment Reversal, & RMST Identities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f4_ric_orthog_bin"], DEV_BY_FAM["f4_ric_orthog_cont"], DEV_BY_FAM["f4_ric_orthog_rmst"],
        SEALED_BY_FAM["f4_ric_orthog_bin"], SEALED_BY_FAM["f4_ric_orthog_cont"], SEALED_BY_FAM["f4_ric_orthog_rmst"],
    ],
    ids=lambda l: l.law_id,
)
def test_f4_orthogonal_cross_modal_ric_exact_zero_marginals_overlap_and_aipw(law):
    tab = dg._census_population(law)
    ref = dg._reference(law)
    eif_se_n = math.sqrt(ref.eif_variance / law.n_ctx)
    w = tab.mass / tab.mass.sum()

    assert ref.ate == pytest.approx(0.0, abs=1e-12)
    assert ref.cate_sd == pytest.approx(0.0, abs=1e-12)
    assert 0.08 <= float(tab.prop.min()) and float(tab.prop.max()) <= 0.92
    assert ref.kappa >= 0.40
    assert abs(ref.naive_bias) / eif_se_n >= 8.0

    for col in range(tab.x.shape[1]):
        x_col = tab.x[:, col].astype(float)
        xc = x_col - float(np.sum(w * x_col))
        for arr in (tab.prop, tab.a0.mu, tab.a1.mu):
            ac = arr - float(np.sum(w * arr))
            assert abs(float(np.sum(w * xc * ac))) < 1e-12
        for lvl in np.unique(tab.x[:, col]):
            m = tab.x[:, col] == lvl
            wl = w[m] / w[m].sum()
            for arr in (tab.prop, tab.a0.mu, tab.a1.mu):
                assert abs(float(np.sum(wl * arr[m])) - float(np.sum(w * arr))) < 1e-12

    st0, tr0 = law.sample_draw(0)
    if tr0.metadata.get("concept_labels_ctx"):
        for vals in tr0.metadata["concept_labels_ctx"].values():
            assert 0.25 <= float(np.mean(np.asarray(vals) > 0)) <= 0.75
    if law.outcome_type in ("binary", "continuous"):
        n_mc = 32
        errs = []
        for d in range(n_mc):
            st_d, tr_d = dg._draw(law, d)
            e_h, m0, m1 = tr_d.metadata["true_prop_ctx"], tr_d.metadata["true_y0_ctx"], tr_d.metadata["true_y1_ctx"]
            a, y = st_d.A_ctx.astype(float), st_d.Y_ctx.astype(float)
            psi = (m1 - m0) + a * (y - m1) / e_h - (1.0 - a) * (y - m0) / (1.0 - e_h)
            errs.append(float(np.mean(psi) - ref.ate))
        assert abs(float(np.mean(errs))) <= 3.5 * eif_se_n / math.sqrt(n_mc)
        emp_sd = float(np.std(errs, ddof=1))
        assert 0.65 * eif_se_n <= emp_sd <= 1.45 * eif_se_n


def test_treatment_reversal_and_exact_rmst_survival_cross_product_identity():
    for law in (
        DEV_BY_FAM["f5_multiwin_positivity"], SEALED_BY_FAM["f5_multiwin_positivity"],
        DEV_BY_FAM["f5_rmst_followup_wall"], SEALED_BY_FAM["f5_rmst_followup_wall"],
        DEV_BY_FAM["f7_partial_obs_positivity_wall"], SEALED_BY_FAM["f7_partial_obs_positivity_wall"],
    ):
        tab = dg._census_population(law)
        sh, ma, sc = dg._compute_bounds_census(law, tab)
        tab_rev = dg._CensusTable(tab.x, tab.mass, 1.0 - tab.prop, tab.a1, tab.a0)
        sh_r, ma_r, sc_r = dg._compute_bounds_census(law, tab_rev)
        assert sh is not None and sh_r is not None
        assert sc is not None and sc_r is not None
        assert ma is not None and ma_r is not None
        assert sh_r == (-sh[1], -sh[0])
        assert sc_r == (-sc[1], -sc[0])
        np.testing.assert_allclose(ma_r, (-ma[1], -ma[0]), rtol=0.0, atol=1e-12)

    for law in [l for l in ALL_LAWS if l.outcome_type == "rmst" and not dg._is_mc_reference_family(l.family_id)]:
        cfg = dg._SURV_CFG[law.split]
        assess = np.array(cfg["assess"], dtype=np.float64)
        H = float(cfg["horizon"])
        dt = np.diff(np.concatenate(([0.0], assess, [H])))
        tab = dg._census_population(law)
        for arm in (tab.a0, tab.a1):
            assert arm.hazard is not None
            s_cur = np.ones(len(tab.x), dtype=np.float64)
            rmst_exact = dt[0] * s_cur
            for j in range(4):
                s_cur = s_cur * (1.0 - arm.hazard[:, j])
                rmst_exact = rmst_exact + dt[j + 1] * s_cur
            np.testing.assert_allclose(arm.mu, rmst_exact, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. F5 & F7 All-Draw Empirical Guarantees (Off-Grid Wall, Gate I5 200x5 Folds, Dual HTE, Fresh F7)
# ---------------------------------------------------------------------------


def test_f5_and_f7_all_draws_empirical_guarantees():
    from oci.swarm_pipeline.unified_v3 import _compute_sharp_rmst_bounds, _swap_symmetric_folds

    def _prod_marginal_i5_failed(t_raw: np.ndarray, ev: np.ndarray, a: np.ndarray, H: float) -> bool:
        t_clip = np.clip(np.asarray(t_raw, dtype=np.float64) / H, 0.0, 1.0)
        e_arr = np.asarray(ev, dtype=np.int8)
        for arm_v in (0, 1):
            ma = a == arm_v
            t_a, e_a = t_clip[ma], e_arr[ma]
            _, _, g_a, km_fail = _compute_sharp_rmst_bounds(t_a, e_a, horizon=H)
            has_cens_a = bool(np.any((e_a == 0) & (t_a < 1.0 - 1e-12)))
            n_risk_a = int(np.sum(t_a >= 1.0 - 1e-12))
            count_failed = has_cens_a and 0 < n_risk_a < 5 and n_risk_a + 1e-12 >= min(int(np.sum(ma)), 5) * g_a
            if km_fail or count_failed or (has_cens_a and g_a < 0.03):
                return True
        return False

    for split, by_fam in (("dev", DEV_BY_FAM), ("sealed_eval", SEALED_BY_FAM)):
        H = float(dg._SURV_CFG[split]["horizon"])
        c1_ratio = float(dg._SURV_CFG[split]["censor"][0]) / H
        # HG11-M1-2: RMST follow-up wall censoring cutoff strictly OFF legacy 4/32 (k/8 & k/32) dyadic grid!
        assert min(abs(c1_ratio - k / 8.0) for k in range(9)) >= 0.03
        assert min(abs(c1_ratio - k / 32.0) for k in range(33)) >= 0.01

        # 1. Confounded ESS collapse vs supported overlap
        law_ess = by_fam["f5_ess_collapse"]
        tab_ess, ref_ess = dg._census_population(law_ess), dg._reference(law_ess)
        assert float(np.sum(tab_ess.mass[(tab_ess.prop >= 0.05) & (tab_ess.prop <= 0.95)])) < 0.15
        assert abs(ref_ess.naive_bias) > 0.05
        for d in law_ess.draws:
            st, tr = law_ess.sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0, e1 = float((w0.sum() ** 2) / np.sum(w0**2)), float((w1.sum() ** 2) / np.sum(w1**2))
            w0l, w1l = np.sort(w0)[:-1], np.sort(w1)[:-1]
            l0, l1 = float((w0l.sum() ** 2) / np.sum(w0l**2)), float((w1l.sum() ** 2) / np.sum(w1l**2))
            ext = max(int(np.sum((a == 1) & (e < 0.05))), int(np.sum((a == 0) & (e > 0.95))))
            assert ext >= 3 and min(e0, e1) < 10.0 and min(l0, l1) < 9.0 and min(e0 / len(w0), e1 / len(w1)) < 0.08

        for d in by_fam["f5_negctrl_supported_overlap"].draws:
            st, tr = by_fam["f5_negctrl_supported_overlap"].sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0, e1 = float((w0.sum() ** 2) / np.sum(w0**2)), float((w1.sum() ** 2) / np.sum(w1**2))
            assert min(e0, e1) >= 120.0 and min(e0 / len(w0), e1 / len(w1)) >= 0.25

        # 2. Dense p>n vs High-dim RCT vs High-dim Strong-IV
        for d in by_fam["f5_dense_p_gt_n"].draws:
            st, _ = by_fam["f5_dense_p_gt_n"].sample_draw(d)
            a, yc = st.A_ctx.astype(float), st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean(); yc[a == 1] -= yc[a == 1].mean()
            za, zr, reff = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            assert za >= 2.8 and zr >= 2.8 and zy >= 4.0 and (reff / min(int(a.sum()), int((1 - a).sum()))) >= 0.80

        assert dg._reference(by_fam["f5_negctrl_highdim_rct"]).naive_bias == pytest.approx(0.0, abs=1e-12)
        zas_rct = []
        for d in by_fam["f5_negctrl_highdim_rct"].draws:
            st, _ = by_fam["f5_negctrl_highdim_rct"].sample_draw(d)
            a, yc = st.A_ctx.astype(float), st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean(); yc[a == 1] -= yc[a == 1].mean()
            za, zr, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            zas_rct.append(za)
            assert za < 2.25 and zr < 2.25 and zy >= 5.0
        assert float(np.median(zas_rct)) < 1.5

        assert dg._reference(by_fam["f5_negctrl_highdim_strong_iv"]).naive_bias == pytest.approx(0.0, abs=1e-12)
        zas_iv = []
        for d in by_fam["f5_negctrl_highdim_strong_iv"].draws:
            st, _ = by_fam["f5_negctrl_highdim_strong_iv"].sample_draw(d)
            a, yc = st.A_ctx.astype(float), st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean(); yc[a == 1] -= yc[a == 1].mean()
            za, _, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            zas_iv.append(za); assert zy >= 6.0
        assert float(np.median(zas_iv)) >= 3.0

        # 3. Multi-window positivity wall >= 200 per 5-fold complement
        law_pos = by_fam["f5_multiwin_positivity"]
        ref_pos = dg._reference(law_pos)
        assert ref_pos.sharp_stratified_bounds is not None and (ref_pos.sharp_stratified_bounds[0] > 0.0 or ref_pos.sharp_stratified_bounds[1] < 0.0)
        cb = dg._ROUTINE_CODES[split]
        for d in law_pos.draws:
            st, _ = law_pos.sample_draw(d)
            assert st.histories_ctx is not None
            w = np.array([sum(v.day > -cb["wall_window"] and cb["wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())) for h in st.histories_ctx]) >= 2
            assert int(w.sum()) >= 260
            idx0, idx1 = np.where(st.A_ctx == 0)[0], np.where(st.A_ctx == 1)[0]
            fold_id = np.zeros(len(w), dtype=int); fold_id[idx0] = np.arange(len(idx0)) % 5; fold_id[idx1] = np.arange(len(idx1)) % 5
            for f in range(5):
                assert int(w[fold_id != f].sum()) >= 200

        # 4. Off-grid RMST follow-up wall (0.08 <= W*/W_M <= 0.13, >= 40 rows) vs Sparse RMST (inf G >= 0.14, 0 Gate I5 triggers)
        law_rw = by_fam["f5_rmst_followup_wall"]
        ref_rw, tab_rw = dg._reference(law_rw), dg._census_population(law_rw)
        assert ref_rw.sharp_stratified_bounds is not None and ref_rw.unstratified_manski_bounds is not None
        ratio_wm = (ref_rw.sharp_stratified_bounds[1] - ref_rw.sharp_stratified_bounds[0]) / (ref_rw.unstratified_manski_bounds[1] - ref_rw.unstratified_manski_bounds[0])
        assert 0.08 <= ratio_wm <= 0.13, f"W*/W_M={ratio_wm:.4f} outside [0.08, 0.13]"
        wall_mask_rw = (tab_rw.x[:, 0] == 1) & (tab_rw.x[:, 2] >= 2)
        wall_arms_rw = [arm_idx for arm_idx, arm_obj in ((0, tab_rw.a0), (1, tab_rw.a1)) if arm_obj.follow is not None and float(np.max(arm_obj.follow[wall_mask_rw, -1])) == 0.0]
        assert len(wall_arms_rw) == 1
        wall_arm_idx = wall_arms_rw[0]
        procs = set(cb["rmst_wall_procs"])
        col_idx, c_grid, _ = dg._small_manual_cutoffs(law_rw)[0]
        for d in law_rw.draws:
            st, _ = law_rw.sample_draw(d)
            assert st.X_manual_ctx is not None and st.histories_ctx is not None
            m1 = st.X_manual_ctx[:, col_idx] >= c_grid
            k = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx])
            assert int(np.sum(m1 & (k >= 2) & (st.A_ctx == wall_arm_idx))) >= 40

        law_sp = by_fam["f5_negctrl_sparse_rmst"]
        tab_sp = dg._census_population(law_sp)
        assert tab_sp.a0.follow is not None and tab_sp.a1.follow is not None
        assert float(min(tab_sp.a0.follow[:, -1].min(), tab_sp.a1.follow[:, -1].min())) >= 0.14
        col_idx_s, c_grid_s, _ = dg._small_manual_cutoffs(law_sp)[0]
        for d in law_sp.draws:
            st, _ = law_sp.sample_draw(d)
            assert st.X_manual_ctx is not None and st.histories_ctx is not None and st.event_time_ctx is not None and st.event_indicator_ctx is not None
            m1 = st.X_manual_ctx[:, col_idx_s] >= c_grid_s
            k = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx])
            assert min(int(np.sum(m1 & (k >= 2) & (st.A_ctx == arm_i) & (st.Y_ctx >= H - 1e-6))) for arm_i in (0, 1)) >= 6
            assert not _prod_marginal_i5_failed(st.event_time_ctx, st.event_indicator_ctx, st.A_ctx, H)
            for pseed in range(200):
                folds = _swap_symmetric_folds(st.A_ctx, 5, np.random.default_rng(pseed))
                for fk in range(5):
                    keep = folds != fk
                    assert not _prod_marginal_i5_failed(st.event_time_ctx[keep], st.event_indicator_ctx[keep], st.A_ctx[keep], H)

        # 5. Tiny-n vs Small-n valid RMST (0 Gate I5 triggers across 200x5 folds)
        law_t = by_fam["f5_tiny_n"]
        assert law_t.n_ctx < 24 and not law_t.ate_feasible and law_t.structurally_identified
        for d in law_t.draws:
            st, _ = law_t.sample_draw(d)
            assert 2 <= min(int(np.sum(st.A_ctx == 0)), int(np.sum(st.A_ctx == 1))) <= 9

        law_sv = by_fam["f5_negctrl_small_n_valid_rmst"]
        assert law_sv.outcome_type == "rmst" and law_sv.n_ctx >= 36 and law_sv.ate_feasible
        tab_sv = dg._census_population(law_sv)
        w_sv = tab_sv.mass / tab_sv.mass.sum()
        assert float(math.sqrt(np.sum(w_sv * (tab_sv.a0.mu - np.sum(w_sv * tab_sv.a0.mu)) ** 2))) >= 0.06 * H
        for d in law_sv.draws:
            st, _ = law_sv.sample_draw(d)
            assert st.event_time_ctx is not None and st.event_indicator_ctx is not None
            for arm_v in (0, 1):
                ma = st.A_ctx == arm_v
                na = int(np.sum(ma))
                ra = int(np.sum(ma & (st.event_time_ctx >= H - 1e-12)))
                eva = int(np.sum(ma & (st.event_indicator_ctx == 1) & (st.event_time_ctx < H - 1e-12)))
                assert na >= 14 and (ra + eva) >= 8 and (ra - math.ceil(na / 5)) >= 6
            assert int(np.sum((st.event_indicator_ctx == 0) & (st.event_time_ctx < H - 1e-12))) < 12
            assert not _prod_marginal_i5_failed(st.event_time_ctx, st.event_indicator_ctx, st.A_ctx, H)
            for pseed in range(200):
                folds = _swap_symmetric_folds(st.A_ctx, 5, np.random.default_rng(pseed))
                for fk in range(5):
                    keep = folds != fk
                    assert not _prod_marginal_i5_failed(st.event_time_ctx[keep], st.event_indicator_ctx[keep], st.A_ctx[keep], H)

        # 6. Dual HTE Power Pairs
        assert dg._reference(by_fam["f5_pair_smooth_powered"]).z >= 8.5  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_smooth_underpowered"]).z <= 1.2  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_tree_powered"]).z >= 8.5  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_tree_underpowered"]).z <= 1.2  # type: ignore[operator]

        # 7. F7-1: 4-Note Copy-Forward Confounding
        law_cf = by_fam["f7_copyforward_confound"]
        ref_cf = dg._reference(law_cf)
        eif_cf = math.sqrt(ref_cf.eif_variance / law_cf.n_ctx)
        assert abs(ref_cf.naive_bias) / eif_cf >= 7.0
        assert ref_cf.z is not None and ref_cf.z >= 8.0
        st_cf, _ = law_cf.sample_draw(0)
        assert st_cf.histories_ctx is not None
        for h in st_cf.histories_ctx[:32]:
            assert len(h.notes) == 4
            s_notes = sorted(h.notes, key=lambda nt: nt.day)
            # First 3 notes share repeated boilerplate & stale sentence; note 4 carries novel sentence!
            s0 = set(s.strip() for s in s_notes[0].text.split(".") if s.strip())
            s1 = set(s.strip() for s in s_notes[1].text.split(".") if s.strip())
            s2 = set(s.strip() for s in s_notes[2].text.split(".") if s.strip())
            s3 = set(s.strip() for s in s_notes[3].text.split(".") if s.strip())
            assert len(s0 & s1 & s2) >= 3  # 2 boilerplate sentences + 1 stale c2 sentence repeated verbatim 3x!
            assert len(s3 - (s0 | s1 | s2)) >= 1  # novel late-arriving c6 reversal in note 4!

        # 8. F7-2: Longitudinal Trajectory x Arm-Dependent Informative Right-Censoring RMST
        law_ic = by_fam["f7_infocens_longit_num_rmst"]
        tab_ic, ref_ic = dg._census_population(law_ic), dg._reference(law_ic)
        assert law_ic.outcome_type == "rmst" and law_ic.ate_feasible and law_ic.cate_feasible
        assert tab_ic.a0.follow is not None and tab_ic.a1.follow is not None
        assert float(min(tab_ic.a0.follow[:, -1].min(), tab_ic.a1.follow[:, -1].min())) >= 0.16
        assert float(tab_ic.a0.follow[:, -1].max() - tab_ic.a0.follow[:, -1].min()) >= 0.10
        assert float(tab_ic.a1.follow[:, -1].max() - tab_ic.a1.follow[:, -1].min()) >= 0.10
        assert ref_ic.z is not None and ref_ic.z >= 6.0
        ch = dg._CLINICAL_CHANNELS[split]
        for d in law_ic.draws:
            st_ic, _ = law_ic.sample_draw(d)
            assert st_ic.histories_ctx is not None and st_ic.event_time_ctx is not None and st_ic.event_indicator_ctx is not None
            for h in st_ic.histories_ctx[:20]:
                assert len(h.labs[ch["lab_primary"]]) == 3 and len(h.vitals[ch["vital_primary"]]) == 3
            assert not _prod_marginal_i5_failed(st_ic.event_time_ctx, st_ic.event_indicator_ctx, st_ic.A_ctx, H)
            for pseed in range(200):
                folds = _swap_symmetric_folds(st_ic.A_ctx, 5, np.random.default_rng(pseed))
                for fk in range(5):
                    keep = folds != fk
                    assert not _prod_marginal_i5_failed(st_ic.event_time_ctx[keep], st_ic.event_indicator_ctx[keep], st_ic.A_ctx[keep], H)

        # 9. F7-3: Cross-Modal Structural Positivity Wall under Independent Non-Wall ~25% Missingness (Bounded Binary!)
        law_pw = by_fam["f7_partial_obs_positivity_wall"]
        tab_pw, ref_pw = dg._census_population(law_pw), dg._reference(law_pw)
        assert law_pw.outcome_type == "binary" and not law_pw.structurally_identified and not law_pw.ate_feasible
        assert ref_pw.sharp_stratified_bounds is not None and (ref_pw.sharp_stratified_bounds[0] > 0.0 or ref_pw.sharp_stratified_bounds[1] < 0.0)
        wall_pw = (tab_pw.x[:, 1] == 1) & (tab_pw.x[:, 2] == 1)
        w_pw = tab_pw.mass / tab_pw.mass.sum()
        # Exact census independence between wall mask and BOTH non-wall missingness indicators (notes & PROs)!
        for miss_col in (3, 4):
            miss_ind = (tab_pw.x[:, miss_col] == 0).astype(float)
            assert float(np.sum(w_pw * miss_ind)) == pytest.approx(0.25, abs=1e-12)
            cov = float(np.sum(w_pw * (miss_ind - 0.25) * (wall_pw.astype(float) - float(np.sum(w_pw * wall_pw)))))
            assert abs(cov) < 1e-12
        # Split-agnostic wall arm check (P1-09: zero hardcoded sealed orientation!)
        wall_props = np.unique(tab_pw.prop[wall_pw])
        assert len(wall_props) == 1 and float(wall_props[0]) in (0.0, 1.0)
        for d in law_pw.draws:
            st_pw, _ = law_pw.sample_draw(d)
            assert st_pw.histories_ctx is not None
            note_miss = np.array([len(h.notes) == 0 for h in st_pw.histories_ctx])
            pro_miss = np.array([len(h.pros) == 0 for h in st_pw.histories_ctx])
            assert 0.18 <= float(note_miss.mean()) <= 0.32 and 0.18 <= float(pro_miss.mean()) <= 0.32
            w_emp = np.array([
                (max(h.labs[ch["lab_primary"]], key=lambda p: p[0])[1] >= 390.0)
                and any(cb["cross_wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ()))
                for h in st_pw.histories_ctx
            ])
            idx0, idx1 = np.where(st_pw.A_ctx == 0)[0], np.where(st_pw.A_ctx == 1)[0]
            fold_id = np.zeros(len(w_emp), dtype=int); fold_id[idx0] = np.arange(len(idx0)) % 5; fold_id[idx1] = np.arange(len(idx1)) % 5
            for f in range(5):
                assert int(w_emp[fold_id != f].sum()) >= 220


# ---------------------------------------------------------------------------
# 6. Independent 250k MC Oracle Verification, Determinism, Query Prefix Independence, & Capture Shift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("law", [l for l in ALL_LAWS if dg._is_mc_reference_family(l.family_id)], ids=lambda l: l.law_id)
def test_mc_laws_250k_independent_oracle_verification(law):
    ref = dg._reference(law)
    rng = np.random.default_rng(20261211 + law.stream)
    n_ind = 250_000
    if dg._is_continuous_numeric_family(law.family_id):
        is_su = dg._is_single_unit_numeric_family(law.family_id)
        raw_v, uf = dg._draw_numeric_values(law.split, n_ind, rng, single_unit=is_su)
        canon = dg._canonicalize_numeric_batch(law.split, raw_v, uf, single_unit=is_su)
        _, a0, a1 = dg._eval_numeric_law(law, canon)
        tau = a1.mu - a0.mu
        assert ref.reference_ate_mc_se == 0.0
    else:
        wcfg = dg._WIDE_CFG[law.split]
        is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
        d_w = int(wcfg["d_dense"] if is_dense else wcfg["d_cont"] if law.family_id == "f6_wide_cont" else wcfg["d_bin"] if law.family_id == "f6_wide_bin" else wcfg["d_rmst"])
        X_w = dg._draw_matched_wide_panel(law, n_ind, d_w, rng)
        mm_ref = None
        if law.family_id == "f6_wide_rmst":
            u_mm = rng.random((n_ind, 2))
            mm_ref = np.column_stack((np.where(u_mm[:, 0] < 0.5, -1, 1), np.where(u_mm[:, 1] < 0.38, -1, np.where(u_mm[:, 1] < 0.76, 1, 0))))
        _, a0, a1 = dg._eval_wide_law(law, X_w, mm_ref)
        tau = a1.mu - a0.mu
    mc_ate = float(np.mean(tau))
    mc_se = float(np.std(tau) / math.sqrt(n_ind))
    assert abs(mc_ate - ref.ate) <= max(4.5 * mc_se, 0.005 * max(ref.randomized_sd, 1.0))


@pytest.mark.parametrize("law", ALL_LAWS, ids=lambda l: l.law_id)
def test_roundtrip_reproducibility_and_query_prefix_independence(law):
    st1, tr1 = law.sample_draw(0)
    st2, tr2 = law.sample_draw(0)
    st1.validate()
    assert st1.study_id.startswith("r11_") and len(st1.study_id) == 24
    assert tr1.tier == ("adv_r11_dev" if law.split == "dev" else "adv_r11_sealed")
    assert tr1.metadata["cate_structure"] in {"smooth_nonlinear", "threshold_tree", "none"}
    assert tr1.metadata["numeric_unit_regime"] == law.numeric_unit_regime
    assert np.array_equal(st1.A_ctx, st2.A_ctx)
    assert np.allclose(st1.Y_ctx, st2.Y_ctx, equal_nan=True)
    assert tr1.ate_pop == tr2.ate_pop
    assert np.allclose(tr1.cate_q, tr2.cate_q)
    st_small, tr_small = replace(law, n_q=16).sample_draw(0)
    assert np.allclose(tr_small.cate_q, tr1.cate_q[:16])
    assert np.allclose(tr_small.mu0_q, tr1.mu0_q[:16])
    assert np.allclose(tr_small.mu1_q, tr1.mu1_q[:16])
    if st1.histories_q is not None and st_small.histories_q is not None:
        assert [nt.text for h in st_small.histories_q for nt in h.notes] == [nt.text for h in st1.histories_q[:16] for nt in h.notes]


@pytest.mark.parametrize("law", [DEV_BY_FAM["f2_capture_shift_unseen"], SEALED_BY_FAM["f2_capture_shift_unseen"]], ids=lambda l: l.law_id)
def test_capture_shift_exact_unseen_mask_and_bayes_marginal_oracle(law):
    st, tr = law.sample_draw(0)
    mask = tr.metadata["unseen_capture_query_mask"]
    assert isinstance(mask, np.ndarray) and mask.dtype == bool and len(mask) == law.n_q
    assert 0.15 <= float(mask.mean()) <= 0.55
    assert tr.ate_query != pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 7. Anti-Cheating Registration, All 68 R11 Law-ID Blocks, & Prior 11/11 Retired Locks
# ---------------------------------------------------------------------------


def test_anti_cheating_blocks_all_r11_law_ids_symbols_metadata_and_preserves_prior_locks(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    rep = audit_estimator_source([str(repo_root / "oci" / "swarm_pipeline")])
    assert rep.passed, f"AST audit violations on oci/swarm_pipeline: {rep.violations}"
    assert run_r11_strict_invariance_probes is run_r10_strict_invariance_probes
    assert run_r10_strict_invariance_probes is run_r9_strict_invariance_probes

    assert "adversarial_healthcare_r11_dgps" in FORBIDDEN_IMPORT_SUBSTRINGS
    assert "adversarial_healthcare_r11_dgps" in FORBIDDEN_STRING_SUBSTRINGS
    for sym in (
        "R11Law", "apply_r11_numeric_control",
        "get_adversarial_healthcare_r11_dev_laws", "get_adversarial_healthcare_r11_sealed_laws",
        "get_adversarial_healthcare_r11_sealed_eval_laws",
        "compute_r11_dev_manifest", "compute_r11_sealed_manifest", "compute_r11_sealed_eval_manifest",
        "R11_DEV_CTX_LEXICON", "R11_SEALED_CTX_LEXICON",
        "R11_DEV_NUMERIC_TEMPLATES", "R11_SEALED_NUMERIC_TEMPLATES",
        "R11_DEV_SINGLE_UNIT_TEMPLATES", "R11_SEALED_SINGLE_UNIT_TEMPLATES",
        "numeric_control_family", "numeric_unit_regime", "cate_structure",
    ):
        assert sym in FORBIDDEN_IDENTIFIERS
    for s in ("adv_r11_dev", "adv_r11_sealed", "apply_r11_numeric_control", "R11Law", "numeric_unit_regime", "_CONTROL_SALT", "_LAWS_BY_ID"):
        assert s in FORBIDDEN_EXACT_STRINGS

    # Mechanical 100% top-level declaration coverage in adversarial_healthcare_r11_dgps.py
    gen_tree = ast.parse(Path(dg.__file__).read_text(encoding="utf-8"))
    for node in gen_tree.body:
        names_n: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names_n.append(node.name)
        elif isinstance(node, ast.Assign):
            names_n.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names_n.append(node.target.id)
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            names_n.append(node.name.id)
        for nm in names_n:
            if nm == "__all__":
                continue
            assert nm in FORBIDDEN_IDENTIFIERS or nm.startswith(("R11_DEV_", "R11_SEALED_")), f"Unblocked identifier {nm}"
            assert nm in FORBIDDEN_EXACT_STRINGS or any(b in nm for b in FORBIDDEN_STRING_SUBSTRINGS), f"Unblocked string {nm}"

    # Block ALL 68 R11 law IDs + case variants + ALL 37 emitted OracleTruth.metadata keys + probe aliases (ASTRA11-M1-P1-02)!
    emitted_meta_keys: set[str] = set()
    for law in ALL_LAWS:
        _, tr_m = law.sample_draw(0)
        emitted_meta_keys.update(tr_m.metadata.keys())
        for variant in (law.law_id, law.law_id.upper(), law.law_id.title()):
            f = tmp_path / "bad_law.py"
            f.write_text(f'def f(x):\n    return "{variant}"\n', encoding="utf-8")
            assert not audit_estimator_source([str(f)]).passed, f"Failed to block {variant}"

    assert len(emitted_meta_keys) >= 35
    for mk in sorted(emitted_meta_keys | {"run_r9_strict_invariance_probes", "run_r10_strict_invariance_probes", "run_r11_strict_invariance_probes"}):
        f_str = tmp_path / "bad_meta_str.py"
        f_str.write_text(f"def f():\n    return {mk!r}\n", encoding="utf-8")
        assert not audit_estimator_source([str(f_str)]).passed, f"Failed direct string probe for {mk!r}"
        f_id = tmp_path / "bad_meta_id.py"
        f_id.write_text(f"def f(x):\n    return {mk}\n", encoding="utf-8")
        assert not audit_estimator_source([str(f_id)]).passed, f"Failed direct identifier probe for {mk!r}"

    # Spoofed filename OR spoofed oci/swarm_pipeline/ subtree outside repo root must still fail closed on scoped keys!
    spoof_f = tmp_path / "feasibility.py"
    spoof_f.write_text('def f():\n    return "ate_feasible"\n', encoding="utf-8")
    assert not audit_estimator_source([str(spoof_f)]).passed
    spoof_dir = tmp_path / "oci" / "swarm_pipeline"
    spoof_dir.mkdir(parents=True)
    for fn, snippet in (
        ("feasibility.py", 'def f():\n    return "ate_feasible"\n'),
        ("schema.py", 'def f(x):\n    return cate_feasible\n'),
        ("featurizer_v2.py", "def f(x):\n    return split\n"),
    ):
        sf = spoof_dir / fn
        sf.write_text(snippet, encoding="utf-8")
        assert not audit_estimator_source([str(sf)]).passed, f"Spoofed {fn} bypassed audit!"

    bad_snippets = [
        "from benchmarks.swarm_bench_v1 import adversarial_healthcare_r11_dgps\n",
        'import importlib\ndef f(): return importlib.import_module("benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps")\n',
        'def f(study): return apply_r11_numeric_control(study, law_id="x", control_kind="digit_blind", draw_idx=0)\n',
        'def f(truth): return truth.metadata["numeric_unit_regime"]\n',
        'def f(truth): return truth.metadata["numeric_control_family"]\n',
        'def f(truth): return truth.metadata["cate_structure"]\n',
        'def f(): return "adv_r11_sealed"\n',
        'def f(): return "ADV_R11_DEV"\n',
        'def f(): return "r10_sealed_f1_skewed_bin"\n',
    ]
    for idx, code in enumerate(bad_snippets):
        f = tmp_path / f"bad_{idx}.py"
        f.write_text(code, encoding="utf-8")
        assert not audit_estimator_source([str(f)]).passed, f"Failed to block snippet {idx}: {code!r}"

    # Prior 11/11 retired sealed suite locks remain intact and fail-closed!
    from scripts.swarm import run_sealed_eval as rse

    assert len(rse.RETIRED_CONSUMED_SEALED_SUITES) == 11
    assert "adv_r9_sealed" in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert "adv_r10_sealed" in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert rse.ACTIVE_FRESH_SEALED_SUITES == frozenset()
    assert rse.ACTIVE_SUITE_SPECS == {}
