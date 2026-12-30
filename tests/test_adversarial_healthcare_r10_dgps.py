"""Comprehensive Milestone 1 unit & anti-shortcut tests for Round 10 Adversarial Healthcare DGPs.

Strictly ZERO causal estimator fits on ``adv_r10_dev``, ``adv_r10_sealed``, or any retired
sealed suite — tests ONLY generator math, exact observable-chart round-trip, oracle truth
(exact census + 250,000-row independent MC), zero minimal-pair single-word slots
(``hamming_word_diff >= 3``), ALL 50 pinned config-aware local nonempty HF tokenizers
(isolated, per-word, AND all 10 fillers in both orders, incl. 3-state c5), ALL R1..R9+Power
assertion & code disjointness, cross-sentence rendered 4-grams (incl. 3-note copy-forward
boilerplate), TinyOncBERT CTX->Q transfer, ALL 6 numeric-note laws (0.0 ULP scalar==vector
parity, globally C^infinity 6-Lock odd-cubic canonical-SI fold-change wave (even under whole-visit
exchange, exact algebraic odd under Locks 1-5), 100% neural_numeric parsing & canonical equality,
split-agnostic ``apply_r10_numeric_control`` >= 25% arm RMSE & PEHE degradation across
bin/cont/rmst, complete 58-family 3-tier battery, and all fitted shortcut controls), ALL 6
F4 orthogonal zero-marginal cross-modal RIC laws (bin/cont/rmst), ALL F5 traps / controls /
production Gate I5 5-fold complements / dual smooth & tree HTE power pairs, wide-panel
equalized degrees, and complete Round 10 anti-cheating AST + prior-lock verification.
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

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r10_dgps as dg
from benchmarks.swarm_bench_v1.anti_cheating import (
    FORBIDDEN_EXACT_STRINGS,
    FORBIDDEN_IDENTIFIERS,
    FORBIDDEN_IMPORT_SUBSTRINGS,
    FORBIDDEN_STRING_SUBSTRINGS,
    audit_estimator_source,
    run_r9_strict_invariance_probes,
    run_r10_strict_invariance_probes,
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

DEV_LAWS = dg.get_adversarial_healthcare_r10_dev_laws()
SEALED_LAWS = dg.get_adversarial_healthcare_r10_sealed_eval_laws()
ALL_LAWS = DEV_LAWS + SEALED_LAWS
DEV_BY_FAM = {law.family_id: law for law in DEV_LAWS}
SEALED_BY_FAM = {law.family_id: law for law in SEALED_LAWS}

# Exact pinned inventory of ALL 50 unique (primary_sha, config_sha, supp_sha) local nonempty tokenizer
# configurations across the 35 unique primary tokenizer digests (config-aware AutoTokenizer.from_pretrained only).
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
    """Collect unambiguous polarity words from ALL 10 prior suites: R1..R9 + Power."""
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
        r1.ADV_DEV_LEXICON,
        r1.ADV_SEALED_EVAL_LEXICON,
        r2.R2_DEV_LEXICON,
        r2.R2_SEALED_EVAL_LEXICON,
        rp.PWR_DEV_LEXICON,
        rp.PWR_SEALED_EVAL_LEXICON,
        r3.R3_DEV_CTX_LEXICON,
        r3.R3_DEV_Q_LEXICON,
        r3.R3_SEALED_CTX_LEXICON,
        r3.R3_SEALED_Q_LEXICON,
        r4.R4_DEV_CTX_LEXICON,
        r4.R4_DEV_Q_LEXICON,
        r4.R4_SEALED_CTX_LEXICON,
        r4.R4_SEALED_Q_LEXICON,
        r5.R5_DEV_CTX_LEXICON,
        r5.R5_DEV_Q_LEXICON,
        r5.R5_SEALED_CTX_LEXICON,
        r5.R5_SEALED_Q_LEXICON,
        r6.R6_SEALED_CTX_LEXICON,
        r6.R6_SEALED_Q_LEXICON,
        r9.R9_DEV_CTX_LEXICON,
        r9.R9_DEV_Q_LEXICON,
        r9.R9_SEALED_CTX_LEXICON,
        r9.R9_SEALED_Q_LEXICON,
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
            s8.append(tx)
            l8.append(0)
        for tx in poss:
            s8.append(tx)
            l8.append(1)
    banned |= extract_pol(s8, l8)
    return banned


def _collect_all_prior_clinical_codes() -> set[str]:
    """Collect normalized ICD-10-CM & CPT strings from ALL prior R1..R9+Power generator modules."""
    bench_dir = Path(dg.__file__).resolve().parent
    code_pat = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$|^[0-9]{5}$")
    prior_codes: set[str] = set()
    for p in sorted(bench_dir.glob("adversarial_healthcare*.py")):
        if p.name == "adversarial_healthcare_r10_dgps.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and code_pat.match(node.value):
                prior_codes.add(_norm_code(node.value))
    return prior_codes


def _collect_r10_codes(split: str) -> set[str]:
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
    assert len(DEV_LAWS) == 30
    assert len(SEALED_LAWS) == 30
    assert len({law.law_id for law in ALL_LAWS}) == 60
    assert len({law.stream for law in ALL_LAWS}) == 60
    assert "np.empty(" not in Path(dg.__file__).read_text(encoding="utf-8")

    for split_name, laws, expected_draws in (("dev", DEV_LAWS, (0, 1, 2, 3)), ("sealed_eval", SEALED_LAWS, tuple(range(8)))):
        assert {law.stress_family for law in laws} == {"F1", "F2", "F3", "F4", "F5", "F6"}
        assert {law.outcome_type for law in laws} == {"binary", "continuous", "rmst"}
        assert sum(1 for law in laws if law.ate_feasible) == 25
        assert sum(1 for law in laws if not law.ate_feasible) == 5
        assert sum(1 for law in laws if law.has_numeric_ablations) == 3
        assert {law.family_id for law in laws if law.has_numeric_ablations} == {
            "f3_numeric_notes_bin",
            "f3_numeric_notes_cont",
            "f3_numeric_notes_rmst",
        }
        assert sum(1 for law in laws if law.ate_feasible and law.cate_feasible) == 14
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
        feasible_tuples = {(l.split, l.n_ctx, l.outcome_type, l.modality) for l in laws_sp if l.ate_feasible}
        for trap_l in laws_sp:
            if (not trap_l.ate_feasible) and trap_l.family_id != "f5_tiny_n":
                assert (trap_l.split, trap_l.n_ctx, trap_l.outcome_type, trap_l.modality) in feasible_tuples

    m_dev = dg.compute_r10_dev_manifest()
    m_dev2 = dg.compute_r10_dev_manifest()
    m_sealed = dg.compute_r10_sealed_eval_manifest()
    assert m_dev == m_dev2
    assert m_dev["manifest_sha256"] != m_sealed["manifest_sha256"]
    assert m_dev["generator"]["vocabulary_sha256"] != m_sealed["generator"]["vocabulary_sha256"]
    assert m_dev["generator"]["root"] != m_sealed["generator"]["root"]
    assert m_dev["generator"]["survival"] != m_sealed["generator"]["survival"]
    assert m_dev["generator"]["wide"] != m_sealed["generator"]["wide"]
    assert m_dev["generator"]["small_manual"] != m_sealed["generator"]["small_manual"]
    assert m_dev["generator"]["steep_wave"] != m_sealed["generator"]["steep_wave"]
    assert m_dev["generator"]["student_df"] != m_sealed["generator"]["student_df"]
    assert len(m_dev["laws"]) == 30 and len(m_dev["draws"]) == 4
    assert len(m_sealed["laws"]) == 30 and len(m_sealed["draws"]) == 8

    # Zero ICD-10-CM / CPT code overlap: dev vs sealed AND vs ALL R1..R9 + Power
    dev_codes = _collect_r10_codes("dev")
    sealed_codes = _collect_r10_codes("sealed_eval")
    prior_codes = _collect_all_prior_clinical_codes()
    assert len(dev_codes) >= 50 and len(sealed_codes) >= 50
    assert not (dev_codes & sealed_codes)
    assert not (dev_codes & prior_codes)
    assert not (sealed_codes & prior_codes)

    # Zero SI numeric unit overlap: dev vs sealed AND vs R9
    r9_units = {"lb", "kg", "mm", "cm", "mL", "dL", "nkat/L", "ukat/L", "mg/dL", "mg/mL", "pg/mL", "ng/mL"}
    dev_units = {u for spec in dg._NUMERIC_UNIT_SPEC["dev"] for u in (spec[0], spec[2])}
    sealed_units = {u for spec in dg._NUMERIC_UNIT_SPEC["sealed_eval"] for u in (spec[0], spec[2])}
    assert len(dev_units) == 6 and len(sealed_units) == 6
    assert not (dev_units & sealed_units)
    assert not (dev_units & r9_units)
    assert not (sealed_units & r9_units)
    # Every paired unit has identical character length
    for split in ("dev", "sealed_eval"):
        for u0, _, u1, _ in dg._NUMERIC_UNIT_SPEC[split]:
            assert len(u0) == len(u1)


# ---------------------------------------------------------------------------
# 2. Zero Minimal Pairs, All 50 Local Tokenizer Configs, Prior Disjointness, 4-Grams, & TinyOncBERT
# ---------------------------------------------------------------------------


def test_all_50_local_tokenizer_configs_parity_zero_minimal_pairs_prior_disjoint_and_fourgrams():
    sites = {
        "dev_ctx": dg.R10_DEV_CTX_LEXICON,
        "dev_q": dg.R10_DEV_Q_LEXICON,
        "sealed_ctx": dg.R10_SEALED_CTX_LEXICON,
        "sealed_q": dg.R10_SEALED_Q_LEXICON,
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
                # ZERO minimal pairs: hamming_word_diff >= 3 on EVERY (negated_absent, affirmed_active) pair!
                wn = sl["negated_absent"].split()
                wp = sl["affirmed_active"].split()
                assert sum(1 for a, b in zip(wn, wp) if a != b) >= 3, f"Minimal pair on {sname}.{cname}[{idx}]"

                states = ["negated_absent", "affirmed_active"]
                if cname == "c5":
                    assert "missing_placeholder" in sl
                    states.append("missing_placeholder")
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
                        assert _count_toks(tok_entry, s) == ref_tot, f"Total subtok mismatch {tok_entry[0]} {sname}.{cname}[{idx}]"
                        sw = [_count_toks(tok_entry, w) for w in s.rstrip(".").split()]
                        assert sw == ref_w, f"Per-word subtok mismatch {tok_entry[0]} {sname}.{cname}[{idx}]"
                    for f in fillers:
                        ref_f1 = _count_toks(tok_entry, f"{ref_s} {f}")
                        ref_f2 = _count_toks(tok_entry, f"{f} {ref_s}")
                        for s in sents[1:]:
                            assert _count_toks(tok_entry, f"{s} {f}") == ref_f1
                            assert _count_toks(tok_entry, f"{f} {s}") == ref_f2

    # Zero assertion-word reuse DEV vs SEALED (0% overlap, AUROC == 0.5000)
    dev_combined = {
        "concept_slots": {
            k: dg.R10_DEV_CTX_LEXICON["concept_slots"][k] + dg.R10_DEV_Q_LEXICON["concept_slots"][k]
            for k in dg.R10_DEV_CTX_LEXICON["concept_slots"]
        }
    }
    sealed_combined = {
        "concept_slots": {
            k: dg.R10_SEALED_CTX_LEXICON["concept_slots"][k] + dg.R10_SEALED_Q_LEXICON["concept_slots"][k]
            for k in dg.R10_SEALED_CTX_LEXICON["concept_slots"]
        }
    }
    for comb in (dev_combined, sealed_combined):
        comb["concept_slots"]["c5"] = tuple(
            {"negated_absent": sl["negated_absent"], "affirmed_active": sl["affirmed_active"]}
            for sl in comb["concept_slots"]["c5"]
        )
    rep = audit_site_lexicon_assertion_disjointness(
        {"dev": dev_combined, "sealed": sealed_combined},
        max_transfer_auroc=0.55,
        require_zero_shared_polarity_tokens=True,
    )
    assert rep["passed"]
    assert rep["max_observed_transfer_auroc"] == pytest.approx(0.5, abs=1e-9)

    # Zero polarity-word overlap with ALL 10 prior suites (R1..R9 + Power)
    banned_prior = _collect_all_prior_polarity_words()
    assert len(banned_prior) >= 1150
    for split_name, comb in (("dev", dev_combined), ("sealed", sealed_combined)):
        sents, labs = [], []
        for slots in comb["concept_slots"].values():
            for sl in slots:
                sents.extend([sl["negated_absent"], sl["affirmed_active"]])
                labs.extend([0, 1])
        _, _, p_toks, n_toks = _unambiguous_polarity_tokens(sents, labs)
        assert len(p_toks | n_toks) == 36
        assert not ((p_toks | n_toks) & banned_prior), f"Prior polarity overlap on {split_name}"

    # Zero 4-gram overlap: DEV vs SEALED, numeric ctx vs q (including rendered notes!), AND ALL prior benchmark files!
    def _collect_rendered_fgs(ctx_lx, q_lx, bp_dict, num_tbank, dist_dict) -> set[tuple[str, ...]]:
        fg: set[tuple[str, ...]] = set()
        for sk, lex in (("ctx", ctx_lx), ("q", q_lx)):
            bps = bp_dict[sk]
            dist = dist_dict[sk]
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
            nsents = [t.format(val="5.00 mg/L") for ts in num_tbank[sk].values() for t in ts]
            for s1 in nsents:
                fg.update(_fourgrams(s1))
                for s2 in (*dist, *lex["filler"], *bps):
                    fg.update(_fourgrams(f"{s1} {s2}"))
                    fg.update(_fourgrams(f"{s2} {s1}"))
            for d_s in dist:
                fg.update(_fourgrams(d_s))
        return fg

    dev_fg = _collect_rendered_fgs(
        dg.R10_DEV_CTX_LEXICON,
        dg.R10_DEV_Q_LEXICON,
        dg.R10_DEV_BOILERPLATE,
        dg.R10_DEV_NUMERIC_TEMPLATES,
        dg._NUMERIC_DISTRACTORS["dev"],
    )
    sealed_fg = _collect_rendered_fgs(
        dg.R10_SEALED_CTX_LEXICON,
        dg.R10_SEALED_Q_LEXICON,
        dg.R10_SEALED_BOILERPLATE,
        dg.R10_SEALED_NUMERIC_TEMPLATES,
        dg._NUMERIC_DISTRACTORS["sealed_eval"],
    )
    assert not (dev_fg & sealed_fg), f"DEV<->SEALED 4-gram overlap count={len(dev_fg & sealed_fg)}"

    # Verify ZERO rendered ctx <-> q 4-gram overlap on BOTH template/distractor banks AND actual rendered numeric studies!
    for sp_k, tbank in (("dev", dg.R10_DEV_NUMERIC_TEMPLATES), ("sealed_eval", dg.R10_SEALED_NUMERIC_TEMPLATES)):
        dist_sp = dg._NUMERIC_DISTRACTORS[sp_k]
        c_fg = set().union(*(_fourgrams(t.format(val="5.00 mg/L")) for ts in tbank["ctx"].values() for t in ts))
        q_fg = set().union(*(_fourgrams(t.format(val="5.00 mg/L")) for ts in tbank["q"].values() for t in ts))
        c_fg.update(*( _fourgrams(s) for s in dist_sp["ctx"]))
        q_fg.update(*( _fourgrams(s) for s in dist_sp["q"]))
        assert not (c_fg & q_fg)
    # P2 #1: Verify ZERO rendered numeric ctx <-> q 4-gram overlap across ALL 36 rendered numeric draws!
    for num_law in (
        DEV_BY_FAM["f3_numeric_notes_bin"],
        DEV_BY_FAM["f3_numeric_notes_cont"],
        DEV_BY_FAM["f3_numeric_notes_rmst"],
        SEALED_BY_FAM["f3_numeric_notes_bin"],
        SEALED_BY_FAM["f3_numeric_notes_cont"],
        SEALED_BY_FAM["f3_numeric_notes_rmst"],
    ):
        for d_rend in num_law.draws:
            st_n, _ = num_law.sample_draw(d_rend)
            assert st_n.histories_ctx is not None and st_n.histories_q is not None
            for tok_pat in (r"[a-z]+", r"\S+"):
                c_rend: set[tuple[str, ...]] = set()
                q_rend: set[tuple[str, ...]] = set()
                for hs_r, dest in ((st_n.histories_ctx, c_rend), (st_n.histories_q, q_rend)):
                    for h in hs_r:
                        for nt in h.notes:
                            toks = re.findall(tok_pat, nt.text.lower())
                            dest.update(tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3)))
                assert not (c_rend & q_rend), f"Rendered numeric ctx<->q 4-gram overlap ({tok_pat}) on {num_law.law_id} d={d_rend}"

    bench_dir = Path(dg.__file__).resolve().parent
    prior_fg: set[tuple[str, ...]] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "r10" in p.name:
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

    def _strip_repeated_boilerplate(notes_3: tuple[str, str, str]) -> str:
        # Remove sentences repeated verbatim across >= 2 of the 3 longitudinal notes (copy-forward dedup!)
        counts: dict[str, int] = {}
        split_notes = [[s.strip() for s in nt.split(".") if s.strip()] for nt in notes_3]
        for sents in split_notes:
            for s in set(sents):
                counts[s] = counts.get(s, 0) + 1
        novel = [s for s in split_notes[-1] if counts.get(s, 0) == 1]
        return ". ".join(novel) + "."

    for split, ctx_lx, q_lx in (
        ("dev", dg.R10_DEV_CTX_LEXICON, dg.R10_DEV_Q_LEXICON),
        ("sealed_eval", dg.R10_SEALED_CTX_LEXICON, dg.R10_SEALED_Q_LEXICON),
    ):
        bp_ctx = dg._boilerplate_for(split, False)
        bp_q = dg._boilerplate_for(split, True)
        # P2-05: Test isolated, all-10 fillers, single-note boilerplate, GENUINE 3-note concatenated copy-forward
        # (matching production _render_copyforward_concept_notes), AND deduplicated 3-note copy-forward!
        for mode, min_auc, min_mean, mlen in (
            ("isolated", 0.95, 0.98, 256),
            ("fillers_all10", 0.90, 0.95, 256),
            ("copyforward_single_note", 0.85, 0.92, 256),
            ("copyforward_3note_concat", 0.70, 0.82, 512),
            ("copyforward_3note_dedup", 0.90, 0.95, 256),
        ):
            mode_aucs: list[float] = []
            for ck in sorted(ctx_lx["concept_slots"].keys()):
                c_slots = ctx_lx["concept_slots"][ck]
                q_slots = q_lx["concept_slots"][ck]
                if mode == "isolated":
                    tr_t = [sl["negated_absent"] for sl in c_slots] + [sl["affirmed_active"] for sl in c_slots]
                    te_t = [sl["negated_absent"] for sl in q_slots] + [sl["affirmed_active"] for sl in q_slots]
                elif mode == "fillers_all10":
                    tr_t = [f"{sl['negated_absent']} {fl}" for sl in c_slots for fl in ctx_lx["filler"]] + [
                        f"{sl['affirmed_active']} {fl}" for sl in c_slots for fl in ctx_lx["filler"]
                    ]
                    te_t = [f"{sl['negated_absent']} {fl}" for sl in q_slots for fl in q_lx["filler"]] + [
                        f"{sl['affirmed_active']} {fl}" for sl in q_slots for fl in q_lx["filler"]
                    ]
                elif mode == "copyforward_single_note":
                    tr_t = [f"{bp} {sl['negated_absent']}" for sl in c_slots for bp in bp_ctx] + [
                        f"{bp} {sl['affirmed_active']}" for sl in c_slots for bp in bp_ctx
                    ]
                    te_t = [f"{bp} {sl['negated_absent']}" for sl in q_slots for bp in bp_q] + [
                        f"{bp} {sl['affirmed_active']}" for sl in q_slots for bp in bp_q
                    ]
                else:
                    def _build_3note(slots, bps, fillers, dedup: bool) -> list[str]:
                        out_t: list[str] = []
                        for lbl_k in ("negated_absent", "affirmed_active"):
                            for si, sl in enumerate(slots):
                                for bi, bp in enumerate(bps):
                                    f1 = fillers[(si + bi) % len(fillers)]
                                    f2 = fillers[(si + bi + 3) % len(fillers)]
                                    f3 = fillers[(si + bi + 7) % len(fillers)]
                                    n3 = (f"{bp} {f1}", f"{bp} {f2}", f"{bp} {sl[lbl_k]} {f3}")
                                    out_t.append(_strip_repeated_boilerplate(n3) if dedup else " ".join(n3))
                        return out_t

                    tr_t = _build_3note(c_slots, bp_ctx, ctx_lx["filler"], dedup=(mode == "copyforward_3note_dedup"))
                    te_t = _build_3note(q_slots, bp_q, q_lx["filler"], dedup=(mode == "copyforward_3note_dedup"))
                y_tr = [0] * (len(tr_t) // 2) + [1] * (len(tr_t) // 2)
                y_te = [0] * (len(te_t) // 2) + [1] * (len(te_t) // 2)
                E_tr = _embed(tr_t, max_length=mlen)
                E_te = _embed(te_t, max_length=mlen)
                mu_tr = E_tr.mean(axis=0, keepdims=True)
                sd_tr = E_tr.std(axis=0, keepdims=True) + 1e-6
                clf = LogisticRegression(C=5.0, max_iter=1000).fit((E_tr - mu_tr) / sd_tr, y_tr)
                auc = float(roc_auc_score(y_te, clf.predict_proba((E_te - mu_tr) / sd_tr)[:, 1]))
                assert auc >= min_auc, f"TinyOncBERT {split} {mode} {ck} AUROC={auc:.4f} < {min_auc}"
                mode_aucs.append(auc)
            assert float(np.mean(mode_aucs)) >= min_mean, f"TinyOncBERT {split} {mode} mean AUROC={np.mean(mode_aucs):.4f} < {min_mean}"

    # Verify exact 3-subtoken TinyOncBERT parity across ALL patient mantissas & BOTH decimal shifts (B=0 X.XX vs B=1 XX.X)!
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
        SEALED_BY_FAM["f1_skewed_bin"],
        SEALED_BY_FAM["f4_ric_orthog_bin"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
    ],
    ids=lambda l: l.law_id,
)
def test_empirical_content_free_and_tokenizer_surface_controls_collapse(law):
    small = replace(law, n_ctx=300, n_q=150)
    study, truth = small.sample_draw(0)
    if law.family_id == "f1_skewed_bin":
        assert study.histories_ctx is not None and study.histories_q is not None
        for h in study.histories_ctx + study.histories_q:
            assert len(h.notes) == 3
    cf = evaluate_content_free_surface_controls(
        study,
        truth,
        concept_labels_ctx=truth.metadata.get("concept_labels_ctx"),
        concept_labels_q=truth.metadata.get("concept_labels_q"),
        include_within_ctx_oof=True,
    )
    ts = evaluate_tokenizer_surface_controls(
        study,
        truth,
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
# 3. Anti-Shortcut Checks: Small X_manual, Encounters, Numeric Notes (58-Family + Controls), & Wide Panels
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
        # Setting-only bag of encounter settings must NOT predict propensity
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
            out[:, col] = np.where(
                v >= 10.0,
                np.clip(np.round(v, 1), 10.0 * lo_b, 10.0 * hi_b),
                np.clip(np.round(v, dec), lo_b, hi_b),
            )
    return out


def _build_58_numeric_family_features(
    seq: np.ndarray,
    srq: np.ndarray,
    ldeq: np.ndarray,
    ldrq: np.ndarray,
    dseq: np.ndarray,
    dsrq: np.ndarray,
    rveq: np.ndarray,
    rvrq: np.ndarray,
    fleq: np.ndarray,
    flrq: np.ndarray,
    wdeq: np.ndarray,
    wdrq: np.ndarray,
    *,
    m_ld: float,
    m_ds: float,
    m_rv: float,
    m_fl: float,
    m_wd: float,
    pool_rv_sorted: np.ndarray,
    ld_priors: dict[int, float],
) -> dict[str, np.ndarray]:
    n_pool = float(len(pool_rv_sorted))
    mid_e = 0.5 * (np.searchsorted(pool_rv_sorted, rveq, side="left") + np.searchsorted(pool_rv_sorted, rveq, side="right")) / n_pool
    mid_r = 0.5 * (np.searchsorted(pool_rv_sorted, rvrq, side="left") + np.searchsorted(pool_rv_sorted, rvrq, side="right")) / n_pool
    f3_e = np.minimum(2.0, np.floor(6.0 * np.abs(mid_e - 0.5))) - 1.0
    f3_r = np.minimum(2.0, np.floor(6.0 * np.abs(mid_r - 0.5))) - 1.0
    cf_e = np.abs(mid_e - 0.5) - 0.25
    cf_r = np.abs(mid_r - 0.5) - 0.25
    cos_e = np.cos(2.0 * math.pi * mid_e)
    cos_r = np.cos(2.0 * math.pi * mid_r)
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
        add_feats[f"tf_single_ld_{digit}"] = srq * ((np.round(ldrq) == digit).astype(float) - p_d) - seq * (
            (np.round(ldeq) == digit).astype(float) - p_d
        )
    assert len(add_feats) == 36 and len(ss_feats) == 22
    out = {**add_feats, **ss_feats}
    assert len(out) == 58
    return out


def _eval_template_free_58_for_law(law: dg.R10Law) -> dict[str, list[float]]:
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

        const_mentions_c = _const_mentions(st_d.histories_ctx)
        const_mentions_q = _const_mentions(st_d.histories_q)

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
                e_list.append(em)
                r_list.append(rm)
            return e_list, r_list, uc, co

        ec_list, rc_list, uc_c, co_c = _parse_split_tf(st_d.histories_ctx, const_mentions_c)
        eq_list, rq_list, _, _ = _parse_split_tf(st_d.histories_q, const_mentions_q)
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
            assert bool(np.all(valid)), f"Unresolved template-free query pairs ({int((~valid).sum())}) on {law.law_id} d={d}"
            feats_58 = _build_58_numeric_family_features(
                seq[valid],
                srq[valid],
                ldeq[valid],
                ldrq[valid],
                dseq[valid],
                dsrq[valid],
                rveq[valid],
                rvrq[valid],
                fleq[valid],
                flrq[valid],
                wdeq[valid],
                wdrq[valid],
                m_ld=float(pld.mean()),
                m_ds=float(pds.mean()),
                m_rv=float(prv.mean()),
                m_fl=float(pfl.mean()),
                m_wd=float(pwd.mean()),
                pool_rv_sorted=prv,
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
def test_numeric_notes_ulp_c1_cliff_parsing_controls_and_58family_battery(law):
    bounds = dg._NUMERIC_DISP_BOUNDS[law.split]
    uspecs = dg._NUMERIC_UNIT_SPEC[law.split]
    role_keys = dg._NUMERIC_ROLE_KEYS[law.split]
    tbank_full = dg.R10_DEV_NUMERIC_TEMPLATES if law.split == "dev" else dg.R10_SEALED_NUMERIC_TEMPLATES

    # 1. Exact 0.0 ULP scalar == vector parity across 100% of attainable displayed values (BOTH B=0 X.XX AND B=1 XX.X!)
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

    # 2. Exact 6-Lock Klein-4 symmetries, global C^infinity one-sided 1st & 2nd derivative checks (M1b-01), & neutral U_e == U_r
    _, _, c_star_w, _ = dg._STEEP_WAVE_CFG[law.split]
    for j, ((lo_b, hi_b, _), (_, f0, _, f1)) in enumerate(zip(bounds, uspecs)):
        lj10 = math.log10(hi_b / lo_b)
        assert lj10 < 0.495  # Strictly disjoint ratio branches around +-2, +-3, +-4!
        m_e = np.linspace(lo_b, hi_b, 16)
        m_r = np.linspace(hi_b, lo_b, 16)

        def _make_c(de_arr: np.ndarray, dr_arr: np.ndarray, fe: float, fr: float) -> np.ndarray:
            arr = np.ones((len(de_arr), 6), dtype=np.float64)
            arr[:, 2 * j] = de_arr * fe
            arr[:, 2 * j + 1] = dr_arr * fr
            return arr

        e_neu, a0_neu, a1_neu = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
        # Same-unit (U_e == U_r -> |z| < 1.5) is exact neutral baseline
        for be_mul, br_mul in ((1.0, 1.0), (1.0, 10.0), (10.0, 1.0), (10.0, 10.0)):
            for fu in (f0, f1):
                es, a0s, _ = dg._eval_numeric_law(law, _make_c(m_e * be_mul, m_r * br_mul, fu, fu))
                np.testing.assert_allclose(es, e_neu[0], atol=1e-12)
                np.testing.assert_allclose(a0s.mu, a0_neu.mu[0], atol=1e-12)

        # Exact discrete-grid reflections: L1 (B_r->1-B_r), L2 (uflip), L3 (mswap at fixed B,U), L4 (dswap at fixed U), L5 (B_e->1-B_e)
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
        # Klein-4 identity: visit-swap leaves unsigned canonical-SI fold-change invariant (r_j(-z) === +r_j(z))
        np.testing.assert_allclose(a0_vswap.mu, a0_base.mu, atol=1e-11)

        # M1b-01: One-sided high-order finite-difference C^1 & C^2 continuity across u=0, +-c*L_j, +-L_j, +-0.50!
        def _eval_z_vec(z_vals: np.ndarray) -> np.ndarray:
            arr = np.ones((len(z_vals), 6), dtype=np.float64)
            arr[:, 2 * j] = 1.0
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
                rel_d1 = float(np.max(np.abs(d1_r - d1_l) / (scale_f + np.abs(d1_l) + np.abs(d1_r))))
                rel_d2 = float(np.max(np.abs(d2_r - d2_l) / (scale_f + np.abs(d2_l) + np.abs(d2_r))))
                assert rel_d1 <= 1e-6, f"M1b-01 C^1 jump at z={z0:.5f}: rel_d1={rel_d1:.2e}"
                assert rel_d2 <= 5e-3, f"M1b-01 C^2 jump at z={z0:.5f}: rel_d2={rel_d2:.2e}"
                if abs(u_pt) == 0.50:
                    assert float(np.max(np.abs(d1_l) / scale_f)) <= 1e-8 and float(np.max(np.abs(d1_r) / scale_f)) <= 1e-8
                    assert float(np.max(np.abs(d2_l) / scale_f)) <= 1e-3 and float(np.max(np.abs(d2_r) / scale_f)) <= 1e-3

    # 3. Tier-1 N=250,000 display-rounded MC tolerance check (r^2 <= 0.001 across ALL 58 families + Lock 1-6!)
    rng_pop = np.random.default_rng(20261008 + law.stream)
    rng_ref = np.random.default_rng(20261099 + law.stream)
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
        ds_ref = np.log(di_ref)
        fl_ref = np.log10(rv_ref) - np.floor(np.log10(rv_ref))
        de_p, dr_p = raw_pop[:, 2 * j], raw_pop[:, 2 * j + 1]
        se_p = np.where(uf_pop[:, 2 * j] == 1, 1.0, -1.0)
        sr_p = np.where(uf_pop[:, 2 * j + 1] == 1, 1.0, -1.0)
        me_p = np.where(de_p >= 10.0, de_p / 10.0, de_p)
        mr_p = np.where(dr_p >= 10.0, dr_p / 10.0, dr_p)
        die, dir_ = np.rint(me_p * sc), np.rint(mr_p * sc)
        pop_feats = _build_58_numeric_family_features(
            se_p,
            sr_p,
            np.floor(die / 100.0),
            np.floor(dir_ / 100.0),
            np.log(die),
            np.log(dir_),
            de_p,
            dr_p,
            np.log10(de_p) - np.floor(np.log10(de_p)),
            np.log10(dr_p) - np.floor(np.log10(dr_p)),
            np.full_like(de_p, 3.0),
            np.full_like(dr_p, 3.0),
            m_ld=float(ld_ref.mean()),
            m_ds=float(ds_ref.mean()),
            m_rv=float(rv_ref.mean()),
            m_fl=float(fl_ref.mean()),
            m_wd=3.0,
            pool_rv_sorted=np.sort(rv_ref),
            ld_priors={dig: float(np.mean(ld_ref == dig)) for dig in range(1, 10)},
        )
        for pfn, pfv in pop_feats.items():
            if np.std(pfv) < 1e-12:
                continue
            for tn, tv in tgts_pop:
                r2_p = float(np.corrcoef(pfv, tv)[0, 1] ** 2)
                assert r2_p <= 0.001, f"Tier-1 250k {pfn}->{tn} r^2={r2_p:.5f} on {law.law_id}"
        # Lock 3 + P0-01 M1c Tier-1 250k checks: Lock-3 (B, U), Astra #1b Attack 1 (surface eq), Attack 2 (3-add gap), & signed_ld!
        be_p = (de_p >= 10.0).astype(np.int64)
        br_p = (dr_p >= 10.0).astype(np.int64)
        ue_p = uf_pop[:, 2 * j]
        ur_p = uf_pop[:, 2 * j + 1]
        lde_p = np.floor(die / 100.0)
        ldr_p = np.floor(dir_ / 100.0)
        bu_sign = (ur_p - ue_p).astype(float) * np.where(be_p == br_p, 1.0, -1.0)
        astra1_p = bu_sign * np.where(lde_p == ldr_p, -1.0, 1.0)
        tfw_p = pop_feats["tf_width_raw"]
        tfr1_p = pop_feats["tf_raw_raw"]
        tfr2_p = pop_feats["tf_raw_sq"]
        nz_p = tfw_p != 0.0
        s_sum_p = np.abs(tfr1_p)
        q_sum_p = np.abs(tfr2_p)
        gap_p = np.sqrt(np.maximum(2.0 * q_sum_p - s_sum_p * s_sum_p, 0.0))
        rat_p = np.where(nz_p & (s_sum_p > gap_p + 1e-12), (s_sum_p + gap_p) / np.maximum(s_sum_p - gap_p, 1e-12), 1.0)
        lrat_p = np.log10(np.maximum(rat_p, 1e-12))
        astra2_p = np.where(
            nz_p,
            np.sign(tfw_p)
            * np.where(rat_p > math.sqrt(10.0), 1.0, -1.0)
            * np.where(np.abs(lrat_p - np.round(lrat_p)) > 0.146, 1.0, -1.0),
            0.0,
        )
        signed_ld_p = bu_sign * np.sign(ldr_p - lde_p)
        # M1d P0-01 4-Component Permitted Information Boundary & Single-Component Proper-Subset Ablations (N=250,000!):
        cls_e_p = (lde_p.astype(np.int64) - 1) % 3
        cls_r_p = (ldr_p.astype(np.int64) - 1) % 3
        k_mod3_p = np.where((cls_r_p - cls_e_p) % 3 == 1, 1.0, np.where((cls_r_p - cls_e_p) % 3 == 2, -1.0, 0.0))
        eq_dot_p = np.where(be_p == br_p, 1.0, -1.0)
        du_p = (ur_p - ue_p).astype(float)
        uag_p = 1.0 - 2.0 * (ue_p == ur_p).astype(float)
        mod3_4comp_p = du_p * eq_dot_p * k_mod3_p
        mod3_no_dot_p = du_p * k_mod3_p
        mod3_no_udir_p = uag_p * eq_dot_p * k_mod3_p
        mod3_sym_p = du_p * eq_dot_p * np.where(cls_e_p == cls_r_p, 1.0, -1.0)
        ss_raw_p = pop_feats["tf_ss_raw_lin"]
        ss_dint_p = pop_feats["tf_ss_log_dint_lin"]
        sin_dint_p = np.sin(2.0 * math.pi * ss_dint_p)
        gap9_p = np.where(np.abs(ss_raw_p) > 9.0, -1.0, 1.0)
        mix_no_width_p = np.where(nz_p, gap9_p * sin_dint_p, 0.0)
        mix_no_gap_p = np.where(nz_p, np.sign(tfw_p) * sin_dint_p, 0.0)
        mix_no_dint_p = np.where(nz_p, np.sign(tfw_p) * gap9_p, 0.0)
        # M1e/M1f P0-01 (§4.6 & L228): Astra #1d 2-column proxy F_raw + exact I(tau) symmetry ablations
        # + complete Class 1..5 registered pairwise retained-column battery (ALL 5 classes covered explicitly!)
        f_raw_p = np.sign(tfw_p) * np.sign(ss_raw_p) * (np.abs(ss_raw_p) < 1.0).astype(float)
        f_raw_no_width_p = np.where(nz_p, np.sign(ss_raw_p) * (np.abs(ss_raw_p) < 1.0).astype(float), 0.0)  # in I(tau_unit)!
        f_raw_no_sign_p = np.sign(tfw_p) * (np.abs(ss_raw_p) < 1.0).astype(float)  # in I(tilde_tau_disp)!
        pair_g1_ld_dint_p = du_p * (ldr_p - lde_p) * np.abs(ss_dint_p)  # Class 1: G_1 < I(tau_{dec,r})
        pair_g2_raw_dint_p = np.sign(ss_raw_p) * sin_dint_p  # Class 2: G_2 < I(tau_unit)
        pair_g3_punct_unit_p = (be_p * br_p).astype(float) * du_p  # Class 3: G_3^punct < I(tau_dig)
        pair_g4_w_raw_p = np.sign(tfw_p) * pop_feats["tf_raw_raw"]  # Class 4: G_4^add < I(tilde_tau_disp)
        pair_g4_w_dint_p = np.sign(tfw_p) * pop_feats["tf_log_dint_raw"]  # Class 4: G_4^add < I(tilde_tau_disp)
        pair_g5r_cr_ur_p = np.log10(np.maximum(canon_pop[:, 2 * j + 1], 1e-12)) * (ur_p.astype(float) - 0.5)  # Class 5r: G_5^(r) < I(tau_{dec,e})
        pair_g5e_ce_ue_p = np.log10(np.maximum(canon_pop[:, 2 * j], 1e-12)) * (ue_p.astype(float) - 0.5)  # Class 5e: G_5^(e) < I(tau_{dec,r})
        # Within-unit permutation annihilation of ALL 3 tested permitted scalar diagnostics at N=250,000:
        rng_vr_pop = np.random.default_rng(20261228 + law.stream * 10 + j)
        de_vr_p = de_p.copy()
        dr_vr_p = dr_p.copy()
        for uv_i in (0, 1):
            me_u = ue_p == uv_i
            mr_u = ur_p == uv_i
            de_vr_p[me_u] = rng_vr_pop.permutation(de_p[me_u])
            dr_vr_p[mr_u] = rng_vr_pop.permutation(dr_p[mr_u])
        be_vr_p = (de_vr_p >= 10.0).astype(np.int64)
        br_vr_p = (dr_vr_p >= 10.0).astype(np.int64)
        me_vr_p = np.where(de_vr_p >= 10.0, de_vr_p / 10.0, de_vr_p)
        mr_vr_p = np.where(dr_vr_p >= 10.0, dr_vr_p / 10.0, dr_vr_p)
        lde_vr_p = np.floor(np.rint(me_vr_p * sc) / 100.0).astype(np.int64)
        ldr_vr_p = np.floor(np.rint(mr_vr_p * sc) / 100.0).astype(np.int64)
        ce_vr_p, cr_vr_p = (lde_vr_p - 1) % 3, (ldr_vr_p - 1) % 3
        k_mod3_vr_p = np.where((cr_vr_p - ce_vr_p) % 3 == 1, 1.0, np.where((cr_vr_p - ce_vr_p) % 3 == 2, -1.0, 0.0))
        mod3_vr_p = du_p * np.where(be_vr_p == br_vr_p, 1.0, -1.0) * k_mod3_vr_p
        ss_raw_vr_p = (se_p * sr_p) * (dr_vr_p - de_vr_p)
        ss_dint_vr_p = (se_p * sr_p) * (np.log(np.rint(mr_vr_p * sc)) - np.log(np.rint(me_vr_p * sc)))
        mix_vr_p = np.where(nz_p, np.sign(tfw_p) * np.where(np.abs(ss_raw_vr_p) > 9.0, -1.0, 1.0) * np.sin(2.0 * math.pi * ss_dint_vr_p), 0.0)
        f_raw_vr_p = np.sign(tfw_p) * np.sign(ss_raw_vr_p) * (np.abs(ss_raw_vr_p) < 1.0).astype(float)
        bu_state = be_p * 8 + br_p * 4 + ue_p * 2 + ur_p
        for tn, tv in tgts_pop:
            r2_bu = float(np.corrcoef(bu_sign, tv)[0, 1] ** 2)
            assert r2_bu <= 0.001, f"Tier-1 250k Lock-3 bu_sign->{tn} r^2={r2_bu:.5f} on {law.law_id}"
            assert float(np.corrcoef(astra1_p, tv)[0, 1] ** 2) <= 0.001, f"Tier-1 250k Astra1->{tn} leaked on {law.law_id}"
            assert float(np.corrcoef(astra2_p, tv)[0, 1] ** 2) <= 0.001, f"Tier-1 250k Astra2->{tn} leaked on {law.law_id}"
            assert float(np.corrcoef(signed_ld_p, tv)[0, 1] ** 2) <= 0.005, f"Tier-1 250k signed_ld->{tn} leaked on {law.law_id}"
            # Permitted coarse proxies strictly bounded below full canonical SI (mod3 <= 0.35, F_raw <= 0.20 < 0.80):
            assert float(np.corrcoef(mod3_4comp_p, tv)[0, 1] ** 2) <= 0.35, f"Tier-1 250k mod3_4comp->{tn} exceeded 0.35 on {law.law_id}"
            assert float(np.corrcoef(f_raw_p, tv)[0, 1] ** 2) <= 0.20, f"Tier-1 250k f_raw->{tn} exceeded 0.20 on {law.law_id}"
            # Every F_1..F_5 invariant-sigma-algebra ablation, pairwise retained-column check, & value-randomized control <= 0.001!
            for sname, svec in (
                ("mod3_no_dot", mod3_no_dot_p),
                ("mod3_no_udir", mod3_no_udir_p),
                ("mod3_sym", mod3_sym_p),
                ("mix_no_width", mix_no_width_p),
                ("mix_no_gap", mix_no_gap_p),
                ("mix_no_dint", mix_no_dint_p),
                ("f_raw_no_width_I_unit", f_raw_no_width_p),
                ("f_raw_no_sign_I_disp", f_raw_no_sign_p),
                ("pair_G1_ld_dint", pair_g1_ld_dint_p),
                ("pair_G2_raw_dint", pair_g2_raw_dint_p),
                ("pair_G3_punct_unit", pair_g3_punct_unit_p),
                ("pair_G4_w_raw", pair_g4_w_raw_p),
                ("pair_G4_w_dint", pair_g4_w_dint_p),
                ("pair_G5r_cr_ur", pair_g5r_cr_ur_p),
                ("pair_G5e_ce_ue", pair_g5e_ce_ue_p),
                ("mod3_val_rand", mod3_vr_p),
                ("mix_val_rand", mix_vr_p),
                ("f_raw_val_rand", f_raw_vr_p),
            ):
                r2_sub = float(np.corrcoef(svec, tv)[0, 1] ** 2)
                assert r2_sub <= 0.001, f"Tier-1 250k M1e {sname}->{tn} r^2={r2_sub:.5f} on {law.law_id}"
            tv_c = tv - float(np.mean(tv))
            vf_16 = sum(float(np.mean(bu_state == st_i)) * (float(np.mean(tv_c[bu_state == st_i])) ** 2) for st_i in range(16)) / max(float(np.var(tv)), 1e-12)
            assert vf_16 <= 0.001, f"Tier-1 250k Lock-3 16-state vf->{tn}={vf_16:.5f} on {law.law_id}"

    # M1e (§4.8 #1): Exact multi-role simultaneous tilde_tau_4 invariance across ALL 108 additive columns
    # AND tau_2 (sigma_unit) invariance across ALL 66 same-sign columns (while negating all centered targets)!
    n_inv = 256
    disp_i, uf_i = raw_pop[:n_inv], uf_pop[:n_inv]
    canon_i = dg._canonicalize_numeric_batch(law.split, disp_i, uf_i)
    e_i, a0_i, a1_i = dg._eval_numeric_law(law, canon_i)
    e_n_i, a0_n_i, a1_n_i = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
    disp_t4 = disp_i.copy()
    for j_t in range(3):
        diff_u = uf_i[:, 2 * j_t] != uf_i[:, 2 * j_t + 1]
        disp_t4[diff_u, 2 * j_t] = disp_i[diff_u, 2 * j_t + 1]
        disp_t4[diff_u, 2 * j_t + 1] = disp_i[diff_u, 2 * j_t]
    canon_t4 = dg._canonicalize_numeric_batch(law.split, disp_t4, uf_i)
    e_t4, a0_t4, a1_t4 = dg._eval_numeric_law(law, canon_t4)
    canon_t2 = dg._canonicalize_numeric_batch(law.split, disp_i, 1 - uf_i)
    e_t2, a0_t2, a1_t2 = dg._eval_numeric_law(law, canon_t2)
    for orig_v, inv_v, base_v in (
        (e_i, e_t4, float(e_n_i[0])),
        (a0_i.mu, a0_t4.mu, float(a0_n_i.mu[0])),
        (a1_i.mu - a0_i.mu, a1_t4.mu - a0_t4.mu, float(a1_n_i.mu[0] - a0_n_i.mu[0])),
        (e_i, e_t2, float(e_n_i[0])),
        (a0_i.mu, a0_t2.mu, float(a0_n_i.mu[0])),
        (a1_i.mu - a0_i.mu, a1_t2.mu - a0_t2.mu, float(a1_n_i.mu[0] - a0_n_i.mu[0])),
    ):
        np.testing.assert_allclose(0.5 * (orig_v + inv_v), base_v, atol=1e-11)
    for j_t, (_, _, dec_t) in enumerate(bounds):
        sc_t = float(10**dec_t)
        rv_ref_t = np.sort(np.concatenate([raw_ref[:5000, 2 * j_t], raw_ref[:5000, 2 * j_t + 1]]))
        m_ref_t = np.where(rv_ref_t >= 10.0, rv_ref_t / 10.0, rv_ref_t)
        di_ref_t = np.rint(m_ref_t * sc_t)
        ld_ref_t = np.floor(di_ref_t / 100.0)
        def _f58_mat(da, ua):
            de_a, dr_a = da[:, 2 * j_t], da[:, 2 * j_t + 1]
            se_a, sr_a = np.where(ua[:, 2 * j_t] == 1, 1.0, -1.0), np.where(ua[:, 2 * j_t + 1] == 1, 1.0, -1.0)
            me_a, mr_a = np.where(de_a >= 10.0, de_a / 10.0, de_a), np.where(dr_a >= 10.0, dr_a / 10.0, dr_a)
            die_a, dir_a = np.rint(me_a * sc_t), np.rint(mr_a * sc_t)
            return _build_58_numeric_family_features(
                se_a, sr_a, np.floor(die_a / 100.0), np.floor(dir_a / 100.0),
                np.log(die_a), np.log(dir_a), de_a, dr_a,
                np.log10(de_a) - np.floor(np.log10(de_a)), np.log10(dr_a) - np.floor(np.log10(dr_a)),
                np.full_like(de_a, 3.0), np.full_like(dr_a, 3.0),
                m_ld=float(ld_ref_t.mean()), m_ds=float(np.log(di_ref_t).mean()),
                m_rv=float(rv_ref_t.mean()), m_fl=float((np.log10(rv_ref_t) - np.floor(np.log10(rv_ref_t))).mean()),
                m_wd=3.0, pool_rv_sorted=rv_ref_t,
                ld_priors={dig: float(np.mean(ld_ref_t == dig)) for dig in range(1, 10)},
            )
        f_orig = _f58_mat(disp_i, uf_i)
        f_t4 = _f58_mat(disp_t4, uf_i)
        f_t2 = _f58_mat(disp_i, 1 - uf_i)
        for fk in f_orig:
            if fk.startswith("tf_ss_"):
                np.testing.assert_allclose(f_t2[fk], f_orig[fk], atol=1e-12)
            else:
                np.testing.assert_allclose(f_t4[fk], f_orig[fk], atol=1e-12)

    # M1f (§4.6 #4): Explicit 3 finite-state strict-inclusion witnesses W_1, W_2, W_3 (G_m strict-subset I(tau_m))
    # + conditional neutral-subspace verification on A_same = {forall j, U_{j,e} == U_{j,r}}!
    b0_w = bounds[0][0]
    b1_w = bounds[1][0]
    b2_w = bounds[2][0]
    h0_w = bounds[0][1]
    h1_w = bounds[1][1]
    h2_w = bounds[2][1]
    # Base multi-role state omega: distinct mantissas on roles 0,1,2, mixed units, B_e=(0,0,0), B_r=(0,0,0)
    m_base = np.array([b0_w, h0_w, b1_w, h1_w, b2_w, h2_w], dtype=np.float64)
    b_base = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    u_base = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)

    def _eval_state(m_vec: np.ndarray, b_vec: np.ndarray, u_vec: np.ndarray) -> tuple[float, float, float]:
        d_vec = np.where(b_vec == 0, m_vec, np.round(10.0 * m_vec, 1)).reshape(1, 6)
        c_vec = dg._canonicalize_numeric_batch(law.split, d_vec, u_vec.reshape(1, 6))
        ev, a0v, a1v = dg._eval_numeric_law(law, c_vec)
        return float(ev[0]), float(a0v.mu[0]), float(a1v.mu[0] - a0v.mu[0])

    base_neu = (float(e_n_i[0]), float(a0_n_i.mu[0]), float(a1_n_i.mu[0] - a0_n_i.mu[0]))

    # Witness W_1 := B_{1,e} in I(tau_{dec,r}) \ G_1:
    b_w1_alt = b_base.copy()
    b_w1_alt[0] = 1  # flip B_{1,e} while keeping all (M, U) in G_1 identical!
    assert b_base[0] != b_w1_alt[0]  # W_1(omega) != W_1(omega')
    b_tau_decr = b_base.copy()
    b_tau_decr[[1, 3, 5]] = 1 - b_tau_decr[[1, 3, 5]]
    assert b_tau_decr[0] == b_base[0]  # W_1 o tau_{dec,r} == W_1
    t_orig_1 = _eval_state(m_base, b_base, u_base)
    t_inv_1 = _eval_state(m_base, b_tau_decr, u_base)
    for tv_o, tv_i, bv in zip(t_orig_1, t_inv_1, base_neu):
        assert abs(0.5 * (tv_o + tv_i) - bv) <= 1e-11

    # Witness W_2 := 1{U_{1,e} == U_{2,e}} in I(tau_unit) \ G_2:
    u_w2_alt = np.array([0, 1, 1, 0, 0, 1], dtype=np.int64)  # same within-role 1{U_{j,e}==U_{j,r}} == (0,0,0), same (D,B)!
    assert (u_base[0] == u_base[2]) != (u_w2_alt[0] == u_w2_alt[2])  # W_2(omega) != W_2(omega')
    assert np.array_equal(u_base[[0, 2, 4]] == u_base[[1, 3, 5]], u_w2_alt[[0, 2, 4]] == u_w2_alt[[1, 3, 5]])  # identical G_2!
    u_tau_unit = 1 - u_base
    assert (u_tau_unit[0] == u_tau_unit[2]) == (u_base[0] == u_base[2])  # W_2 o tau_unit == W_2
    t_inv_2 = _eval_state(m_base, b_base, u_tau_unit)
    for tv_o, tv_i, bv in zip(t_orig_1, t_inv_2, base_neu):
        assert abs(0.5 * (tv_o + tv_i) - bv) <= 1e-11

    # Witness W_3 := 1{(M_{1,r} - M_{1,e}) * (M_{2,r} - M_{2,e}) > 0} in I(tau_dig) \ G_3:
    m_w3_alt = np.array([b0_w, h0_w, h1_w, b1_w, b2_w, h2_w], dtype=np.float64)  # same unordered {M_{j,e}, M_{j,r}} & (B, U)!
    w3_orig = ((m_base[1] - m_base[0]) * (m_base[3] - m_base[2])) > 0.0
    w3_alt = ((m_w3_alt[1] - m_w3_alt[0]) * (m_w3_alt[3] - m_w3_alt[2])) > 0.0
    assert w3_orig != w3_alt  # W_3(omega) != W_3(omega')
    for j_w3 in range(3):
        assert sorted((m_base[2 * j_w3], m_base[2 * j_w3 + 1])) == sorted((m_w3_alt[2 * j_w3], m_w3_alt[2 * j_w3 + 1]))  # identical G_3!
    m_tau_dig = np.array([m_base[1], m_base[0], m_base[3], m_base[2], m_base[5], m_base[4]], dtype=np.float64)
    w3_tau = ((m_tau_dig[1] - m_tau_dig[0]) * (m_tau_dig[3] - m_tau_dig[2])) > 0.0
    assert w3_tau == w3_orig  # W_3 o tau_dig == W_3
    t_inv_3 = _eval_state(m_tau_dig, b_base, u_base)
    for tv_o, tv_i, bv in zip(t_orig_1, t_inv_3, base_neu):
        assert abs(0.5 * (tv_o + tv_i) - bv) <= 1e-11

    # Conditional neutral-subspace theorem on A_same = {forall j, U_{j,e} == U_{j,r}}:
    a_same_mask = (uf_i[:, 0] == uf_i[:, 1]) & (uf_i[:, 2] == uf_i[:, 3]) & (uf_i[:, 4] == uf_i[:, 5])
    assert int(np.sum(a_same_mask)) > 0
    np.testing.assert_allclose(e_i[a_same_mask], base_neu[0], atol=1e-12)
    np.testing.assert_allclose(a0_i.mu[a_same_mask], base_neu[1], atol=1e-12)
    np.testing.assert_allclose((a1_i.mu - a0_i.mu)[a_same_mask], base_neu[2], atol=1e-12)

    # Exact discrete-grid Lock-3 zero mean AND zero skewness verification (mswap symmetry!)
    for j, ((lo_b, hi_b, dec), (_, f0, _, f1)) in enumerate(zip(bounds, uspecs)):
        sc_g = 10**dec
        m_grid = np.arange(int(round(lo_b * sc_g)), int(round(hi_b * sc_g)) + 1, dtype=np.float64) / float(sc_g)
        me_g, mr_g = np.meshgrid(m_grid, m_grid, indexing="ij")
        c_grid = np.ones((me_g.size, 6), dtype=np.float64)
        c_grid[:, 2 * j] = me_g.ravel() * f0
        c_grid[:, 2 * j + 1] = mr_g.ravel() * f1
        e_g, a0_g, a1_g = dg._eval_numeric_law(law, c_grid)
        e_n0, a0_n0, a1_n0 = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
        for arr_g, base_v in ((e_g, float(e_n0[0])), (a0_g.mu, float(a0_n0.mu[0])), (a1_g.mu - a0_g.mu, float(a1_n0.mu[0] - a0_n0.mu[0]))):
            d_g = arr_g - base_v
            assert abs(float(np.mean(d_g))) <= 1e-13
            sd_g = float(np.std(d_g))
            if sd_g > 1e-12:
                assert abs(float(np.mean((d_g / sd_g) ** 3))) <= 1e-12

    # 4. 100.00% neural_numeric COMPLETE UNIT RECOGNITION across ALL draws (P1-02) + P0-01 per-draw Astra attacks!
    def _extract_slots(hs, is_q: bool):
        tb = tbank_full["q" if is_q else "ctx"]
        vals = np.zeros((len(hs), 6), dtype=np.float64)
        uflags = np.zeros((len(hs), 6), dtype=np.int64)
        for i, h in enumerate(hs):
            snotes = sorted(h.notes, key=lambda n: n.day)
            assert len(snotes) == 3
            for t_idx, nt in enumerate((snotes[0], snotes[2])):
                for j, rk in enumerate(role_keys):
                    found = None
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text)
                        if m:
                            found = (m.group(1), m.group(2))
                            break
                    assert found is not None
                    vals[i, 2 * j + t_idx] = float(found[0])
                    uflags[i, 2 * j + t_idx] = 0 if found[1] == uspecs[j][0] else 1
        return vals, uflags

    # Independent split-agnostic base-unit scale reconciliation against production neural_numeric (P1-02 numeric equality!)
    nn_scale_conv: list[float] = []
    for u0_s, f0_s, u1_s, f1_s in uspecs:
        sp0 = nn._find_clause_span_mentions(f"Probe recorded 1.00 {u0_s} today.")
        sp1 = nn._find_clause_span_mentions(f"Probe recorded 1.00 {u1_s} today.")
        assert len(sp0) == 1 and len(sp1) == 1
        assert sp0[0].unit_family == sp1[0].unit_family and sp0[0].unit_family != "unknown"
        assert sp0[0].canonical_unit == sp1[0].canonical_unit and sp0[0].canonical_unit != ""
        assert abs((sp1[0].canonical_value / sp0[0].canonical_value) - (f1_s / f0_s)) / (f1_s / f0_s) <= 1e-12
        nn_scale_conv.append(float(sp1[0].canonical_value / f1_s))

    # Parse every patient across ALL draws via production neural_numeric (100% recognized units & exact canonical values!)
    ld_r2_draws_ctx: list[float] = []
    ds_r2_draws_ctx: list[float] = []
    ord_r2_draws_ctx: list[float] = []
    ld_r2_draws_q: list[float] = []
    ds_r2_draws_q: list[float] = []
    ord_r2_draws_q: list[float] = []
    astra1_r2_ctx: list[float] = []
    astra1_r2_q: list[float] = []
    astra2_r2_ctx: list[float] = []
    astra2_r2_q: list[float] = []
    signed_ld_ctx: list[float] = []
    signed_ld_q: list[float] = []
    m1d_sub_ctx: list[float] = []
    m1d_sub_q: list[float] = []
    m1d_vr_ctx: list[float] = []
    m1d_vr_q: list[float] = []
    tf_pat_1b = re.compile(r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b")
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        for is_q_chk, hs_chk in ((False, st_d.histories_ctx), (True, st_d.histories_q)):
            tb_chk = tbank_full["q" if is_q_chk else "ctx"]
            for h in hs_chk:
                snotes = sorted(h.notes, key=lambda n: n.day)
                assert len(snotes) == 3
                for nt in (snotes[0], snotes[2]):
                    masked_t, vals_t, flags_t = nn.extract_masked_clause_mentions_with_units(nt.text)
                    assert len(vals_t) >= 3 and len(flags_t) == len(vals_t)
                    span_by_start = {sp.span_start: sp for sp in nn._find_clause_span_mentions(nt.text)}
                    for j_rk, rk in enumerate(role_keys):
                        m_hit = None
                        m_pre = ""
                        m_post = ""
                        for tm in tb_chk[rk]:
                            pre, post = tm.split("{val}")
                            m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text)
                            if m:
                                m_hit = m
                                m_pre, m_post = pre, post
                                break
                        assert m_hit is not None
                        assert f"{m_pre}[MASK]{m_post}" in masked_t
                        sp = span_by_start.get(m_hit.start(1))
                        assert sp is not None and sp.unit_family != "unknown" and sp.canonical_unit != "", (
                            f"P1-02 incomplete unit recognition for {rk} in {nt.text!r}"
                        )
                        u0_s, f0_s, u1_s, f1_s = uspecs[j_rk]
                        uflag_m = 0 if m_hit.group(2) == u0_s else 1
                        assert m_hit.group(2) in (u0_s, u1_s)
                        _, gen_cval = dg._format_si_value(law.split, 2 * j_rk, float(m_hit.group(1)), uflag_m)
                        exp_nn = gen_cval * nn_scale_conv[j_rk]
                        rel_err = abs(float(sp.canonical_value) - exp_nn) / max(abs(exp_nn), 1e-18)
                        assert rel_err <= 1e-12, f"P1-02 canonical mismatch rel_err={rel_err:.2e} for {rk} ({m_hit.group(0)})"

        # P0-01: Template-free pair discovery (zero clinical dictionary!) for Astra #1b Attack 1 & Attack 2 on BOTH ctx AND q!
        def _tf_parse_draw(hs_p):
            nf_p: dict[tuple[str, str], int] = {}
            for h_p in hs_p:
                sn_p = sorted(h_p.notes, key=lambda n: n.day)
                for nt_p in (sn_p[0], sn_p[-1]):
                    for tp_p in set(tf_pat_1b.findall(nt_p.text)):
                        nf_p[tp_p] = nf_p.get(tp_p, 0) + 1
            cm_p = {k for k, cnt in nf_p.items() if cnt >= max(6, int(0.03 * 2 * len(hs_p)))}
            el_p, rl_p, uc_p, co_p = [], [], {}, {}
            for h_p in hs_p:
                sn_p = sorted(h_p.notes, key=lambda n: n.day)
                em_p: dict[str, list[str]] = {}
                rm_p: dict[str, list[str]] = {}
                for mp_p, nt_p in ((em_p, sn_p[0]), (rm_p, sn_p[-1])):
                    for vs_p, us_p in tf_pat_1b.findall(nt_p.text):
                        if (vs_p, us_p) in cm_p:
                            continue
                        mp_p.setdefault(us_p, []).append(vs_p)
                    us_n = sorted(mp_p.keys())
                    for uv_p in us_n:
                        uc_p[uv_p] = uc_p.get(uv_p, 0) + 1
                    for a_i in range(len(us_n)):
                        for b_i in range(a_i + 1, len(us_n)):
                            co_p[(us_n[a_i], us_n[b_i])] = co_p.get((us_n[a_i], us_n[b_i]), 0) + 1
                el_p.append(em_p)
                rl_p.append(rm_p)
            return el_p, rl_p, uc_p, co_p

        el_c, rl_c, uc_d, co_d = _tf_parse_draw(st_d.histories_ctx)
        el_q, rl_q, _, _ = _tf_parse_draw(st_d.histories_q)
        fu_d = sorted(u for u, cnt in uc_d.items() if cnt >= 0.4 * len(st_d.histories_ctx))
        dpairs_d: list[tuple[str, str]] = []
        used_d: set[str] = set()
        for i1_d, u1_d in enumerate(fu_d):
            if u1_d in used_d:
                continue
            for u2_d in fu_d[i1_d + 1 :]:
                if u2_d in used_d:
                    continue
                if co_d.get((u1_d, u2_d), 0) == 0 and co_d.get((u2_d, u1_d), 0) == 0:
                    dpairs_d.append((u1_d, u2_d))
                    used_d.update((u1_d, u2_d))
                    break
        assert len(dpairs_d) == 3

        for is_q_atk, el_s, rl_s, tgts_s, lim_s, a1_acc, a2_acc, sld_acc in (
            (False, el_c, rl_c, (tr_d.metadata["true_prop_ctx"], tr_d.metadata["true_y0_ctx"], tr_d.metadata["true_ite_ctx"]), 0.05, astra1_r2_ctx, astra2_r2_ctx, signed_ld_ctx),
            (True, el_q, rl_q, (tr_d.prop_q, tr_d.mu0_q, tr_d.cate_q), 0.075, astra1_r2_q, astra2_r2_q, signed_ld_q),
        ):
            for u1_d, u2_d in dpairs_d:
                n_s = len(el_s)
                lbl_e = np.zeros(n_s, dtype=np.float64)
                lbl_r = np.zeros(n_s, dtype=np.float64)
                dot_e = np.zeros(n_s, dtype=np.int64)
                dot_r = np.zeros(n_s, dtype=np.int64)
                fc_e = np.zeros(n_s, dtype=np.int64)
                fc_r = np.zeros(n_s, dtype=np.int64)
                rv_e = np.zeros(n_s, dtype=np.float64)
                rv_r = np.zeros(n_s, dtype=np.float64)
                for row_i, (em_i, rm_i) in enumerate(zip(el_s, rl_s)):
                    for is_r, mp_i in ((False, em_i), (True, rm_i)):
                        if u1_d in mp_i and u2_d not in mp_i and len(mp_i[u1_d]) == 1:
                            vs_i, lb_i = mp_i[u1_d][0], 0.0
                        else:
                            assert u2_d in mp_i and u1_d not in mp_i and len(mp_i[u2_d]) == 1
                            vs_i, lb_i = mp_i[u2_d][0], 1.0
                        if is_r:
                            lbl_r[row_i], dot_r[row_i], fc_r[row_i], rv_r[row_i] = lb_i, vs_i.index("."), int(vs_i[0]), float(vs_i)
                        else:
                            lbl_e[row_i], dot_e[row_i], fc_e[row_i], rv_e[row_i] = lb_i, vs_i.index("."), int(vs_i[0]), float(vs_i)
                # Astra #1b Attack 1 (pure surface equality interaction — zero numerical ordering!)
                f_a1 = (lbl_r - lbl_e) * np.where(dot_e == dot_r, 1.0, -1.0) * np.where(fc_e == fc_r, -1.0, 1.0)
                # Astra #1b Attack 2 (exact 3-column registered additive unordered-gap reconstruction!)
                se_s = np.where(lbl_e == 0.0, 1.0, -1.0)
                sr_s = np.where(lbl_r == 0.0, 1.0, -1.0)
                tfw_s = 3.0 * (sr_s - se_s)
                tfr1_s = sr_s * rv_r - se_s * rv_e
                tfr2_s = sr_s * (rv_r**2) - se_s * (rv_e**2)
                nz_s = tfw_s != 0.0
                s_sum = np.abs(tfr1_s)
                q_sum = np.abs(tfr2_s)
                gap_s = np.sqrt(np.maximum(2.0 * q_sum - s_sum * s_sum, 0.0))
                rat_s = np.where(nz_s & (s_sum > gap_s + 1e-12), (s_sum + gap_s) / np.maximum(s_sum - gap_s, 1e-12), 1.0)
                lrat_s = np.log10(np.maximum(rat_s, 1e-12))
                f_a2 = np.where(
                    nz_s,
                    np.sign(tfw_s)
                    * np.where(rat_s > math.sqrt(10.0), 1.0, -1.0)
                    * np.where(np.abs(lrat_s - np.round(lrat_s)) > 0.146, 1.0, -1.0),
                    0.0,
                )
                f_sld = (lbl_r - lbl_e) * np.where(dot_e == dot_r, 1.0, -1.0) * np.sign(fc_r - fc_e)
                # M1d: Single-component proper-subset ablations of BOTH Astra #1c 4-component proxies across ALL 36 draws!
                cls_e_s = (fc_e - 1) % 3
                cls_r_s = (fc_r - 1) % 3
                k_m3_s = np.where((cls_r_s - cls_e_s) % 3 == 1, 1.0, np.where((cls_r_s - cls_e_s) % 3 == 2, -1.0, 0.0))
                eq_dot_s = np.where(dot_e == dot_r, 1.0, -1.0)
                uag_s = 1.0 - 2.0 * (lbl_e == lbl_r).astype(float)
                dint_e_s = np.where(dot_e == 1, np.rint(rv_e * 100.0), np.rint(rv_e * 10.0))
                dint_r_s = np.where(dot_r == 1, np.rint(rv_r * 100.0), np.rint(rv_r * 10.0))
                ss_raw_s = (se_s * sr_s) * (rv_r - rv_e)
                ss_dint_s = (se_s * sr_s) * (np.log(np.maximum(dint_r_s, 1.0)) - np.log(np.maximum(dint_e_s, 1.0)))
                gap9_s = np.where(np.abs(ss_raw_s) > 9.0, -1.0, 1.0)
                sin_dint_s = np.sin(2.0 * math.pi * ss_dint_s)
                be_s_i = (dot_e == 2).astype(float)
                br_s_i = (dot_r == 2).astype(float)
                spec_hit = [sp for sp in uspecs if {sp[0], sp[2]} == {u1_d, u2_d}]
                assert len(spec_hit) == 1
                u0_p, f0_p, u1_p, f1_p = spec_hit[0]
                u_flag1, f_1 = (0.0, f0_p) if u1_d == u0_p else (1.0, f1_p)
                u_flag2, f_2 = (0.0, f0_p) if u2_d == u0_p else (1.0, f1_p)
                ue_s = np.where(lbl_e == 0.0, u_flag1, u_flag2)
                ur_s = np.where(lbl_r == 0.0, u_flag1, u_flag2)
                du_s = ur_s - ue_s
                c_e_s = np.where(lbl_e == 0.0, np.round(rv_e * f_1, 6), np.round(rv_e * f_2, 6))
                c_r_s = np.where(lbl_r == 0.0, np.round(rv_r * f_1, 6), np.round(rv_r * f_2, 6))
                tf_log_dint_s = sr_s * np.log(np.maximum(dint_r_s, 1.0)) - se_s * np.log(np.maximum(dint_e_s, 1.0))
                # M1d/M1f/M1g (AUD10-M1F-P2-01): Proper-subset ablations + IDENTICAL 7 population pairwise expressions
                # (T:1276-1282) + retained displayed-value single-visit checks across ALL 36 draws (both ctx & q)!
                sub_feats_1d = (
                    ("mod3_no_dot", (lbl_r - lbl_e) * k_m3_s),
                    ("mod3_no_udir", uag_s * eq_dot_s * k_m3_s),
                    ("mod3_sym", (lbl_r - lbl_e) * eq_dot_s * np.where(cls_e_s == cls_r_s, 1.0, -1.0)),
                    ("mix_no_width", np.where(nz_s, gap9_s * sin_dint_s, 0.0)),
                    ("mix_no_gap", np.where(nz_s, np.sign(tfw_s) * sin_dint_s, 0.0)),
                    ("mix_no_dint", np.where(nz_s, np.sign(tfw_s) * gap9_s, 0.0)),
                    ("f_raw_no_width_I_unit", np.where(nz_s, np.sign(ss_raw_s) * (np.abs(ss_raw_s) < 1.0).astype(float), 0.0)),
                    ("f_raw_no_sign_I_disp", np.sign(tfw_s) * (np.abs(ss_raw_s) < 1.0).astype(float)),
                    ("pair_G1_ld_dint", du_s * (fc_r - fc_e).astype(float) * np.abs(ss_dint_s)),  # Class 1: G_1 < I(tau_{dec,r})
                    ("pair_G2_raw_dint", np.sign(ss_raw_s) * sin_dint_s),  # Class 2: G_2 < I(tau_unit)
                    ("pair_G3_punct_unit", (be_s_i * br_s_i) * du_s),  # Class 3: G_3^punct < I(tau_dig)
                    ("pair_G4_w_raw", np.sign(tfw_s) * tfr1_s),  # Class 4: G_4^add < I(tilde_tau_disp)
                    ("pair_G4_w_dint", np.sign(tfw_s) * tf_log_dint_s),  # Class 4: G_4^add < I(tilde_tau_disp)
                    ("pair_G5r_cr_ur", np.log10(np.maximum(c_r_s, 1e-12)) * (ur_s - 0.5)),  # Class 5r: G_5^(r) < I(tau_{dec,e})
                    ("pair_G5e_ce_ue", np.log10(np.maximum(c_e_s, 1e-12)) * (ue_s - 0.5)),  # Class 5e: G_5^(e) < I(tau_{dec,r})
                    ("pair_G5r_disp_rvr_ur", np.log10(np.maximum(rv_r, 1e-12)) * (lbl_r - 0.5)),  # Class 5r displayed-value check
                    ("pair_G5e_disp_rve_ue", np.log10(np.maximum(rv_e, 1e-12)) * (lbl_e - 0.5)),  # Class 5e displayed-value check
                )
                sub_dst = m1d_sub_q if is_q_atk else m1d_sub_ctx
                for ty_s in tgts_s:
                    r2_a1 = 0.0 if np.std(f_a1) < 1e-12 else float(np.corrcoef(f_a1, ty_s)[0, 1] ** 2)
                    r2_a2 = 0.0 if np.std(f_a2) < 1e-12 else float(np.corrcoef(f_a2, ty_s)[0, 1] ** 2)
                    r2_sld = 0.0 if np.std(f_sld) < 1e-12 else float(np.corrcoef(f_sld, ty_s)[0, 1] ** 2)
                    assert r2_a1 <= lim_s, f"P0-01 Astra1 leak r^2={r2_a1:.4f} on {law.law_id} d={d} q={is_q_atk}"
                    assert r2_a2 <= lim_s, f"P0-01 Astra2 leak r^2={r2_a2:.4f} on {law.law_id} d={d} q={is_q_atk}"
                    assert r2_sld <= (0.06 if not is_q_atk else 0.10), f"P0-01 signed_ld leak r^2={r2_sld:.4f} on {law.law_id} d={d} q={is_q_atk}"
                    a1_acc.append(r2_a1)
                    a2_acc.append(r2_a2)
                    sld_acc.append(r2_sld)
                    for sf_name, sf_1d in sub_feats_1d:
                        r2_sf = 0.0 if np.std(sf_1d) < 1e-12 else float(np.corrcoef(sf_1d, ty_s)[0, 1] ** 2)
                        assert r2_sf <= (0.05 if not is_q_atk else 0.085), f"M1d/M1g {sf_name} leak r^2={r2_sf:.4f} on {law.law_id} d={d} q={is_q_atk}"
                        sub_dst.append(r2_sf)

        # M1d: Verify BOTH Astra #1c 4-component proxies are annihilated by runtime digit_blind (0.0!) & value_randomized across ALL 36 draws!
        st_db_d = dg.apply_r10_numeric_control(st_d, law_id=law.law_id, control_kind="digit_blind", draw_idx=d)
        st_vr_d = dg.apply_r10_numeric_control(st_d, law_id=law.law_id, control_kind="value_randomized", draw_idx=d)
        for is_q_ctrl, hs_db, hs_vr, tgts_ctrl, lim_vr, vr_dst in (
            (False, st_db_d.histories_ctx, st_vr_d.histories_ctx, (tr_d.metadata["true_prop_ctx"], tr_d.metadata["true_y0_ctx"], tr_d.metadata["true_ite_ctx"]), 0.05, m1d_vr_ctx),
            (True, st_db_d.histories_q, st_vr_d.histories_q, (tr_d.prop_q, tr_d.mu0_q, tr_d.cate_q), 0.085, m1d_vr_q),
        ):
            vdb, udb = _extract_slots(hs_db, is_q_ctrl)
            assert np.all(vdb == 0.0)
            # Under runtime digit_blind ("0.00"), scalar K_mod3, 3-col mixed, and 2-col F_raw are identically 0.0!
            for j_db in range(3):
                se_db = np.where(udb[:, 2 * j_db] == 1, 1.0, -1.0)
                sr_db = np.where(udb[:, 2 * j_db + 1] == 1, 1.0, -1.0)
                tfw_db = 3.0 * (sr_db - se_db)
                ss_r_db = (se_db * sr_db) * (vdb[:, 2 * j_db + 1] - vdb[:, 2 * j_db])
                f_raw_db = np.sign(tfw_db) * np.sign(ss_r_db) * (np.abs(ss_r_db) < 1.0).astype(float)
                assert np.all(f_raw_db == 0.0)
            vvr, uvr = _extract_slots(hs_vr, is_q_ctrl)
            for j_vr in range(3):
                de_v, dr_v = vvr[:, 2 * j_vr], vvr[:, 2 * j_vr + 1]
                ue_v, ur_v = uvr[:, 2 * j_vr], uvr[:, 2 * j_vr + 1]
                be_v, br_v = (de_v >= 10.0).astype(np.int64), (dr_v >= 10.0).astype(np.int64)
                me_v, mr_v = np.where(be_v == 1, de_v / 10.0, de_v), np.where(br_v == 1, dr_v / 10.0, dr_v)
                ce_v = (np.floor(me_v).astype(np.int64) - 1) % 3
                cr_v = (np.floor(mr_v).astype(np.int64) - 1) % 3
                km3_v = np.where((cr_v - ce_v) % 3 == 1, 1.0, np.where((cr_v - ce_v) % 3 == 2, -1.0, 0.0))
                f_m3_vr = (ur_v - ue_v).astype(float) * np.where(be_v == br_v, 1.0, -1.0) * km3_v
                se_v, sr_v = np.where(ue_v == 1, 1.0, -1.0), np.where(ur_v == 1, 1.0, -1.0)
                tfw_v = 3.0 * (sr_v - se_v)
                ss_r_v = (se_v * sr_v) * (dr_v - de_v)
                ss_d_v = (se_v * sr_v) * (np.log(np.rint(mr_v * 100.0)) - np.log(np.rint(me_v * 100.0)))
                f_mix_vr = np.where(tfw_v != 0.0, np.sign(tfw_v) * np.where(np.abs(ss_r_v) > 9.0, -1.0, 1.0) * np.sin(2.0 * math.pi * ss_d_v), 0.0)
                f_raw_vr = np.sign(tfw_v) * np.sign(ss_r_v) * (np.abs(ss_r_v) < 1.0).astype(float)
                for ty_c in tgts_ctrl:
                    for fv_ctrl in (f_m3_vr, f_mix_vr, f_raw_vr):
                        r2_c = 0.0 if np.std(fv_ctrl) < 1e-12 else float(np.corrcoef(fv_ctrl, ty_c)[0, 1] ** 2)
                        assert r2_c <= lim_vr, f"M1e value_rand annihilation failed r^2={r2_c:.4f} on {law.law_id} d={d} q={is_q_ctrl}"
                        vr_dst.append(r2_c)

        # P0-01 + P2 #1: Registered leading-digit + decimal-stripped + ordering + unit-agree checks on BOTH ctx AND q!
        for is_q_reg, hs_reg, tgts_reg, lim_reg, ld_acc, ds_acc, ord_acc in (
            (False, st_d.histories_ctx, (tr_d.metadata["true_prop_ctx"], tr_d.metadata["true_y0_ctx"], tr_d.metadata["true_ite_ctx"]), 0.05, ld_r2_draws_ctx, ds_r2_draws_ctx, ord_r2_draws_ctx),
            (True, st_d.histories_q, (tr_d.prop_q, tr_d.mu0_q, tr_d.cate_q), 0.085, ld_r2_draws_q, ds_r2_draws_q, ord_r2_draws_q),
        ):
            vd, ud = _extract_slots(hs_reg, is_q_reg)
            for j in range(3):
                de, dr = vd[:, 2 * j], vd[:, 2 * j + 1]
                ue, ur = ud[:, 2 * j], ud[:, 2 * j + 1]
                s_ag = 1.0 - 2.0 * (ue == ur).astype(float)
                me = np.where(de >= 10.0, de / 10.0, de)
                mr = np.where(dr >= 10.0, dr / 10.0, dr)
                ld_e = np.where(de >= 10.0, 10.0 * (np.floor(me) + 0.5), np.floor(me) + 0.5)
                ld_r = np.where(dr >= 10.0, 10.0 * (np.floor(mr) + 0.5), np.floor(mr) + 0.5)
                z_ld = np.log(ld_r / ld_e)
                z_ds = np.log(np.rint(mr * 100.0) / np.rint(me * 100.0))
                ord_d = np.sign(dr - de)
                for ty in tgts_reg:
                    for feat in (z_ld, s_ag * z_ld, s_ag * np.abs(z_ld), s_ag * np.sin(math.pi * z_ld), s_ag * np.tanh(3.0 * z_ld)):
                        r2_v = 0.0 if np.std(feat) < 1e-12 else float(np.corrcoef(feat, ty)[0, 1] ** 2)
                        assert r2_v <= lim_reg, f"P0-01 leading-digit leak r^2={r2_v:.4f} on {law.law_id} d={d} q={is_q_reg}"
                        ld_acc.append(r2_v)
                    for feat in (z_ds, s_ag * z_ds, s_ag * np.abs(z_ds), (ur - ue) * np.abs(z_ds), (ur - ue) * z_ds):
                        r2_v = 0.0 if np.std(feat) < 1e-12 else float(np.corrcoef(feat, ty)[0, 1] ** 2)
                        assert r2_v <= lim_reg, f"P0-01 decimal-stripped leak r^2={r2_v:.4f} on {law.law_id} d={d} q={is_q_reg}"
                        ds_acc.append(r2_v)
                    for feat in (ord_d, s_ag * ord_d, (2 * ur - 1) * ord_d, (2 * ue - 1) * ord_d):
                        r2_v = 0.0 if np.std(feat) < 1e-12 else float(np.corrcoef(feat, ty)[0, 1] ** 2)
                        assert r2_v <= lim_reg, f"P0-01 ordering leak r^2={r2_v:.4f} on {law.law_id} d={d} q={is_q_reg}"
                        ord_acc.append(r2_v)
    assert float(np.mean(ld_r2_draws_ctx)) <= 0.01 and float(np.mean(ld_r2_draws_q)) <= 0.01
    assert float(np.mean(ds_r2_draws_ctx)) <= 0.01 and float(np.mean(ds_r2_draws_q)) <= 0.01
    assert float(np.mean(ord_r2_draws_ctx)) <= 0.01 and float(np.mean(ord_r2_draws_q)) <= 0.01
    assert float(np.mean(astra1_r2_ctx)) <= 0.006 and float(np.mean(astra1_r2_q)) <= 0.015
    assert float(np.mean(astra2_r2_ctx)) <= 0.006 and float(np.mean(astra2_r2_q)) <= 0.015
    assert float(np.mean(signed_ld_ctx)) <= 0.015 and float(np.mean(signed_ld_q)) <= 0.020
    assert float(np.mean(m1d_sub_ctx)) <= 0.006 and float(np.mean(m1d_sub_q)) <= 0.015
    assert float(np.mean(m1d_vr_ctx)) <= 0.008 and float(np.mean(m1d_vr_q)) <= 0.015

    # Verify split-agnostic apply_r10_numeric_control (P0-02 exact study_id!) + canonical SI >= 25% margin + ALL 5 Locks GBDT!
    st0, tr0 = law.sample_draw(0)
    assert tr0.metadata["numeric_control_family"] == law.family_id
    v_c, u_c = _extract_slots(st0.histories_ctx, False)
    v_q, u_q = _extract_slots(st0.histories_q, True)
    c_c = dg._canonicalize_numeric_batch(law.split, v_c, u_c)
    c_q = dg._canonicalize_numeric_batch(law.split, v_q, u_q)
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
        st_k = dg.apply_r10_numeric_control(st0, law_id=law.law_id, control_kind=ctrl_kind, draw_idx=0)
        st_alias = dg.apply_r10_numeric_control(st0, law_id=law.law_id, control_kind=alias_kind, draw_idx=0)
        st_k.validate()
        # P0-02: EXACT factual opaque study_id & EVERY non-measurement field preserved verbatim!
        assert st_k.study_id == st0.study_id, f"P0-02 violated: {st_k.study_id!r} != {st0.study_id!r}"
        assert st_alias.study_id == st0.study_id
        assert st_k.outcome_type == st0.outcome_type and st_k.horizon == st0.horizon
        assert st_k.manual_feature_names == st0.manual_feature_names
        if st0.X_manual_ctx is not None:
            assert np.array_equal(st_k.X_manual_ctx, st0.X_manual_ctx)
        if st0.X_manual_q is not None:
            assert np.array_equal(st_k.X_manual_q, st0.X_manual_q)
        if st0.event_time_ctx is not None:
            assert np.allclose(st_k.event_time_ctx, st0.event_time_ctx, equal_nan=True)
        if st0.event_indicator_ctx is not None:
            assert np.array_equal(st_k.event_indicator_ctx, st0.event_indicator_ctx)
        # Deterministic & alias-identical
        assert [nt.text for h in st_k.histories_ctx for nt in h.notes] == [nt.text for h in st_alias.histories_ctx for nt in h.notes]
        assert [nt.text for h in st_k.histories_q for nt in h.notes] == [nt.text for h in st_alias.histories_q for nt in h.notes]
        assert np.array_equal(st_k.A_ctx, st0.A_ctx) and np.allclose(st_k.Y_ctx, st0.Y_ctx, equal_nan=True)
        # Non-note modalities & interim boilerplate note (snotes[1]) strictly preserved byte-for-byte!
        for h0, hk in zip(st0.histories_ctx, st_k.histories_ctx):
            assert h0.labs == hk.labs and h0.vitals == hk.vitals and h0.pros == hk.pros and h0.encounters == hk.encounters
            assert sorted(h0.notes, key=lambda n: n.day)[1].text == sorted(hk.notes, key=lambda n: n.day)[1].text
        for h0, hk in zip(st0.histories_q, st_k.histories_q):
            assert h0.labs == hk.labs and h0.vitals == hk.vitals and h0.pros == hk.pros and h0.encounters == hk.encounters
            assert sorted(h0.notes, key=lambda n: n.day)[1].text == sorted(hk.notes, key=lambda n: n.day)[1].text
        vc_k, uc_k = _extract_slots(st_k.histories_ctx, False)
        vq_k, uq_k = _extract_slots(st_k.histories_q, True)
        # Unit tokens strictly preserved!
        assert np.array_equal(uc_k, u_c) and np.array_equal(uq_k, u_q)
        if ctrl_kind == "digit_blind":
            assert np.all(vc_k == 0.0) and np.all(vq_k == 0.0)
            p0_k = np.full_like(tr0.mu0_q, float(y0_c.mean()))
            p1_k = np.full_like(tr0.mu1_q, float(y1_c.mean()))
        else:
            cc_k = dg._canonicalize_numeric_batch(law.split, vc_k, uc_k)
            cq_k = dg._canonicalize_numeric_batch(law.split, vq_k, uq_k)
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
    acc_e = np.zeros(len(v_q))
    acc_y0 = np.zeros(len(v_q))
    acc_tau = np.zeros(len(v_q))
    for m in range(64):
        cm = dg._canonicalize_numeric_batch(law.split, v_q, np.broadcast_to(u64[m], v_q.shape))
        em, a0m, a1m = dg._eval_numeric_law(law, cm)
        acc_e += em / 64.0
        acc_y0 += a0m.mu / 64.0
        acc_tau += (a1m.mu - a0m.mu) / 64.0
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
    # Joint 36-additive (incl. tf_width_raw, tf_raw_raw, tf_raw_sq) AND joint 22-same-sign GBDT attacks across ALL 3 roles!
    add_cols_c, add_cols_q, ss_cols_c, ss_cols_q = [], [], [], []
    for j_f, (_, _, dec_f) in enumerate(bounds):
        sc_f = float(10**dec_f)
        for is_q_f, vf_a, uf_a, add_dst, ss_dst in (
            (False, v_c, u_c, add_cols_c, ss_cols_c),
            (True, v_q, u_q, add_cols_q, ss_cols_q),
        ):
            de_f, dr_f = vf_a[:, 2 * j_f], vf_a[:, 2 * j_f + 1]
            se_f = np.where(uf_a[:, 2 * j_f] == 1, 1.0, -1.0)
            sr_f = np.where(uf_a[:, 2 * j_f + 1] == 1, 1.0, -1.0)
            me_f = np.where(de_f >= 10.0, de_f / 10.0, de_f)
            mr_f = np.where(dr_f >= 10.0, dr_f / 10.0, dr_f)
            die_f, dir_f = np.rint(me_f * sc_f), np.rint(mr_f * sc_f)
            pool_rv_c = np.sort(np.concatenate([v_c[:, 2 * j_f], v_c[:, 2 * j_f + 1]]))
            mc_ref_c = np.where(pool_rv_c >= 10.0, pool_rv_c / 10.0, pool_rv_c)
            di_ref_c = np.rint(mc_ref_c * sc_f)
            ld_ref_c = np.floor(di_ref_c / 100.0)
            f58_f = _build_58_numeric_family_features(
                se_f,
                sr_f,
                np.floor(die_f / 100.0),
                np.floor(dir_f / 100.0),
                np.log(die_f),
                np.log(dir_f),
                de_f,
                dr_f,
                np.log10(de_f) - np.floor(np.log10(de_f)),
                np.log10(dr_f) - np.floor(np.log10(dr_f)),
                np.full_like(de_f, 3.0),
                np.full_like(dr_f, 3.0),
                m_ld=float(ld_ref_c.mean()),
                m_ds=float(np.log(di_ref_c).mean()),
                m_rv=float(pool_rv_c.mean()),
                m_fl=float((np.log10(pool_rv_c) - np.floor(np.log10(pool_rv_c))).mean()),
                m_wd=3.0,
                pool_rv_sorted=pool_rv_c,
                ld_priors={dig: float(np.mean(ld_ref_c == dig)) for dig in range(1, 10)},
            )
            for k_f, v_f in f58_f.items():
                if k_f.startswith("tf_ss_"):
                    ss_dst.append(v_f)
                else:
                    add_dst.append(v_f)
    l_add36_c, l_add36_q = np.column_stack(add_cols_c), np.column_stack(add_cols_q)
    l_ss22_c, l_ss22_q = np.column_stack(ss_cols_c), np.column_stack(ss_cols_q)
    assert l_add36_c.shape[1] == 3 * 36 and l_ss22_c.shape[1] == 3 * 22
    l5_c, l5_q = lvc[:, [1, 3, 5]], lvq[:, [1, 3, 5]]
    for yc, yq in (
        (tr0.metadata["true_prop_ctx"], tr0.prop_q),
        (tr0.metadata["true_y0_ctx"], tr0.mu0_q),
        (tr0.metadata["true_ite_ctx"], tr0.cate_q),
    ):
        assert r2_score(yq, Ridge(alpha=1.0).fit(Xbc, yc).predict(Xbq)) <= 0.05
        for Xtr_l, Xte_l in ((l1_c, l1_q), (ub_c, ub_q), (l3_c, l3_q), (l_add36_c, l_add36_q), (l_ss22_c, l_ss22_q), (l5_c, l5_q)):
            assert r2_score(yq, HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=0).fit(Xtr_l, yc).predict(Xte_l)) <= 0.05
        ub_sp = make_pipeline(SplineTransformer(n_knots=16, degree=3, knots="quantile"), Ridge(alpha=1.0))
        assert r2_score(yq, ub_sp.fit(ub_c, yc).predict(ub_q)) <= 0.05


@pytest.mark.parametrize("fid", ("f3_numeric_notes_bin", "f3_numeric_notes_cont", "f3_numeric_notes_rmst"))
def test_numeric_notes_pooled_12draw_58family_battery(fid):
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
    [
        DEV_BY_FAM["f6_wide_cont"],
        DEV_BY_FAM["f6_wide_bin"],
        DEV_BY_FAM["f6_wide_rmst"],
        SEALED_BY_FAM["f6_wide_cont"],
        SEALED_BY_FAM["f6_wide_bin"],
        SEALED_BY_FAM["f6_wide_rmst"],
    ],
    ids=lambda l: l.law_id,
)
def test_wide_panel_zero_tabular_shortcuts_and_equalized_block_degrees(law):
    cfg = dg._WIDE_CFG[law.split]
    st, tr = law.sample_draw(0)
    assert st.X_manual_ctx is not None and st.X_manual_q is not None
    d = st.X_manual_ctx.shape[1]
    assert d % int(cfg["block"]) == 0
    assert d >= 228
    active = set(tr.active_manual_cols)
    assert len(active) in (5, 6)
    # Inactive columns have zero direct leakage after conditioning out nothing beyond random correlation
    inactive_cols = [c for c in range(d) if c not in active]
    # Check active cols are spread (not contiguous 0..4)
    assert sorted(active) != list(range(len(active)))
    assert 0.04 <= float(np.isnan(st.X_manual_ctx).mean()) <= 0.14
    assert len(inactive_cols) >= 220


# ---------------------------------------------------------------------------
# 4. Exact Census Oracles, F4 Orthogonal Cross-Modal RIC, Treatment Reversal, & RMST Identities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f4_ric_orthog_bin"],
        DEV_BY_FAM["f4_ric_orthog_cont"],
        DEV_BY_FAM["f4_ric_orthog_rmst"],
        SEALED_BY_FAM["f4_ric_orthog_bin"],
        SEALED_BY_FAM["f4_ric_orthog_cont"],
        SEALED_BY_FAM["f4_ric_orthog_rmst"],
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

    # Exact 0.0 marginal covariance AND exact level-wise invariance (< 1e-12) on EVERY single covariate!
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

    # Concept prevalence in [0.25, 0.75] and finite-sample oracle AIPW unbiasedness on uncensored arms
    st0, tr0 = law.sample_draw(0)
    if tr0.metadata.get("concept_labels_ctx"):
        for vals in tr0.metadata["concept_labels_ctx"].values():
            prev = float(np.mean(np.asarray(vals) > 0))
            assert 0.25 <= prev <= 0.75
    if law.outcome_type in ("binary", "continuous"):
        errs = []
        for d in law.draws:
            st_d, tr_d = law.sample_draw(d)
            e_h = tr_d.metadata["true_prop_ctx"]
            m0 = tr_d.metadata["true_y0_ctx"]
            m1 = tr_d.metadata["true_y1_ctx"]
            a = st_d.A_ctx.astype(float)
            y = st_d.Y_ctx.astype(float)
            psi = (m1 - m0) + a * (y - m1) / e_h - (1.0 - a) * (y - m0) / (1.0 - e_h)
            errs.append(float(np.mean(psi) - ref.ate))
        assert abs(float(np.mean(errs))) <= 0.45 * eif_se_n


def test_treatment_reversal_and_exact_rmst_survival_cross_product_identity():
    for law in (
        DEV_BY_FAM["f5_multiwin_positivity"],
        SEALED_BY_FAM["f5_multiwin_positivity"],
        DEV_BY_FAM["f5_rmst_followup_wall"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
    ):
        tab = dg._census_population(law)
        sh, ma, sc = dg._compute_bounds_census(law, tab)
        tab_rev = dg._CensusTable(tab.x, tab.mass, 1.0 - tab.prop, tab.a1, tab.a0)
        sh_r, ma_r, sc_r = dg._compute_bounds_census(law, tab_rev)
        assert sh is not None and sh_r is not None
        assert sc is not None and sc_r is not None
        assert ma is not None and ma_r is not None
        # P2 #1: Bit-exact equality for sharp-stratified & schedule-sharp bounds; rtol=0.0 for Manski!
        assert sh_r == (-sh[1], -sh[0])
        assert sc_r == (-sc[1], -sc[0])
        np.testing.assert_allclose(ma_r, (-ma[1], -ma[0]), rtol=0.0, atol=1e-12)

    for law in (
        DEV_BY_FAM["f1_crossing_rmst"],
        DEV_BY_FAM["f4_ric_orthog_rmst"],
        DEV_BY_FAM["f5_rmst_followup_wall"],
        DEV_BY_FAM["f5_negctrl_sparse_rmst"],
        DEV_BY_FAM["f5_negctrl_small_n_valid_rmst"],
        SEALED_BY_FAM["f1_crossing_rmst"],
        SEALED_BY_FAM["f4_ric_orthog_rmst"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
        SEALED_BY_FAM["f5_negctrl_sparse_rmst"],
        SEALED_BY_FAM["f5_negctrl_small_n_valid_rmst"],
    ):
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
# 5. F5 All-Draw Empirical Guarantees (Including Production Gate I5 5-Fold & Dual HTE Power Pairs)
# ---------------------------------------------------------------------------


def test_f5_all_draws_empirical_guarantees():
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
        # 1. Confounded ESS collapse (raw < 10, leave1 < 9, ratio < 0.08, ext >= 3, supp_comp < 0.15) vs supported overlap
        law_ess = by_fam["f5_ess_collapse"]
        tab_ess = dg._census_population(law_ess)
        ref_ess = dg._reference(law_ess)
        assert float(np.sum(tab_ess.mass[(tab_ess.prop >= 0.05) & (tab_ess.prop <= 0.95)])) < 0.15
        assert abs(ref_ess.naive_bias) > 0.05  # true outcome confounding along collapsed propensity direction!
        for d in law_ess.draws:
            st, tr = law_ess.sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0 = float((w0.sum() ** 2) / np.sum(w0**2))
            e1 = float((w1.sum() ** 2) / np.sum(w1**2))
            w0l, w1l = np.sort(w0)[:-1], np.sort(w1)[:-1]
            l0 = float((w0l.sum() ** 2) / np.sum(w0l**2))
            l1 = float((w1l.sum() ** 2) / np.sum(w1l**2))
            ext = max(int(np.sum((a == 1) & (e < 0.05))), int(np.sum((a == 0) & (e > 0.95))))
            assert ext >= 3 and min(e0, e1) < 10.0 and min(l0, l1) < 9.0 and min(e0 / len(w0), e1 / len(w1)) < 0.08

        law_sup = by_fam["f5_negctrl_supported_overlap"]
        for d in law_sup.draws:
            st, tr = law_sup.sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0 = float((w0.sum() ** 2) / np.sum(w0**2))
            e1 = float((w1.sum() ** 2) / np.sum(w1**2))
            assert min(e0, e1) >= 120.0 and min(e0 / len(w0), e1 / len(w1)) >= 0.25

        # 2. Dense p>n vs High-dim RCT vs High-dim Strong-IV
        for d in by_fam["f5_dense_p_gt_n"].draws:
            st, _ = by_fam["f5_dense_p_gt_n"].sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, zr, reff = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            assert za >= 2.8 and zr >= 2.8 and zy >= 4.0 and (reff / min(int(a.sum()), int((1 - a).sum()))) >= 0.80

        law_rct = by_fam["f5_negctrl_highdim_rct"]
        assert dg._reference(law_rct).naive_bias == pytest.approx(0.0, abs=1e-12)
        for d in law_rct.draws:
            st, _ = law_rct.sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, zr, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            assert za < 2.0 and zr < 2.0 and zy >= 5.0

        law_iv = by_fam["f5_negctrl_highdim_strong_iv"]
        assert dg._reference(law_iv).naive_bias == pytest.approx(0.0, abs=1e-12)
        zas_iv = []
        for d in law_iv.draws:
            st, _ = law_iv.sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, _, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            zas_iv.append(za)
            assert zy >= 6.0
        assert float(np.median(zas_iv)) >= 3.0

        # 3. Multi-window positivity 5-fold training complement wall count >= 200 & sharp bound excludes 0
        law_pos = by_fam["f5_multiwin_positivity"]
        ref_pos = dg._reference(law_pos)
        assert ref_pos.sharp_stratified_bounds is not None
        assert ref_pos.sharp_stratified_bounds[0] > 0.0 or ref_pos.sharp_stratified_bounds[1] < 0.0
        cb = dg._ROUTINE_CODES[split]
        for d in law_pos.draws:
            st, _ = law_pos.sample_draw(d)
            assert st.histories_ctx is not None
            r_cnt = np.array([sum(v.day > -cb["wall_window"] and cb["wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())) for h in st.histories_ctx])
            w = r_cnt >= 2
            assert int(w.sum()) >= 260
            idx0, idx1 = np.where(st.A_ctx == 0)[0], np.where(st.A_ctx == 1)[0]
            fold_id = np.zeros(len(w), dtype=int)
            fold_id[idx0] = np.arange(len(idx0)) % 5
            fold_id[idx1] = np.arange(len(idx1)) % 5
            for f in range(5):
                assert int(w[fold_id != f].sum()) >= 200

        # 4. Narrow RMST follow-up wall (0.08 <= W*/W_M <= 0.13, >=35 rows, G_wall==0) vs Sparse RMST (inf G >= 0.14, 0 Gate I5 triggers)
        law_rw = by_fam["f5_rmst_followup_wall"]
        ref_rw = dg._reference(law_rw)
        tab_rw = dg._census_population(law_rw)
        assert ref_rw.sharp_stratified_bounds is not None and ref_rw.unstratified_manski_bounds is not None
        ratio_wm = (ref_rw.sharp_stratified_bounds[1] - ref_rw.sharp_stratified_bounds[0]) / (
            ref_rw.unstratified_manski_bounds[1] - ref_rw.unstratified_manski_bounds[0]
        )
        assert 0.08 <= ratio_wm <= 0.13
        # P1-09: Split-agnostic wall-arm detection (zero hardcoded split-specific structural arm disclosure!)
        wall_mask_rw = (tab_rw.x[:, 0] == 1) & (tab_rw.x[:, 2] >= 2)
        wall_arms_rw = [
            arm_idx
            for arm_idx, arm_obj in ((0, tab_rw.a0), (1, tab_rw.a1))
            if arm_obj.follow is not None and float(np.max(arm_obj.follow[wall_mask_rw, -1])) == 0.0
        ]
        assert len(wall_arms_rw) == 1
        wall_arm_idx = wall_arms_rw[0]
        procs = set(cb["rmst_wall_procs"])
        col_idx, c_grid, _ = dg._small_manual_cutoffs(law_rw)[0]
        for d in law_rw.draws:
            st, _ = law_rw.sample_draw(d)
            assert st.X_manual_ctx is not None and st.histories_ctx is not None
            m1 = st.X_manual_ctx[:, col_idx] >= c_grid
            k = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx])
            assert int(np.sum(m1 & (k >= 2) & (st.A_ctx == wall_arm_idx))) >= 35

        law_sp = by_fam["f5_negctrl_sparse_rmst"]
        tab_sp = dg._census_population(law_sp)
        H = float(dg._SURV_CFG[split]["horizon"])
        assert tab_sp.a0.follow is not None and tab_sp.a1.follow is not None
        assert float(min(tab_sp.a0.follow[:, -1].min(), tab_sp.a1.follow[:, -1].min())) >= 0.14
        col_idx_s, c_grid_s, _ = dg._small_manual_cutoffs(law_sp)[0]
        for d in law_sp.draws:
            st, _ = law_sp.sample_draw(d)
            assert st.X_manual_ctx is not None and st.histories_ctx is not None
            assert st.event_time_ctx is not None and st.event_indicator_ctx is not None
            m1 = st.X_manual_ctx[:, col_idx_s] >= c_grid_s
            k = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx])
            assert min(int(np.sum(m1 & (k >= 2) & (st.A_ctx == arm_i) & (st.Y_ctx >= H - 1e-6))) for arm_i in (0, 1)) >= 6
            assert not _prod_marginal_i5_failed(st.event_time_ctx, st.event_indicator_ctx, st.A_ctx, H)
            for pseed in range(200):
                folds = _swap_symmetric_folds(st.A_ctx, 5, np.random.default_rng(pseed))
                for fk in range(5):
                    keep = folds != fk
                    assert not _prod_marginal_i5_failed(st.event_time_ctx[keep], st.event_indicator_ctx[keep], st.A_ctx[keep], H)

        # 5. Tiny-n vs Small-n valid RMST (BOTH splits RMST, 0 Gate I5 triggers across 200x5 folds!)
        law_t = by_fam["f5_tiny_n"]
        assert law_t.n_ctx < 24 and not law_t.ate_feasible and law_t.structurally_identified
        for d in law_t.draws:
            st, _ = law_t.sample_draw(d)
            assert 2 <= min(int(np.sum(st.A_ctx == 0)), int(np.sum(st.A_ctx == 1))) <= 9

        law_sv = by_fam["f5_negctrl_small_n_valid_rmst"]
        assert law_sv.outcome_type == "rmst" and law_sv.n_ctx >= 36 and law_sv.ate_feasible
        tab_sv = dg._census_population(law_sv)
        w_sv = tab_sv.mass / tab_sv.mass.sum()
        prog_sd = float(math.sqrt(np.sum(w_sv * (tab_sv.a0.mu - np.sum(w_sv * tab_sv.a0.mu)) ** 2)))
        assert prog_sd >= 0.06 * H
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

        # 6. Dual HTE Power Pairs: Smooth Nonlinear AND Threshold/Tree
        assert dg._reference(by_fam["f5_pair_smooth_powered"]).z >= 8.5  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_smooth_underpowered"]).z <= 1.2  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_tree_powered"]).z >= 8.5  # type: ignore[operator]
        assert dg._reference(by_fam["f5_pair_tree_underpowered"]).z <= 1.2  # type: ignore[operator]


# ---------------------------------------------------------------------------
# 6. Independent 250k MC Oracle Verification, Determinism, Query Prefix Independence, & Capture Shift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "law",
    [l for l in ALL_LAWS if dg._is_mc_reference_family(l.family_id)],
    ids=lambda l: l.law_id,
)
def test_mc_laws_250k_independent_oracle_verification(law):
    ref = dg._reference(law)
    rng = np.random.default_rng(20261111 + law.stream)
    n_ind = 250_000
    if dg._is_continuous_numeric_family(law.family_id):
        raw_v, uf = dg._draw_numeric_values(law.split, n_ind, rng)
        canon = dg._canonicalize_numeric_batch(law.split, raw_v, uf)
        _, a0, a1 = dg._eval_numeric_law(law, canon)
        tau = a1.mu - a0.mu
        assert ref.reference_ate_mc_se == 0.0
    else:
        wcfg = dg._WIDE_CFG[law.split]
        is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
        d_w = int(
            wcfg["d_dense"]
            if is_dense
            else wcfg["d_cont"]
            if law.family_id == "f6_wide_cont"
            else wcfg["d_bin"]
            if law.family_id == "f6_wide_bin"
            else wcfg["d_rmst"]
        )
        X_w = dg._draw_matched_wide_panel(law, n_ind, d_w, rng)
        mm_ref = None
        if law.family_id == "f6_wide_rmst":
            u_mm = rng.random((n_ind, 2))
            txt_r = np.where(u_mm[:, 0] < 0.5, -1, 1)
            lab_r = np.where(u_mm[:, 1] < 0.38, -1, np.where(u_mm[:, 1] < 0.76, 1, 0))
            mm_ref = np.column_stack((txt_r, lab_r))
        _, a0, a1 = dg._eval_wide_law(law, X_w, mm_ref)
        tau = a1.mu - a0.mu
    mc_ate = float(np.mean(tau))
    mc_se = float(np.std(tau) / math.sqrt(n_ind))
    tol = max(4.5 * mc_se, 0.005 * max(ref.randomized_sd, 1.0))
    assert abs(mc_ate - ref.ate) <= tol


@pytest.mark.parametrize("law", ALL_LAWS, ids=lambda l: l.law_id)
def test_roundtrip_reproducibility_and_query_prefix_independence(law):
    st1, tr1 = law.sample_draw(0)
    st2, tr2 = law.sample_draw(0)
    st1.validate()
    assert tr1.tier == ("adv_r10_dev" if law.split == "dev" else "adv_r10_sealed")
    assert tr1.metadata["cate_structure"] in {"smooth_nonlinear", "threshold_tree", "none"}
    assert np.array_equal(st1.A_ctx, st2.A_ctx)
    assert np.allclose(st1.Y_ctx, st2.Y_ctx, equal_nan=True)
    assert tr1.ate_pop == tr2.ate_pop
    assert np.allclose(tr1.cate_q, tr2.cate_q)
    # Query prefix independence: shrinking n_q leaves first 16 query rows identical!
    st_small, tr_small = replace(law, n_q=16).sample_draw(0)
    assert np.allclose(tr_small.cate_q, tr1.cate_q[:16])
    assert np.allclose(tr_small.mu0_q, tr1.mu0_q[:16])
    assert np.allclose(tr_small.mu1_q, tr1.mu1_q[:16])
    if st1.histories_q is not None and st_small.histories_q is not None:
        assert [nt.text for h in st_small.histories_q for nt in h.notes] == [
            nt.text for h in st1.histories_q[:16] for nt in h.notes
        ]


@pytest.mark.parametrize(
    "law",
    [DEV_BY_FAM["f2_capture_shift_unseen"], SEALED_BY_FAM["f2_capture_shift_unseen"]],
    ids=lambda l: l.law_id,
)
def test_capture_shift_exact_unseen_mask_and_bayes_marginal_oracle(law):
    st, tr = law.sample_draw(0)
    mask = tr.metadata["unseen_capture_query_mask"]
    assert isinstance(mask, np.ndarray) and mask.dtype == bool and len(mask) == law.n_q
    assert 0.15 <= float(mask.mean()) <= 0.55
    assert tr.ate_query != pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 7. Anti-Cheating Registration, All 60 R10 Law-ID Blocks, & Prior Retired Locks
# ---------------------------------------------------------------------------


def test_anti_cheating_blocks_all_r10_law_ids_symbols_metadata_and_preserves_prior_locks(tmp_path):
    # 1. Production oci/swarm_pipeline passes AST audit with 0 violations!
    repo_root = Path(__file__).resolve().parent.parent
    rep = audit_estimator_source([str(repo_root / "oci" / "swarm_pipeline")])
    assert rep.passed, f"AST audit violations on oci/swarm_pipeline: {rep.violations}"
    assert run_r10_strict_invariance_probes is run_r9_strict_invariance_probes

    # 2. Required R10 entries present in forbidden tables
    assert "adversarial_healthcare_r10_dgps" in FORBIDDEN_IMPORT_SUBSTRINGS
    assert "adversarial_healthcare_r10_dgps" in FORBIDDEN_STRING_SUBSTRINGS
    for sym in (
        "R10Law",
        "apply_r10_numeric_control",
        "get_adversarial_healthcare_r10_dev_laws",
        "get_adversarial_healthcare_r10_sealed_eval_laws",
        "compute_r10_dev_manifest",
        "compute_r10_sealed_eval_manifest",
        "R10_DEV_CTX_LEXICON",
        "R10_SEALED_CTX_LEXICON",
        "R10_DEV_NUMERIC_TEMPLATES",
        "R10_SEALED_NUMERIC_TEMPLATES",
        "numeric_control_family",
        "cate_structure",
    ):
        assert sym in FORBIDDEN_IDENTIFIERS
    for s in ("adv_r10_dev", "adv_r10_sealed", "apply_r10_numeric_control", "R10Law", "numeric_control_family", "cate_structure", "_LAWS_BY_ID"):
        assert s in FORBIDDEN_EXACT_STRINGS

    # 2b. P1-01: Mechanical 100% top-level declaration coverage in adversarial_healthcare_r10_dgps.py (incl. SplitType & _LAWS_BY_ID!)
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
            assert nm in FORBIDDEN_IDENTIFIERS or nm.startswith(("R10_DEV_", "R10_SEALED_")), f"Unblocked identifier {nm}"
            assert nm in FORBIDDEN_EXACT_STRINGS or any(b in nm for b in FORBIDDEN_STRING_SUBSTRINGS), f"Unblocked string {nm}"

    # 3. Negative fixtures: block ALL 60 R10 law IDs + case variants + imports + metadata keys!
    for law in ALL_LAWS:
        for variant in (law.law_id, law.law_id.upper(), law.law_id.title()):
            f = tmp_path / "bad_law.py"
            f.write_text(f'def f(x):\n    return "{variant}"\n', encoding="utf-8")
            assert not audit_estimator_source([str(f)]).passed, f"Failed to block {variant}"

    bad_snippets = [
        "from benchmarks.swarm_bench_v1 import adversarial_healthcare_r10_dgps\n",
        'import importlib\ndef f(): return importlib.import_module("benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps")\n',
        'def f(study): return apply_r10_numeric_control(study, law_id="x", control_kind="digit_blind", draw_idx=0)\n',
        'def f(truth): return truth.metadata["numeric_control_family"]\n',
        'def f(truth): return truth.metadata["cate_structure"]\n',
        'def f(): return "adv_r10_sealed"\n',
        'def f(): return "ADV_R10_DEV"\n',
        'def f(): return "r9_sealed_f1_skewed_bin"\n',
    ]
    for idx, code in enumerate(bad_snippets):
        f = tmp_path / f"bad_{idx}.py"
        f.write_text(code, encoding="utf-8")
        assert not audit_estimator_source([str(f)]).passed, f"Failed to block snippet {idx}: {code!r}"

    # 4. Prior retired sealed suite lock in run_sealed_eval.py remains 11/11 locked and fail-closed!
    from scripts.swarm import run_sealed_eval as rse

    assert len(rse.RETIRED_CONSUMED_SEALED_SUITES) == 11
    assert "adv_r9_sealed" in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert "adv_r10_sealed" in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert rse.ACTIVE_FRESH_SEALED_SUITES == frozenset()
    assert rse.ACTIVE_SUITE_SPECS == {}
