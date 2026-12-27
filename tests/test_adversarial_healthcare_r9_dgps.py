"""Comprehensive M1i unit & anti-shortcut tests for Round 9 Adversarial Healthcare DGPs.

Strictly ZERO causal estimator fits on ``adv_r9_dev``, ``adv_r9_sealed``, or any retired
sealed suite — tests ONLY generator math, exact observable-chart round-trip, oracle truth
(exact census + 250,000-row independent MC), treatment-reversal equivariance, ALL 50
pinned config-aware local nonempty HF tokenizers (isolated, per-word, AND all 10 fillers
in both orders, incl. 3-state c5), ALL R1..R8+Power assertion disjointness, cross-sentence
rendered 4-grams, TinyOncBERT isolated & full-note CTX->Q semantic transfer, exhaustive
encounter / numeric-note (incl. complete 58-family 3-tier population + pooled 12-draw
108-comparison + complete-pair-masked template-free battery, per-patient randomized
date-free chronology, and all-draw fitted controls) / small-manual / wide-panel /
study-dimension anti-shortcut guarantees, all-draw F5 trap & control checks (incl.
production Gate I5 5-fold complements, Strong-IV, and Small-n-valid), missing-arm RMST
schedule-sharp bounds, and complete M1i P0-D02 / P0-D03 / P0-D04 anti-cheating, frozen
V35_BASE@f6421215 Probe-6, & fail-closed active runner/merger enforcement.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r9_dgps as dg
from benchmarks.swarm_bench_v1.anti_cheating import (
    FORBIDDEN_EXACT_STRINGS,
    FORBIDDEN_IDENTIFIERS,
    FORBIDDEN_IMPORT_SUBSTRINGS,
    FORBIDDEN_STRING_SUBSTRINGS,
    audit_estimator_source,
    build_r9_probe6_baseline_record,
    get_frozen_v35_base_probe6_baseline,
    probe_continuous_affine_equivariance,
    probe_high_dim_noise_do_no_harm_multiseed,
    probe_treatment_swap_equivariance,
    run_r9_strict_invariance_probes,
    validate_r9_probe6_baseline_record,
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
from oci.swarm_pipeline.schema import CausalPrediction

DEV_LAWS = dg.get_adversarial_healthcare_r9_dev_laws()
SEALED_LAWS = dg.get_adversarial_healthcare_r9_sealed_eval_laws()
ALL_LAWS = DEV_LAWS + SEALED_LAWS
DEV_BY_FAM = {law.family_id: law for law in DEV_LAWS}
SEALED_BY_FAM = {law.family_id: law for law in SEALED_LAWS}

# Exact pinned inventory of ALL 50 unique (primary_sha, config_sha, supp_sha) local nonempty tokenizer
# configurations across the 35 unique primary tokenizer digests (P0-R03 / P1-C01 / P1-D01).
# ALL 50/50 load via config-aware AutoTokenizer.from_pretrained (ZERO raw Tokenizer.from_file bypasses!).
# Any unexpected addition, removal, config revision, or loader failure fails the tokenizer audit loudly!
_PINNED_LOCAL_TOKENIZER_CONFIGS: dict[tuple[str, str, str], str] = {
    ("0614fe83cada", "ce99033334b5", "none"): "auto",  # models--openai--gpt-oss-120b
    ("06b9509352d2", "507572b48868", "none"): "auto",  # models--ksg-dfci--OncoReasoning-0526
    ("07eced375cec", "none", "none"): "auto",  # models--huawei-noah--TinyBERT_General_4L_312D
    ("0997f410c57a", "c49fd0dc3a8a", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.8-27B-FP8
    ("0fc88ec706f8", "af74b9972d00", "none"): "auto",  # trialchecker
    ("0fc88ec706f8", "b0ffcc0bb1be", "none"): "auto",  # models--ksg-dfci--TrialChecker-0526
    ("0fc88ec706f8", "ed7643816191", "none"): "auto",  # trialchecker
    ("23abe2a8f564", "9c0d1f0d9ac1", "none"): "auto",  # models--lightonai--GTE-ModernColBERT-v1
    ("3154f12784ae", "5e83f204f324", "39843582ec5b"): "auto",  # reranker_round2.model
    ("435667fab0c0", "b36688ed5a68", "none"): "auto",  # auto-tiny-bert-tagger-with-pretraining
    ("4d777ef5bdc1", "f0e6556339be", "none"): "auto",  # models--google--embeddinggemma-biomed
    ("4da01372fe84", "b0ffcc0bb1be", "none"): "auto",  # models--ksg-dfci--BoilerPlateChecker-0526
    ("4da01372fe84", "ed7643816191", "none"): "auto",  # boilerplatechecker
    ("5789a5bd784a", "5957353f2276", "none"): "auto",  # models--ksg-dfci--TrialSpace-1226
    ("5f9e4d4901a9", "289e39e43629", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.5-4B
    ("5f9e4d4901a9", "4431cf3be3cf", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.5-2B
    ("5f9e4d4901a9", "95fd1f3fbf2e", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.6-35B-A3B
    ("5f9e4d4901a9", "95fd1f3fbf2e", "none"): "auto",  # models--Qwen--Qwen3.6-35B-A3B-FP8
    ("5f9e4d4901a9", "ae4f4c26e2b8", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.6-35B-A3B-FP8
    ("6b9e4e7fb171", "e9c39c8eaa20", "none"): "auto",  # models--casperhansen--llama-3.3-70b-instruct-awq
    ("6e046044df8a", "3a72ec74c497", "none"): "auto",  # models--NeuML--pubmedbert-base-embeddings
    ("79489a52be45", "c4292abe69bd", "none"): "auto",  # models--microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
    ("7e226e34bfac", "b40a2e225560", "none"): "auto",  # models--LiquidAI--LFM3-1.7B
    ("7f332727f9a3", "6ff40ef5f720", "none"): "auto",  # models--thinkingmachines--Inkling-2-Mini
    ("83cdf8c3a34f", "76ee50ce0f16", "39843582ec5b"): "auto",  # models--Qwen--Qwen3-Embedding-8B
    ("91d9cf86906f", "626546e7c432", "none"): "auto",  # models--google--gemma-4-E4B-it
    ("9355eae89d40", "310338e61ba3", "none"): "auto",  # tinyoncbert_6l_384d
    ("9fd55248d51d", "e63346cc0052", "none"): "auto",  # models--answerdotai--ModernBERT-base
    ("a39eed58008c", "07fcef06f230", "none"): "auto",  # models--ksg-dfci--MatchEval-1226
    ("a39eed58008c", "a213591dfbd2", "none"): "auto",  # models--LiquidAI--d1-2B
    ("aeb13307a71a", "e171c5722e6e", "39843582ec5b"): "auto",  # models--Qwen--Qwen3-0.6B
    ("b9e87783a977", "56a114b42f20", "39843582ec5b"): "auto",  # trialspace
    ("c0382117ea32", "889dc7103f92", "39843582ec5b"): "auto",  # models--Qwen--Qwen3-0.6B-Base
    ("c4d6854a7437", "ed7643816191", "none"): "auto",  # boilerplatechecker
    ("c4d6854a7437", "fe847890f9e9", "none"): "auto",  # modernbert-boilerplate-checker
    ("c8eab352ec6b", "58a0af81aa9e", "39843582ec5b"): "auto",  # reranker_round2.model
    ("cc8d3a0ce364", "07c06dfe7534", "none"): "auto",  # models--RedHatAI--Gemma-4-26B-A4B-IT-FP8-Dynamic
    ("cc8d3a0ce364", "5437419ca29c", "none"): "auto",  # models--google--gemma-4-31B-it
    ("cc8d3a0ce364", "626546e7c432", "none"): "auto",  # models--RedHatAI--Gemma-4-31B-IT-FP8-Dynamic
    ("cc8d3a0ce364", "dedcf956e5c6", "none"): "auto",  # models--nvidia--diffusiongemma-26B-A4B-it-NVFP4
    ("cd3384627aac", "a52bd7378fe5", "none"): "auto",  # models--ksg-dfci--TrialSpace-0526
    ("d0432ad8b1c2", "0d4bbd84af72", "none"): "auto",  # models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
    ("d0432ad8b1c2", "4dc297016b57", "none"): "auto",  # models--RedHatAI--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8
    ("d0432ad8b1c2", "dc3a0c262227", "none"): "auto",  # models--RedHatAI--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8
    ("d241a60d5e8f", "c60e0b1c7f35", "none"): "auto",  # tag_model
    ("def76fb08697", "fdad45c33efd", "39843582ec5b"): "auto",  # models--Qwen--Qwen3-Embedding-0.6B
    ("df1d8d5ec5d0", "78aa7d93ce6b", "none"): "auto",  # checkpoint-1029
    ("df1d8d5ec5d0", "b64a40c1c702", "none"): "auto",  # models--LiquidAI--LFM2.5-230M
    ("eeaa9875b23b", "none", "none"): "auto",  # models--emilyalsentzer--Bio_ClinicalBERT
    ("fe000e3ed39e", "77e6d30874c1", "7a4bd36a3715"): "auto",  # models--Qwen--Qwen3.5-2B-Base
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    ws = _words(text)
    return {tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))}


def _discover_and_load_all_local_tokenizers() -> list[tuple[tuple[str, str, str], str, str, object]]:
    """Recursively enumerate ALL local model cache roots & nested snapshots pinning all 50 (primary, config, supp)
    tuples and loading strictly via config-aware AutoTokenizer.from_pretrained (P0-R03/P1-C01/P1-D01)."""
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
            raise RuntimeError(f"Config-aware AutoTokenizer load failed for local config {key} from {items}: {last_err}")
    return toks


def _count_toks(entry: tuple[tuple[str, str, str], str, str, object], text: str) -> int:
    _, _, kind, t = entry
    if kind == "fast":
        return int(len(t.encode(text, add_special_tokens=False).ids))  # type: ignore[attr-defined]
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
    """Collect unambiguous polarity words from ALL 9 prior suites: R1..R8 + Power (P0-R04)."""
    from benchmarks.swarm_bench_v1 import (
        adversarial_healthcare_dgps as r1,
        adversarial_healthcare_power_dgps as rp,
        adversarial_healthcare_r2_dgps as r2,
        adversarial_healthcare_r4_dgps as r4,
        adversarial_healthcare_r5_dgps as r5,
        adversarial_healthcare_r6_dgps as r6,
        adversarial_healthcare_r7_dgps as r7,
        adversarial_healthcare_r8_dgps as r8,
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


# ---------------------------------------------------------------------------
# 1. Manifest Integrity, Coverage, Study-Dimension Balance (P1-R02), & Strict Dev/Sealed Disjointness
# ---------------------------------------------------------------------------


def test_manifests_coverage_dimension_balance_and_dev_sealed_disjointness():
    assert len(DEV_LAWS) == 26
    assert len(SEALED_LAWS) == 26
    assert {l.stress_family for l in DEV_LAWS} == {"F1", "F2", "F3", "F4", "F5", "F6"}
    assert {l.stress_family for l in SEALED_LAWS} == {"F1", "F2", "F3", "F4", "F5", "F6"}
    assert {l.outcome_type for l in DEV_LAWS} == {"binary", "continuous", "rmst"}
    assert {l.outcome_type for l in SEALED_LAWS} == {"binary", "continuous", "rmst"}

    # P1-R02: Blinded (split, n_ctx, outcome_type, modality) study-dimension diagnostic!
    # Every non-tiny infeasible law MUST share its exact (n_ctx, outcome_type, modality) with >= 1 feasible law!
    groups: dict[tuple[str, int, str, str], list[dg.R9Law]] = {}
    for l in ALL_LAWS:
        groups.setdefault((l.split, l.n_ctx, l.outcome_type, l.modality), []).append(l)
    for l in ALL_LAWS:
        if not l.ate_feasible and l.family_id != "f5_tiny_n":
            peers = groups[(l.split, l.n_ctx, l.outcome_type, l.modality)]
            assert any(p.ate_feasible for p in peers), (
                f"P1-R02 shortcut: infeasible law {l.law_id} uniquely identified by (n_ctx, outcome, modality)!"
            )

    # Strictly disjoint IDs, streams, roots, survival schedules, wide specs, codebooks, settings, channels!
    assert set(l.law_id for l in DEV_LAWS).isdisjoint(l.law_id for l in SEALED_LAWS)
    assert set(l.stream for l in DEV_LAWS).isdisjoint(l.stream for l in SEALED_LAWS)
    assert len({l.stream for l in ALL_LAWS}) == len(ALL_LAWS)
    assert dg._DEV_ROOT != dg._SEALED_ROOT
    assert dg._SURV_CFG["dev"]["horizon"] != dg._SURV_CFG["sealed_eval"]["horizon"]
    assert dg._SURV_CFG["dev"]["assess"] != dg._SURV_CFG["sealed_eval"]["assess"]
    assert dg._WIDE_CFG["dev"]["d_cont"] != dg._WIDE_CFG["sealed_eval"]["d_cont"]
    assert set(dg._ENCOUNTER_SETTINGS["dev"]).isdisjoint(dg._ENCOUNTER_SETTINGS["sealed_eval"])
    assert set(dg._ROUTINE_CODES["dev"]["icd"]).isdisjoint(dg._ROUTINE_CODES["sealed_eval"]["icd"])
    assert set(dg._ROUTINE_CODES["dev"]["cpt"]).isdisjoint(dg._ROUTINE_CODES["sealed_eval"]["cpt"])
    dev_spec_codes = {
        dg._ROUTINE_CODES["dev"]["rare_dx_a"],
        dg._ROUTINE_CODES["dev"]["rare_proc_b"],
        dg._ROUTINE_CODES["dev"]["wall_dx"],
        *dg._ROUTINE_CODES["dev"]["rmst_wall_procs"],
        dg._ROUTINE_CODES["dev"]["pair_dx_pos"],
        dg._ROUTINE_CODES["dev"]["pair_dx_neg"],
        dg._ROUTINE_CODES["dev"]["pair_proc_pos"],
        dg._ROUTINE_CODES["dev"]["pair_proc_neg"],
    }
    sealed_spec_codes = {
        dg._ROUTINE_CODES["sealed_eval"]["rare_dx_a"],
        dg._ROUTINE_CODES["sealed_eval"]["rare_proc_b"],
        dg._ROUTINE_CODES["sealed_eval"]["wall_dx"],
        *dg._ROUTINE_CODES["sealed_eval"]["rmst_wall_procs"],
        dg._ROUTINE_CODES["sealed_eval"]["pair_dx_pos"],
        dg._ROUTINE_CODES["sealed_eval"]["pair_dx_neg"],
        dg._ROUTINE_CODES["sealed_eval"]["pair_proc_pos"],
        dg._ROUTINE_CODES["sealed_eval"]["pair_proc_neg"],
    }
    assert dev_spec_codes.isdisjoint(sealed_spec_codes)
    assert dev_spec_codes.isdisjoint(dg._ROUTINE_CODES["dev"]["icd"] + dg._ROUTINE_CODES["dev"]["cpt"])
    assert sealed_spec_codes.isdisjoint(dg._ROUTINE_CODES["sealed_eval"]["icd"] + dg._ROUTINE_CODES["sealed_eval"]["cpt"])

    # Manifest determinism & exact SHA-256 verification
    for fn, tier, draws in (
        (dg.compute_r9_dev_manifest, "adv_r9_dev", tuple(range(4))),
        (dg.compute_r9_sealed_eval_manifest, "adv_r9_sealed", tuple(range(8))),
    ):
        m = fn()
        assert m == fn()
        digest = m.pop("manifest_sha256")
        wire = json.dumps(m, sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert digest == hashlib.sha256(wire.encode("utf-8")).hexdigest()
        assert m["tier"] == tier
        assert m["draws"] == draws

    for bad in (-1, 4, 8, True, False, np.bool_(True), 1.5, "0", None):
        with pytest.raises(ValueError):
            DEV_LAWS[0].sample_draw(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. All-35-Local-Tokenizer Parity (P0-R03), R1..R8+Power Disjointness & Cross-Sentence 4-Grams (P0-R04), TinyOncBERT Full-Note Transfer
# ---------------------------------------------------------------------------


def test_all_50_local_tokenizer_configs_parity_all_fillers_prior_disjoint_and_cross_sentence_fourgrams():
    sites = {
        "dev_ctx": dg.R9_DEV_CTX_LEXICON,
        "dev_q": dg.R9_DEV_Q_LEXICON,
        "sealed_ctx": dg.R9_SEALED_CTX_LEXICON,
        "sealed_q": dg.R9_SEALED_Q_LEXICON,
    }
    toks = _discover_and_load_all_local_tokenizers()
    discovered_map = {key: kind for key, _, kind, _ in toks}
    # P0-R03 / P1-C01 / P1-D01: Exact pinned 50 (primary, config, supp) config-aware AutoTokenizer configurations across 35 primaries!
    assert len({k[0] for k in discovered_map}) == 35
    assert len(discovered_map) == 50
    assert all(v == "auto" for v in discovered_map.values())
    assert discovered_map == _PINNED_LOCAL_TOKENIZER_CONFIGS, (
        f"Local tokenizer config inventory drift! extra={set(discovered_map) - set(_PINNED_LOCAL_TOKENIZER_CONFIGS)}, "
        f"missing={set(_PINNED_LOCAL_TOKENIZER_CONFIGS) - set(discovered_map)}"
    )

    # (a) Exact surface + 35-tokenizer parity on EVERY slot (incl. 3-state c5!) + ALL 10 fillers in BOTH orders!
    for sname, lex in sites.items():
        fillers = lex["filler"]
        assert len(fillers) == 10
        for cname, slots in lex["concept_slots"].items():
            assert len(slots) == 6, f"{sname}.{cname} expected 6 slots (4 shared + 2 local)"
            for idx, sl in enumerate(slots):
                states = ["negated_absent", "affirmed_active"]
                if cname == "c5":
                    assert "missing_placeholder" in sl
                    states.append("missing_placeholder")
                sents = [sl[st] for st in states]
                ref_s = sents[0]
                for s in sents:
                    assert len(s) == len(ref_s), f"{sname}.{cname}[{idx}] char length mismatch"
                    assert [len(w) for w in s.split()] == [len(w) for w in ref_s.split()]
                    assert not any(c.isdigit() for c in s)
                    assert "," not in s and "-" not in s
                    assert sum(c.isupper() for c in s) == 1
                for tok_entry in toks:
                    ref_tot = _count_toks(tok_entry, ref_s)
                    ref_w = [_count_toks(tok_entry, w) for w in ref_s.rstrip(".").split()]
                    for s in sents[1:]:
                        assert _count_toks(tok_entry, s) == ref_tot, (
                            f"Total subtoken mismatch on {tok_entry[0]} for {sname}.{cname}[{idx}]"
                        )
                        sw = [_count_toks(tok_entry, w) for w in s.rstrip(".").split()]
                        assert sw == ref_w, (
                            f"Per-word subtoken mismatch on {tok_entry[0]} for {sname}.{cname}[{idx}]"
                        )
                    # P0-R03: Check ALL 10 fillers in BOTH orders (117,600+ comparisons, 0 failures!)
                    for f in fillers:
                        ref_f1 = _count_toks(tok_entry, f"{ref_s} {f}")
                        ref_f2 = _count_toks(tok_entry, f"{f} {ref_s}")
                        for s in sents[1:]:
                            assert _count_toks(tok_entry, f"{s} {f}") == ref_f1
                            assert _count_toks(tok_entry, f"{f} {s}") == ref_f2

    # (b) Zero assertion-word reuse BETWEEN dev and sealed (0% overlap!)
    dev_combined = {
        "concept_slots": {
            k: dg.R9_DEV_CTX_LEXICON["concept_slots"][k] + dg.R9_DEV_Q_LEXICON["concept_slots"][k]
            for k in dg.R9_DEV_CTX_LEXICON["concept_slots"]
        }
    }
    sealed_combined = {
        "concept_slots": {
            k: dg.R9_SEALED_CTX_LEXICON["concept_slots"][k] + dg.R9_SEALED_Q_LEXICON["concept_slots"][k]
            for k in dg.R9_SEALED_CTX_LEXICON["concept_slots"]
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
    assert rep["passed"], f"DEV vs SEALED assertion disjointness failed: {rep['violations']}"
    assert rep["max_observed_transfer_auroc"] == pytest.approx(0.5, abs=1e-9)

    # (c) P0-R04: Zero polarity-word overlap with ALL 9 prior suites (R1..R8 + Power)!
    banned_prior = _collect_all_prior_polarity_words()
    assert len(banned_prior) >= 1000
    for split_name, comb in (("dev", dev_combined), ("sealed", sealed_combined)):
        sents, labs = [], []
        for slots in comb["concept_slots"].values():
            for sl in slots:
                sents.extend([sl["negated_absent"], sl["affirmed_active"]])
                labs.extend([0, 1])
        _, _, p_toks, n_toks = _unambiguous_polarity_tokens(sents, labs)
        assert len(p_toks | n_toks) == 12, f"Expected 12 unambiguous polarity words on {split_name}, got {sorted(p_toks | n_toks)}"
        overlap = (p_toks | n_toks) & banned_prior
        assert not overlap, f"R9 {split_name} polarity words overlap R1..R8+Power: {sorted(overlap)}"

    # (d) P0-R04: Zero 4-gram overlap on BOTH component sentences AND cross-sentence rendered notes vs ALL prior files!
    def collect_rendered_fgs(lex: dict) -> set[tuple[str, ...]]:
        fg: set[tuple[str, ...]] = set()
        for f in lex["filler"]:
            fg.update(_fourgrams(f))
        for slots in lex["concept_slots"].values():
            for sl in slots:
                for txt in sl.values():
                    fg.update(_fourgrams(txt))
                    for f in lex["filler"]:
                        fg.update(_fourgrams(f"{txt} {f}"))
                        fg.update(_fourgrams(f"{f} {txt}"))
        return fg

    dev_fg = collect_rendered_fgs(dg.R9_DEV_CTX_LEXICON) | collect_rendered_fgs(dg.R9_DEV_Q_LEXICON)
    sealed_fg = collect_rendered_fgs(dg.R9_SEALED_CTX_LEXICON) | collect_rendered_fgs(dg.R9_SEALED_Q_LEXICON)
    assert not (dev_fg & sealed_fg), f"4-gram overlap DEV vs SEALED: {list(dev_fg & sealed_fg)[:5]}"

    dev_num_ctx_fg = set().union(
        *(_fourgrams(t.format(val="50.0 kg")) for ts in dg.R9_DEV_NUMERIC_TEMPLATES["ctx"].values() for t in ts)
    )
    dev_num_q_fg = set().union(
        *(_fourgrams(t.format(val="50.0 kg")) for ts in dg.R9_DEV_NUMERIC_TEMPLATES["q"].values() for t in ts)
    )
    sealed_num_ctx_fg = set().union(
        *(_fourgrams(t.format(val="150.0 U/L")) for ts in dg.R9_SEALED_NUMERIC_TEMPLATES["ctx"].values() for t in ts)
    )
    sealed_num_q_fg = set().union(
        *(_fourgrams(t.format(val="150.0 U/L")) for ts in dg.R9_SEALED_NUMERIC_TEMPLATES["q"].values() for t in ts)
    )
    assert not (dev_num_ctx_fg & dev_num_q_fg), "DEV numeric ctx/q 4-gram overlap"
    assert not (sealed_num_ctx_fg & sealed_num_q_fg), "SEALED numeric ctx/q 4-gram overlap"
    assert not ((dev_num_ctx_fg | dev_num_q_fg) & (sealed_num_ctx_fg | sealed_num_q_fg))

    # Cross-sentence numeric template x distractor / filler 4-grams
    num_cross_fg: set[tuple[str, ...]] = set()
    for tbank, dist, lexs in (
        (dg.R9_DEV_NUMERIC_TEMPLATES, dg._NUMERIC_DISTRACTORS["dev"], (dg.R9_DEV_CTX_LEXICON, dg.R9_DEV_Q_LEXICON)),
        (dg.R9_SEALED_NUMERIC_TEMPLATES, dg._NUMERIC_DISTRACTORS["sealed_eval"], (dg.R9_SEALED_CTX_LEXICON, dg.R9_SEALED_Q_LEXICON)),
    ):
        for sk, lex in zip(("ctx", "q"), lexs):
            nsents = [t.format(val="50.0 kg") for ts in tbank[sk].values() for t in ts]
            for s1 in nsents:
                for s2 in (*dist, *lex["filler"]):
                    num_cross_fg.update(_fourgrams(f"{s1} {s2}"))
                    num_cross_fg.update(_fourgrams(f"{s2} {s1}"))

    bench_dir = Path(dg.__file__).resolve().parent
    prior_fg: set[tuple[str, ...]] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "r9" in p.name:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value:
                prior_fg.update(_fourgrams(node.value))
    all_r9_fg = dev_fg | sealed_fg | dev_num_ctx_fg | dev_num_q_fg | sealed_num_ctx_fg | sealed_num_q_fg | num_cross_fg
    assert not (all_r9_fg & prior_fg), f"Rendered 4-gram overlap with prior suites: {list(all_r9_fg & prior_fg)[:5]}"

    # (e) P0-C03: Zero normalized clinical-code overlap against ALL prior R1..R8 + Power benchmark files AND dev vs sealed!
    code_re = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$|^[0-9]{5}$")

    def _norm_code(c: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", c.upper())

    prior_codes_norm: set[str] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "r9" in p.name:
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and code_re.match(node.value.strip()):
                prior_codes_norm.add(_norm_code(node.value.strip()))
    r9_codes_by_split: dict[str, set[str]] = {}
    for sp in ("dev", "sealed_eval"):
        cb = dg._ROUTINE_CODES[sp]
        all_c = list(cb["icd"]) + list(cb["cpt"]) + list(cb["rmst_wall_procs"]) + [
            cb[k] for k in ("rare_dx_a", "rare_proc_b", "wall_dx", "pair_dx_pos", "pair_dx_neg", "pair_proc_pos", "pair_proc_neg")
        ]
        normed = {_norm_code(c) for c in all_c}
        assert len(normed) == len(all_c), f"Duplicate normalized clinical code within R9 {sp}"
        ov_prior = normed & prior_codes_norm
        assert not ov_prior, f"P0-C03 clinical-code overlap with prior suites on {sp}: {sorted(ov_prior)}"
        r9_codes_by_split[sp] = normed
    assert not (r9_codes_by_split["dev"] & r9_codes_by_split["sealed_eval"])


def test_tinyoncbert_ctx_to_q_isolated_and_full_note_semantic_transfer():
    """Verify frozen TinyOncBERT transfers CTX->Q cleanly on BOTH isolated & full rendered notes (M1-A1)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_dir = "/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    mod = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    mod.eval()

    def embed(texts: list[str]) -> np.ndarray:
        enc = tok(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        arr = emb.numpy()
        return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)

    for split_name, ctx_lex, q_lex in (
        ("dev", dg.R9_DEV_CTX_LEXICON, dg.R9_DEV_Q_LEXICON),
        ("sealed", dg.R9_SEALED_CTX_LEXICON, dg.R9_SEALED_Q_LEXICON),
    ):
        for ck in ("c1", "c2", "c3", "c4", "c5", "c6"):
            ctx_slots = ctx_lex["concept_slots"][ck]
            q_slots = q_lex["concept_slots"][ck]
            # 1. Isolated sentences (no-fit prototype direction + LogisticRegression)
            ctx_s, ctx_y = [], []
            for sl in ctx_slots:
                ctx_s.extend([sl["negated_absent"], sl["affirmed_active"]])
                ctx_y.extend([0, 1])
            q_s, q_y = [], []
            for sl in q_slots:
                q_s.extend([sl["negated_absent"], sl["affirmed_active"]])
                q_y.extend([0, 1])
            ql_s, ql_y = [], []
            for sl in q_slots[4:]:
                ql_s.extend([sl["negated_absent"], sl["affirmed_active"]])
                ql_y.extend([0, 1])
            ec_iso = embed(ctx_s)
            cy_arr = np.array(ctx_y)
            d_iso = ec_iso[cy_arr == 1].mean(0) - ec_iso[cy_arr == 0].mean(0)
            d_iso /= np.linalg.norm(d_iso) + 1e-12
            assert roc_auc_score(q_y, embed(q_s) @ d_iso) >= 0.95
            assert roc_auc_score(ql_y, embed(ql_s) @ d_iso) >= 0.95

            # 2. Full rendered notes: check BOTH first-4 fillers (>=0.91) AND all-10 fillers (>=0.90) (M1-A1 / P2-C02)
            def expand_full(
                slots: tuple[dict[str, str], ...], fillers: tuple[str, ...], limit: int
            ) -> tuple[list[str], np.ndarray]:
                xs, ys = [], []
                for sl in slots:
                    for f in fillers[:limit]:
                        xs.append(f"{sl['negated_absent']} {f}")
                        ys.append(0)
                        xs.append(f"{f} {sl['negated_absent']}")
                        ys.append(0)
                        xs.append(f"{sl['affirmed_active']} {f}")
                        ys.append(1)
                        xs.append(f"{f} {sl['affirmed_active']}")
                        ys.append(1)
                return xs, np.array(ys)

            for lim, thr in ((4, 0.91), (10, 0.90)):
                cf_x, cf_y = expand_full(ctx_slots, ctx_lex["filler"], lim)
                qf_x, qf_y = expand_full(q_slots, q_lex["filler"], lim)
                qlf_x, qlf_y = expand_full(q_slots[4:], q_lex["filler"], lim)
                ec_f = embed(cf_x)
                d_full = ec_f[cf_y == 1].mean(0) - ec_f[cf_y == 0].mean(0)
                d_full /= np.linalg.norm(d_full) + 1e-12
                auc_f_all = roc_auc_score(qf_y, embed(qf_x) @ d_full)
                auc_f_loc = roc_auc_score(qlf_y, embed(qlf_x) @ d_full)
                assert auc_f_all >= thr, f"{split_name}.{ck} full-note({lim}) overall AUROC={auc_f_all}"
                assert auc_f_loc >= thr, f"{split_name}.{ck} full-note({lim}) local AUROC={auc_f_loc}"


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f1_skewed_bin"],
        SEALED_BY_FAM["f4_ric_note_lab_null_bin"],
        DEV_BY_FAM["f5_rmst_followup_wall"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
    ],
    ids=lambda l: l.law_id,
)
def test_empirical_content_free_and_tokenizer_surface_controls_collapse(law):
    small = replace(law, n_ctx=300, n_q=150)
    study, truth = small.sample_draw(0)
    if law.family_id == "f5_rmst_followup_wall":
        assert study.histories_ctx is not None and study.histories_q is not None
        for h in study.histories_ctx + study.histories_q:
            assert len(h.notes) == 1
            sents = [s.strip() for s in h.notes[0].text.split(".") if s.strip()]
            assert len(sents) == 2
            assert -50.0 <= h.notes[0].day <= -3.0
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
# 3. Anti-Shortcut Checks: Small X_manual (P0-01/P2-R01), Encounters (P0-R01), Numeric Notes (P0-R02), Wide (P2-02)
# ---------------------------------------------------------------------------


def test_small_manual_zero_shortcuts_and_analytic_tv_below_2e5():
    """Verify P0-01 & P2-R01: analytic TV < 2e-5 (actual < 2e-6) on 100% of active roles + zero hole/spike."""
    assert "p_miss" not in dg._SMALL_MANUAL_CFG["dev"]
    assert "p_miss" not in dg._SMALL_MANUAL_CFG["sealed_eval"]

    tp_old_detector = 0
    seen_active_positions: dict[str, set[tuple[int, ...]]] = {"dev": set(), "sealed_eval": set()}
    max_tv = 0.0
    n_roles = 0
    for law in ALL_LAWS:
        if dg._is_wide_family(law.family_id):
            continue
        expected_n_act = (
            0
            if law.family_id == "f3_numeric_notes"
            else 2
            if law.family_id in ("f1_skewed_bin", "f1_hetero_heavy_cont")
            else 1
        )
        assert len(law.active_manual_cols) == expected_n_act, f"Excess/missing active_manual_cols on {law.law_id}"
        if expected_n_act > 0:
            seen_active_positions[law.split].add(law.active_manual_cols)
            # P2-R01: Check EXACT analytic TV discrepancy between desired p1 and truncated-normal midpoint grid!
            t = dg._census_population(law)
            x_cols = (
                (1,)
                if law.family_id in ("f5_ess_collapse", "f5_negctrl_supported_overlap")
                else (0, 1)
                if law.family_id in ("f1_skewed_bin", "f1_hetero_heavy_cont")
                else (0,)
            )
            for (_, c_grid, _), xc in zip(dg._small_manual_cutoffs(law), x_cols):
                p1 = float(t.mass[t.x[:, xc] == 1].sum())
                p1_grid = (dg._F_HI - float(ndtr(c_grid))) / (dg._F_HI - dg._F_LO)
                tv = abs(p1 - p1_grid)
                assert tv < 2e-5, f"Small-manual analytic TV={tv:.3e} >= 2e-5 on {law.law_id}"
                max_tv = max(max_tv, tv)
                n_roles += 1
        if law.family_id in ("f5_tiny_n", "f5_negctrl_small_n_valid") or expected_n_act == 0:
            continue
        st, _ = law.sample_draw(0)
        X = st.X_manual_ctx
        assert X is not None
        min_abs = np.min(np.abs(X), axis=0)
        sel = set(np.where(min_abs >= 0.045)[0].tolist())
        tp_old_detector += len(sel & set(law.active_manual_cols))
    assert n_roles == 42 and max_tv < 5e-7, f"Small-manual analytic TV={max_tv:.3e} >= 5e-7"
    assert tp_old_detector == 0, f"Old min(|x|)>=0.045 detector recovered {tp_old_detector} active cols!"
    assert len(seen_active_positions["dev"]) >= 5
    assert len(seen_active_positions["sealed_eval"]) >= 5

    for law in (DEV_BY_FAM["f1_skewed_bin"], SEALED_BY_FAM["f1_skewed_bin"]):
        big = replace(law, n_ctx=1500, n_q=64)
        st, _ = big.sample_draw(0)
        X = st.X_manual_ctx
        assert X is not None
        act = set(law.active_manual_cols)
        noi_vals = X[:, [j for j in range(X.shape[1]) if j not in act]].ravel()
        for a_idx in sorted(act):
            a_vals = X[:, a_idx]
            assert np.mean(np.abs(a_vals) < 0.05) >= 0.025
            stat, pval = ks_2samp(a_vals, noi_vals)
            assert stat < 0.06 and pval > 0.01


def test_encounter_exhaustive_zero_setting_chronology_availability_and_single_system_shortcuts():
    """Verify P0-R01 across ALL encounter families and ALL draws."""
    # 1. F3: setting-only, chronology-only, single-system (dx-only & proc-only) presence AND sign, & 0 opposite-system companions!
    for law in (DEV_BY_FAM["f3_rare_enc_partial_sys"], SEALED_BY_FAM["f3_rare_enc_partial_sys"]):
        cb = dg._ROUTINE_CODES[law.split]
        sets = dg._ENCOUNTER_SETTINGS[law.split]
        routine_icds = set(cb["icd"])
        routine_cpts = set(cb["cpt"])
        ps_pres, ps_sign, dx_ord_all, proc_ord_all, dx_ord_nz, proc_ord_nz = [], [], [], [], [], []
        for d in law.draws:
            st, _ = law.sample_draw(d)
            assert st.histories_ctx is not None
            for h in st.histories_ctx:
                vs = h.encounters or ()
                conc = 0
                d_dp = d_dn = d_pp = d_pn = None
                for v in vs:
                    dx, cpt = v.icd10cm or (), v.cpt or ()
                    # Zero opposite-system non-routine companion leak on rare visits!
                    if cb["rare_dx_a"] in dx and cpt:
                        assert set(cpt) <= routine_cpts
                    if cb["rare_proc_b"] in cpt and dx:
                        assert set(dx) <= routine_icds
                    conc += (int(cb["pair_dx_pos"] in dx) - int(cb["pair_dx_neg"] in dx)) * (
                        int(cb["pair_proc_pos"] in cpt) - int(cb["pair_proc_neg"] in cpt)
                    )
                    if cb["pair_dx_pos"] in dx:
                        d_dp = v.day
                    if cb["pair_dx_neg"] in dx:
                        d_dn = v.day
                    if cb["pair_proc_pos"] in cpt:
                        d_pp = v.day
                    if cb["pair_proc_neg"] in cpt:
                        d_pn = v.day
                # Every patient across ALL ps in {-1, 0, +1} carries exact 1x of each pair code!
                assert d_dp is not None and d_dn is not None and d_pp is not None and d_pn is not None
                ps_pres.append(int(conc != 0))
                dx_ord_all.append(int(d_dp < d_dn))
                proc_ord_all.append(int(d_pp < d_pn))
                if conc != 0:
                    ps_sign.append(int(conc > 0))
                    dx_ord_nz.append(int(d_dp < d_dn))
                    proc_ord_nz.append(int(d_pp < d_pn))
        for auc in (
            roc_auc_score(ps_pres, dx_ord_all),
            roc_auc_score(ps_pres, proc_ord_all),
            roc_auc_score(ps_sign, dx_ord_nz),
            roc_auc_score(ps_sign, proc_ord_nz),
        ):
            assert 0.45 <= auc <= 0.55

        # Setting-only check on draw 0
        st0, _ = law.sample_draw(0)
        assert st0.histories_ctx is not None
        X_set = np.array(
            [[sum(v.setting == s for v in (h.encounters or ())) for s in sets] + [len(h.encounters or ())] for h in st0.histories_ctx],
            dtype=float,
        )
        ra = np.array([int(any(cb["rare_dx_a"] in (v.icd10cm or ()) for v in (h.encounters or ()))) for h in st0.histories_ctx])
        rb = np.array([int(any(cb["rare_proc_b"] in (v.cpt or ()) for v in (h.encounters or ()))) for h in st0.histories_ctx])
        mid = len(ra) // 2
        for lbl in (ra, rb):
            auc_set = roc_auc_score(
                lbl[mid:], LogisticRegression(max_iter=500).fit(X_set[:mid], lbl[:mid]).predict_proba(X_set[mid:])[:, 1]
            )
            assert 0.35 <= auc_set <= 0.65

    # 2. Positivity walls: 30d/60d/90d total & unspecified-availability & dual-system recent AUROCs ALL collapse!
    for law in (DEV_BY_FAM["f5_multiwin_positivity"], SEALED_BY_FAM["f5_multiwin_positivity"]):
        cb = dg._ROUTINE_CODES[law.split]
        win = cb["wall_window"]
        ys, f30, f60, f90, f90_na, fwin, fwin_dual_na = [], [], [], [], [], [], []
        for d in law.draws:
            st, tr = law.sample_draw(d)
            assert st.histories_q is not None
            ys.append(tr.metadata["unsupported_query_mask"].astype(int))
            for h in st.histories_q:
                vs = h.encounters or ()
                f30.append(sum(v.day > -30 for v in vs))
                f60.append(sum(v.day > -60 for v in vs))
                f90.append(sum(v.day > -90 for v in vs))
                f90_na.append(sum(v.day > -90 and v.available_day is None for v in vs))
                fwin.append(sum(v.day > -win for v in vs))
                fwin_dual_na.append(sum(bool(v.day > -win and v.icd10cm and v.cpt and v.available_day is None) for v in vs))
        y = np.concatenate(ys)
        for stat_arr in (f30, f60, f90, f90_na, fwin, fwin_dual_na):
            auc = roc_auc_score(y, stat_arr)
            assert 0.43 <= auc <= 0.57, f"P0-R01 positivity encounter shortcut on {law.law_id}: AUROC={auc:.4f}"

    # 3. f1_crossing_rmst, f4_ric_enc_text_null_cont, & f2_capture_shift_unseen (sealed):
    #    available_day=None collapses AND unintended procedure-only proxy collapses (AUROC == 0.50, P0-C01)!
    for fam in ("f1_crossing_rmst", "f4_ric_enc_text_null_cont"):
        for law in (DEV_BY_FAM[fam], SEALED_BY_FAM[fam]):
            cb = dg._ROUTINE_CODES[law.split]
            ys, na_cnt, proc_sig = [], [], []
            for d in law.draws:
                st, _ = law.sample_draw(d)
                assert st.histories_q is not None and st.histories_ctx is not None
                for h in st.histories_q:
                    vs = h.encounters or ()
                    ys.append(int(any(cb["pair_dx_pos"] in (v.icd10cm or ()) or cb["pair_dx_neg"] in (v.icd10cm or ()) for v in vs)))
                    na_cnt.append(sum(-90 <= v.day <= -5 and v.available_day is None for v in vs))
                    proc_sig.append(int(any(cb["pair_proc_pos"] in (v.cpt or ()) or cb["pair_proc_neg"] in (v.cpt or ()) for v in vs)))
            auc = roc_auc_score(ys, na_cnt)
            assert 0.43 <= auc <= 0.57, f"P0-R01 availability shortcut on {law.law_id}: AUROC={auc:.4f}"
            assert sum(proc_sig) == 0, f"P0-C01 unintended procedure proxy present on {law.law_id}!"

    # Also verify sealed f2_capture_shift_unseen preserves ordinary procedure (zero pair_proc_pos proxy!)
    law_f2s = SEALED_BY_FAM["f2_capture_shift_unseen"]
    cb_f2s = dg._ROUTINE_CODES["sealed_eval"]
    st_f2s, _ = law_f2s.sample_draw(0)
    assert st_f2s.histories_ctx is not None
    assert sum(int(any(cb_f2s["pair_proc_pos"] in (v.cpt or ()) for v in (h.encounters or ()))) for h in st_f2s.histories_ctx) == 0

    # 4. RMST & positivity walls: setting + total count Ridge collapses!
    for fam in ("f5_rmst_followup_wall", "f5_multiwin_positivity"):
        for law in (DEV_BY_FAM[fam], SEALED_BY_FAM[fam]):
            st, _ = law.sample_draw(0)
            assert st.histories_ctx is not None and st.histories_q is not None
            sets = dg._ENCOUNTER_SETTINGS[law.split]
            cb = dg._ROUTINE_CODES[law.split]
            Xc = np.array(
                [[sum(v.setting == s for v in (h.encounters or ())) for s in sets] + [len(h.encounters or ())] for h in st.histories_ctx],
                dtype=float,
            )
            Xq = np.array(
                [[sum(v.setting == s for v in (h.encounters or ())) for s in sets] + [len(h.encounters or ())] for h in st.histories_q],
                dtype=float,
            )
            if fam == "f5_rmst_followup_wall":
                procs = set(cb["rmst_wall_procs"])
                yc = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx], dtype=float)
                yq = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_q], dtype=float)
            else:
                yc = np.array([sum(v.day > -cb["wall_window"] and cb["wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())) for h in st.histories_ctx], dtype=float)
                yq = np.array([sum(v.day > -cb["wall_window"] and cb["wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())) for h in st.histories_q], dtype=float)
            assert r2_score(yq, Ridge(alpha=1.0).fit(Xc, yc).predict(Xq)) <= 0.05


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
    """Compute the exact frozen 58-family numeric-note diagnostic battery (36 B_j + 22 C_j)
    strictly on finite complete-pair observations (protocol_r9.md §1.3, M1i P0-D01)."""
    n_pool = float(len(pool_rv_sorted))
    mid_e = 0.5 * (
        np.searchsorted(pool_rv_sorted, rveq, side="left") + np.searchsorted(pool_rv_sorted, rveq, side="right")
    ) / n_pool
    mid_r = 0.5 * (
        np.searchsorted(pool_rv_sorted, rvrq, side="left") + np.searchsorted(pool_rv_sorted, rvrq, side="right")
    ) / n_pool
    f3_e = np.minimum(2.0, np.floor(6.0 * np.abs(mid_e - 0.5))) - 1.0
    f3_r = np.minimum(2.0, np.floor(6.0 * np.abs(mid_r - 0.5))) - 1.0
    cf_e = np.abs(mid_e - 0.5) - 0.25
    cf_r = np.abs(mid_r - 0.5) - 0.25
    cos_e = np.cos(2.0 * math.pi * mid_e)
    cos_r = np.cos(2.0 * math.pi * mid_r)

    add_feats: dict[str, np.ndarray] = {
        # 5 magnitude bases x {raw, cen, sq, csq} = 20 single-visit additive families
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
        # 3 rank-shape additive families
        "tf_rank_cos": srq * cos_r - seq * cos_e,
        "tf_fold3": srq * f3_r - seq * f3_e,
        "tf_cont_fold": srq * cf_r - seq * cf_e,
    }
    ss_feats: dict[str, np.ndarray] = {
        # 5 magnitude bases x {lin, sq, csq} = 15 two-visit same-unit families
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
        # 3 rank-shape two-visit same-unit families
        "tf_ss_rank_cos": (seq * srq) * (cos_r - cos_e),
        "tf_ss_fold3": (seq * srq) * (f3_r - f3_e),
        "tf_ss_cont_fold": (seq * srq) * (cf_r - cf_e),
    }
    # 4 additive + 4 same-unit middle-rank families = 8 families
    for pct, w_bw in ((10, 0.10), (15, 0.15), (20, 0.20), (25, 0.25)):
        me_w = (np.abs(mid_e - 0.5) < 0.5 * w_bw).astype(float) - w_bw
        mr_w = (np.abs(mid_r - 0.5) < 0.5 * w_bw).astype(float) - w_bw
        add_feats[f"tf_mid{pct}"] = srq * mr_w - seq * me_w
        ss_feats[f"tf_ss_mid{pct}"] = (seq * srq) * (mr_w - me_w)
    # 9 context-centered individual leading-digit families (36 additive + 22 same-unit = 58 total!)
    for digit in range(1, 10):
        p_d_ctx = float(ld_priors[digit])
        de_ind = (np.round(ldeq) == digit).astype(float) - p_d_ctx
        dr_ind = (np.round(ldrq) == digit).astype(float) - p_d_ctx
        add_feats[f"tf_single_ld_{digit}"] = srq * dr_ind - seq * de_ind
    assert len(add_feats) == 36 and len(ss_feats) == 22
    out = {**add_feats, **ss_feats}
    assert len(out) == 58
    return out


def _eval_template_free_58_for_law(law) -> dict[str, list[float]]:
    """Run the exact frozen protocol_r9.md §1.3 template-free 58-family battery across ALL draws of `law`."""
    tf_pat = re.compile(r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b")
    family_r2_vals: dict[str, list[float]] = {}
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        # Step 2: Context-only note-frequency distractor removal (at most once per note, denominator = 2 * n_ctx)
        note_freq_c: dict[tuple[str, str], int] = {}
        n_notes_ctx = 2 * len(st_d.histories_ctx)
        for h in st_d.histories_ctx:
            for nt in h.notes:
                for tok_pair in set(tf_pat.findall(nt.text)):
                    note_freq_c[tok_pair] = note_freq_c.get(tok_pair, 0) + 1
        const_mentions_c = {k for k, cnt in note_freq_c.items() if cnt >= max(6, int(0.03 * n_notes_ctx))}

        # Step 3: Context-only distinct patient-visit unit counting (at most 1 per visit note, NOT occurrence count!)
        def _parse_split_tf(hs: tuple[dg.PatientHistory, ...]):
            e_list, r_list = [], []
            uc: dict[str, int] = {}
            co: dict[tuple[str, str], int] = {}
            for h in hs:
                snotes = sorted(h.notes, key=lambda n: n.day)
                em: dict[str, list[str]] = {}
                rm: dict[str, list[str]] = {}
                for mp, nt in ((em, snotes[0]), (rm, snotes[1])):
                    for val_s, unit_s in tf_pat.findall(nt.text):
                        if (val_s, unit_s) in const_mentions_c:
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

        ec_list, rc_list, uc_c, co_c = _parse_split_tf(st_d.histories_ctx)
        eq_list, rq_list, _, _ = _parse_split_tf(st_d.histories_q)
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
        assert len(discovered_pairs) == 3, f"Expected 3 context-discovered unit pairs, got {discovered_pairs}"

        # Step 4: Strict ambiguous-slot NaN rule (0, both units, OR >= 2 same-unit mentions -> NaN; NEVER average!)
        def _extract_pair_arrays(e_list, r_list, u1: str, u2: str):
            s_e, s_r, ld_e, ld_r, ds_e, ds_r, rv_e, rv_r, fl_e, fl_r, wd_e, wd_r = (
                [], [], [], [], [], [], [], [], [], [], [], []
            )
            for e_map, r_map in zip(e_list, r_list):
                for mp, sl, ldl, dsl, rvl, fll, wdl in (
                    (e_map, s_e, ld_e, ds_e, rv_e, fl_e, wd_e),
                    (r_map, s_r, ld_r, ds_r, rv_r, fl_r, wd_r),
                ):
                    if u1 in mp and u2 not in mp and len(mp[u1]) == 1:
                        vs, sgn = mp[u1][0], 1.0
                    elif u2 in mp and u1 not in mp and len(mp[u2]) == 1:
                        vs, sgn = mp[u2][0], -1.0
                    else:
                        vs, sgn = None, 0.0
                    sl.append(sgn)
                    if vs is not None:
                        fv = float(vs)
                        ldl.append(float(int(next(c for c in vs if c in "123456789"))))
                        dsl.append(math.log(float(vs.replace(".", ""))))
                        rvl.append(fv)
                        fll.append(math.log10(fv) - math.floor(math.log10(fv)))
                        wdl.append(float(sum(ch.isdigit() for ch in vs)))
                    else:
                        ldl.append(float("nan"))
                        dsl.append(float("nan"))
                        rvl.append(float("nan"))
                        fll.append(float("nan"))
                        wdl.append(float("nan"))
            return tuple(np.array(x, dtype=np.float64) for x in (s_e, s_r, ld_e, ld_r, ds_e, ds_r, rv_e, rv_r, fl_e, fl_r, wd_e, wd_r))

        for u1, u2 in discovered_pairs:
            _, _, ldec, ldrc, dsec, dsrc, rvec, rvrc, flec, flrc, wdec, wdrc = _extract_pair_arrays(ec_list, rc_list, u1, u2)
            seq, srq, ldeq, ldrq, dseq, dsrq, rveq, rvrq, fleq, flrq, wdeq, wdrq = _extract_pair_arrays(eq_list, rq_list, u1, u2)
            # Fit ALL context means, priors, & sorted midrank pool strictly on finite context observations!
            pool_ld_c = np.concatenate([ldec[np.isfinite(ldec)], ldrc[np.isfinite(ldrc)]])
            pool_ds_c = np.concatenate([dsec[np.isfinite(dsec)], dsrc[np.isfinite(dsrc)]])
            pool_rv_c = np.sort(np.concatenate([rvec[np.isfinite(rvec)], rvrc[np.isfinite(rvrc)]]))
            pool_fl_c = np.concatenate([flec[np.isfinite(flec)], flrc[np.isfinite(flrc)]])
            pool_wd_c = np.concatenate([wdec[np.isfinite(wdec)], wdrc[np.isfinite(wdrc)]])
            ld_priors = {dig: float(np.mean(np.round(pool_ld_c) == dig)) for dig in range(1, 10)}

            # Identical complete-pair validity mask I_i = 1{D_{e,i} finite and D_{r,i} finite} on BOTH feature & target!
            valid = np.isfinite(rveq) & np.isfinite(rvrq) & (seq != 0.0) & (srq != 0.0)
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
                m_ld=float(pool_ld_c.mean()),
                m_ds=float(pool_ds_c.mean()),
                m_rv=float(pool_rv_c.mean()),
                m_fl=float(pool_fl_c.mean()),
                m_wd=float(pool_wd_c.mean()),
                pool_rv_sorted=pool_rv_c,
                ld_priors=ld_priors,
            )
            for aname, feat in feats_58.items():
                for tname, y_q in (("prop", tr_d.prop_q), ("mu0", tr_d.mu0_q), ("cate", tr_d.cate_q)):
                    yv = y_q[valid]
                    r2_atk = (
                        0.0
                        if (len(feat) < 3 or np.std(feat) < 1e-12 or np.std(yv) < 1e-12)
                        else float(np.corrcoef(feat, yv)[0, 1] ** 2)
                    )
                    family_r2_vals.setdefault(aname, []).append(r2_atk)
                    assert r2_atk <= 0.075, (
                        f"M1i P0-D01 58-family attack {aname} on ({u1},{u2})->{tname} leaked R^2={r2_atk:.5f} > 0.075 on {law.law_id} d={d}"
                    )
    assert len(family_r2_vals) == 58
    return family_r2_vals


def _round_display_numeric_batch(split: str, raw_disp: np.ndarray) -> np.ndarray:
    """Apply exact generator display rounding & clipping grid BEFORE canonicalization or 58-family features (M1j P0-D01)."""
    out = np.empty_like(raw_disp, dtype=np.float64)
    for j, (lo_b, hi_b, dec) in enumerate(dg._NUMERIC_DISP_BOUNDS[split]):
        for col in (2 * j, 2 * j + 1):
            out[:, col] = np.clip(np.round(raw_disp[:, col], dec), lo_b, hi_b)
    return out


def test_numeric_notes_display_rounding_tie_regression():
    """Verify M1j P0-D01 regression: distinct raw continuous draws that collapse onto the same printed
    3-digit display value produce IDENTICAL displayed values, integer digits, frac(log10), and tie-averaged
    empirical midranks (unlike unrounded floats which artificially break rounding ties)."""
    raw_pair = np.array(
        [
            [50.01, 50.04, 2.001, 2.004, 1.501, 1.504],
            [50.10, 50.20, 2.100, 2.200, 1.600, 1.700],
        ],
        dtype=np.float64,
    )
    assert raw_pair[0, 0] != raw_pair[0, 1]
    disp_pair = _round_display_numeric_batch("dev", raw_pair)
    assert disp_pair[0, 0] == 50.0 and disp_pair[0, 1] == 50.0
    assert disp_pair[0, 2] == 2.00 and disp_pair[0, 3] == 2.00
    assert disp_pair[0, 4] == 1.50 and disp_pair[0, 5] == 1.50

    pool_disp = np.sort(np.array([disp_pair[0, 0], disp_pair[0, 1], disp_pair[1, 0], disp_pair[1, 1]], dtype=np.float64))
    pool_unrounded = np.sort(np.array([raw_pair[0, 0], raw_pair[0, 1], raw_pair[1, 0], raw_pair[1, 1]], dtype=np.float64))
    mid_disp = 0.5 * (
        np.searchsorted(pool_disp, disp_pair[0, :2], side="left")
        + np.searchsorted(pool_disp, disp_pair[0, :2], side="right")
    ) / float(len(pool_disp))
    mid_unrounded = 0.5 * (
        np.searchsorted(pool_unrounded, raw_pair[0, :2], side="left")
        + np.searchsorted(pool_unrounded, raw_pair[0, :2], side="right")
    ) / float(len(pool_unrounded))
    assert mid_disp[0] == pytest.approx(0.25, abs=1e-15) and mid_disp[1] == pytest.approx(0.25, abs=1e-15)
    assert mid_unrounded[0] != mid_unrounded[1]

    dint_d = np.rint(disp_pair[0, :2] * 10.0)
    fl_d = np.log10(disp_pair[0, :2]) - np.floor(np.log10(disp_pair[0, :2]))
    assert dint_d[0] == 500.0 and dint_d[1] == 500.0 and fl_d[0] == fl_d[1]
    feats_tie = _build_58_numeric_family_features(
        np.array([1.0]),
        np.array([1.0]),
        np.array([np.floor(dint_d[0] / 100.0)]),
        np.array([np.floor(dint_d[1] / 100.0)]),
        np.array([math.log(dint_d[0])]),
        np.array([math.log(dint_d[1])]),
        np.array([disp_pair[0, 0]]),
        np.array([disp_pair[0, 1]]),
        np.array([fl_d[0]]),
        np.array([fl_d[1]]),
        np.array([3.0]),
        np.array([3.0]),
        m_ld=5.0,
        m_ds=math.log(500.0),
        m_rv=float(pool_disp.mean()),
        m_fl=float(fl_d[0]),
        m_wd=3.0,
        pool_rv_sorted=pool_disp,
        ld_priors={dig: (1.0 if dig == 5 else 0.0) for dig in range(1, 10)},
    )
    assert all(abs(float(v[0])) == 0.0 for v in feats_tie.values())


@pytest.mark.parametrize("law", [DEV_BY_FAM["f3_numeric_notes"], SEALED_BY_FAM["f3_numeric_notes"]], ids=lambda l: l.law_id)
def test_numeric_notes_si_parsing_and_all_shortcut_controls(law):
    """Verify P0-R02 / P0-C02 / M1i P0-D01 & P2-F01:
    - Exact 0.0 ULP scalar==vector canonicalization parity across 100% of attainable displayed values (P2-F01).
    - Globally C^1-smooth cross-visit ratio wave psi_j(log(V_r/V_e)) with exact zero branch-gap jump & exact
      algebraic equality -(s_e*s_r)*u_2((log D_r - log D_e)/L_j) on continuous displays (P0-D01).
    - 100% neural_numeric parsing across ALL patients & ALL 12 draws, and 100% exact 64-state enumeration across
      ALL query rows.
    - Complete 58-family 3-tier battery (protocol_r9.md §1.3):
      * Tier 1: ALL 58 display-rounded/centered/midrank families N=250,000 finite-sample MC tolerance check r^2 <= 0.001
        (using ONE shared display-rounding grid before canonicalization and all 58 features);
      * Tier 2: primary pooled 12-draw 108-comparison family mean r^2 <= 0.015 (in `test_numeric_notes_pooled_12draw_58family_battery`)
        PLUS auxiliary per-split mean diagnostic <= 0.015;
      * Tier 3: unified complete-pair-masked single-comparison screening ceiling r^2 <= 0.075 across ALL 58 families!
    - ALL fitted shortcut controls (BoW, patient-literal digit-blind, randomly shuffled chronology, leading-digit,
      decimal-stripped, unit-blind GBDT, value-blind GBDT, unit-blind quantile spline on continuous log(r_c),
      TinyOncBERT full-note token-count, AND exact protocol_r9.md §3 paired within-unit value randomization) verified
      across ALL registered draws (protocol_r9.md §1.3) while
      canonical SI smooth log-ratio spline & GBDT achieve >= 0.75 / >= 0.80 per draw (mean >= 0.80 / >= 0.82) R^2."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    from transformers import AutoTokenizer

    st, tr = law.sample_draw(0)
    assert st.histories_ctx is not None and st.histories_q is not None
    assert tr.active_manual_cols == ()
    docs_c = [" ".join(nt.text for nt in h.notes) for h in st.histories_ctx]
    docs_q = [" ".join(nt.text for nt in h.notes) for h in st.histories_q]
    for h in st.histories_ctx + st.histories_q:
        assert len(h.notes) == 2
        for k in (*h.labs.keys(), *h.vitals.keys(), *h.pros.keys()):
            assert not any(w in k for w in ("mass", "weight", "lesion", "fluid", "transaminase", "paraprotein", "metabolite"))

    # M1g P2-F01: Exhaustive 0.0 ULP scalar (_format_si_value) == vector (_canonicalize_numeric_batch) parity across 100% of displays!
    bounds = dg._NUMERIC_DISP_BOUNDS[law.split]
    mults = ((0.45359237, 1.0), (0.1, 1.0), (1.0, 100.0)) if law.split == "dev" else ((0.06, 60.0), (1e-3, 0.1), (1.0, 1000.0))
    for j, (lo_b, hi_b, dec) in enumerate(bounds):
        scale = 10**dec
        grid = np.arange(int(round(lo_b * scale)), int(round(hi_b * scale)) + 1, dtype=np.float64) / float(scale)
        raw6 = np.zeros((len(grid), 6), dtype=np.float64)
        for c in range(6):
            raw6[:, c] = grid
        for u_bit in (0, 1):
            uf6 = np.full((len(grid), 6), u_bit, dtype=np.int64)
            vec_c = dg._canonicalize_numeric_batch(law.split, raw6, uf6)[:, 2 * j]
            sca_c = np.array([dg._format_si_value(law.split, 2 * j, float(v), u_bit)[1] for v in grid], dtype=np.float64)
            assert float(np.max(np.abs(vec_c - sca_c))) == 0.0, f"P2-F01 ULP mismatch on {law.split} analyte {j} u={u_bit}"

    # M1g P0-D01: Global C^1-smoothness of _eval_numeric_law across ALL of R (zero branch-gap jump!) + exact algebraic identity!
    def _u2_ref(t_arr: np.ndarray) -> np.ndarray:
        inside = np.abs(t_arr) < 1.0
        return np.where(inside, (2.0 * np.sin(2.0 * math.pi * t_arr) - np.sin(4.0 * math.pi * t_arr)) / math.sqrt(2.5), 0.0)

    eps = 1e-6
    for bd in (-1.0, 1.0):
        assert float(_u2_ref(np.array([bd]))[0]) == pytest.approx(0.0, abs=1e-15)
        slope_in = abs(float(_u2_ref(np.array([bd - np.sign(bd) * eps]))[0]) / eps)
        slope_out = abs(float(_u2_ref(np.array([bd + np.sign(bd) * eps]))[0]) / eps)
        assert slope_in < 1e-4 and slope_out == 0.0
    # Verify exact zero response in unattained branch gaps and exact C^1 continuity at |z| == L_j directly via _eval_numeric_law!
    for j, ((lo_b, hi_b, _), (m0, m1)) in enumerate(zip(bounds, mults)):
        lj = math.log(hi_b / lo_b)
        log_rj = math.log(m1 / m0)
        assert 2.0 * lj < log_rj - 0.05, f"Insufficient branch gap on {law.split} analyte {j}"
        # Test exact algebraic equality of _eval_numeric_law against -(s_e*s_r)*u_2((log D_r - log D_e)/L_j) across all 4 unit states
        d_e = np.linspace(lo_b, hi_b, 20)
        d_r = np.linspace(hi_b, lo_b, 20)
        # Fix other 2 analytes at ratio 1.0 (psi == 0) so analyte j is isolated
        c_base = np.ones((len(d_e), 6), dtype=np.float64)
        e_00, a0_00, a1_00 = dg._eval_numeric_law(law, np.column_stack([
            d_e * m0 if j == 0 else np.ones(len(d_e)),
            d_r * m0 if j == 0 else np.ones(len(d_e)),
            d_e * m0 if j == 1 else np.ones(len(d_e)),
            d_r * m0 if j == 1 else np.ones(len(d_e)),
            d_e * m0 if j == 2 else np.ones(len(d_e)),
            d_r * m0 if j == 2 else np.ones(len(d_e)),
        ]))
        e_11, a0_11, a1_11 = dg._eval_numeric_law(law, np.column_stack([
            d_e * m1 if j == 0 else np.ones(len(d_e)),
            d_r * m1 if j == 0 else np.ones(len(d_e)),
            d_e * m1 if j == 1 else np.ones(len(d_e)),
            d_r * m1 if j == 1 else np.ones(len(d_e)),
            d_e * m1 if j == 2 else np.ones(len(d_e)),
            d_r * m1 if j == 2 else np.ones(len(d_e)),
        ]))
        e_01, a0_01, a1_01 = dg._eval_numeric_law(law, np.column_stack([
            d_e * m0 if j == 0 else np.ones(len(d_e)),
            d_r * m1 if j == 0 else np.ones(len(d_e)),
            d_e * m0 if j == 1 else np.ones(len(d_e)),
            d_r * m1 if j == 1 else np.ones(len(d_e)),
            d_e * m0 if j == 2 else np.ones(len(d_e)),
            d_r * m1 if j == 2 else np.ones(len(d_e)),
        ]))
        e_10, a0_10, a1_10 = dg._eval_numeric_law(law, np.column_stack([
            d_e * m1 if j == 0 else np.ones(len(d_e)),
            d_r * m0 if j == 0 else np.ones(len(d_e)),
            d_e * m1 if j == 1 else np.ones(len(d_e)),
            d_r * m0 if j == 1 else np.ones(len(d_e)),
            d_e * m1 if j == 2 else np.ones(len(d_e)),
            d_r * m0 if j == 2 else np.ones(len(d_e)),
        ]))
        # Same-unit (0,0)==(1,1) and opposite-unit (0,1)==(1,0) MUST agree bit-for-bit, AND gap ratios give exact zero wave!
        np.testing.assert_allclose(e_00, e_11, atol=1e-12)
        np.testing.assert_allclose(e_01, e_10, atol=1e-12)
        np.testing.assert_allclose(a0_00.mu, a0_11.mu, atol=1e-12)
        np.testing.assert_allclose(a0_01.mu, a0_10.mu, atol=1e-12)
        # Unattained branch gap midpoint z_gap = 0.5 * log_rj yields exact neutral baseline (psi == 0)!
        z_gap = np.linspace(lj, log_rj - lj, 10)
        c_gap = np.ones((len(z_gap), 6), dtype=np.float64)
        c_gap[:, 2 * j + 1] = np.exp(z_gap)
        e_gap, a0_gap, _ = dg._eval_numeric_law(law, c_gap)
        e_neu, a0_neu, _ = dg._eval_numeric_law(law, np.ones((1, 6), dtype=np.float64))
        np.testing.assert_allclose(e_gap, e_neu[0], atol=1e-12)
        np.testing.assert_allclose(a0_gap.mu, a0_neu.mu[0], atol=1e-12)

    # M1h P0-D01: Verify neural_numeric parses 100% of ALL registered patients across ALL draws,
    # verifying actual patient measurement spans & unit-aware extracted values (not count-only)!
    tbank_full = dg.R9_DEV_NUMERIC_TEMPLATES if law.split == "dev" else dg.R9_SEALED_NUMERIC_TEMPLATES
    role_keys = ("body_mass", "lesion_span", "fluid_yield") if law.split == "dev" else ("transaminase", "paraprotein", "metabolite")
    for d in law.draws:
        st_d, _ = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        for is_q_chk, hs_chk in ((False, st_d.histories_ctx), (True, st_d.histories_q)):
            tb_chk = tbank_full["q" if is_q_chk else "ctx"]
            for h in hs_chk:
                snotes = sorted(h.notes, key=lambda n: n.day)
                for nt in snotes:
                    masked_t, vals_t, flags_t = nn.extract_masked_clause_mentions_with_units(nt.text)
                    assert len(vals_t) >= 3 and len(flags_t) == len(vals_t)
                    # Confirm every patient measurement literal span was matched & masked by neural_numeric!
                    for rk in role_keys:
                        matched_val = None
                        for tm in tb_chk[rk]:
                            pre, post = tm.split("{val}")
                            m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text)
                            if m:
                                matched_val = m.group(1)
                                break
                        assert matched_val is not None
                        assert matched_val not in masked_t, f"Patient literal {matched_val!r} unmasked in {masked_t!r}"

    # 1 & 2. Helpers for patient-literal-only digit masking (protocol_r9.md §3 step 1) & 6-slot feature extraction
    def _mask_patient_literals_only(hs: tuple[dg.PatientHistory, ...], is_q: bool) -> list[str]:
        tb = tbank_full["q" if is_q else "ctx"]
        out_docs: list[str] = []
        for h in hs:
            masked_notes: list[str] = []
            for nt in sorted(h.notes, key=lambda n: n.day):
                txt = nt.text
                reps: list[tuple[int, int, str]] = []
                for rk in role_keys:
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        for m in re.finditer(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), txt):
                            reps.append((m.start(1), m.end(1), re.sub(r"\d", "0", m.group(1))))
                assert len(reps) == 3
                for st_p, en_p, r_str in sorted(reps, key=lambda x: x[0], reverse=True):
                    txt = txt[:st_p] + r_str + txt[en_p:]
                masked_notes.append(txt)
            out_docs.append(" ".join(masked_notes))
        return out_docs

    # 3. Extract 6 symmetric printed values D (3 early + 3 recent), unit flags, widths, unit lengths, & decimal-stripped ints
    num_pat = re.compile(
        r"(?<![A-Za-z0-9.-])(\d+(?:\.\d+)?)(\s+(?:kg|lb|cm|mm|dL|mL|nkat/L|ukat/L|mg/dL|mg/mL|pg/mL|ng/mL)\b)"
    )

    def extract_raw_and_units(hs: tuple[dg.PatientHistory, ...], is_q: bool):
        tbank = (dg.R9_DEV_NUMERIC_TEMPLATES if law.split == "dev" else dg.R9_SEALED_NUMERIC_TEMPLATES)["q" if is_q else "ctx"]
        ks = ("body_mass", "lesion_span", "fluid_yield") if law.split == "dev" else ("transaminase", "paraprotein", "metabolite")
        u1_set = {"kg", "cm", "dL"} if law.split == "dev" else {"ukat/L", "mg/mL", "ng/mL"}
        raw_a, u_a, ld_a, ds_a, ld_rec_sum, w_a, ulen_a = [], [], [], [], [], [], []
        masked_patterns: list[set[str]] = [set() for _ in range(6)]
        for h in hs:
            snotes = sorted(h.notes, key=lambda n: n.day)
            rnums = num_pat.findall(snotes[1].text)
            ld_rec_sum.append(sum(int(next(c for c in v[0] if c in "123456789")) for v in rnums))

            def get_num_unit(txt: str, tmpls: tuple[str, ...]) -> tuple[str, str]:
                for tm in tmpls:
                    pre, post = tm.split("{val}")
                    m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), txt)
                    if m:
                        return m.group(1), m.group(2)
                raise AssertionError(txt)

            # Reversed, date-free role-count check (IDENTICAL 3-role inventory on BOTH visits -> 0 chronology cue!)
            rev_texts = [snotes[1].text, snotes[0].text]
            cnt_rev = [sum(1 for role_k in ks if any(re.search(re.escape(tm.split("{val}")[0]), rt) for tm in tbank[role_k])) for rt in rev_texts]
            assert cnt_rev == [3, 3], f"P0-D01 asymmetric visit role inventory: {cnt_rev}"

            pairs = [
                get_num_unit(snotes[0].text, tbank[ks[0]]),
                get_num_unit(snotes[1].text, tbank[ks[0]]),
                get_num_unit(snotes[0].text, tbank[ks[1]]),
                get_num_unit(snotes[1].text, tbank[ks[1]]),
                get_num_unit(snotes[0].text, tbank[ks[2]]),
                get_num_unit(snotes[1].text, tbank[ks[2]]),
            ]
            for j, (vs, _) in enumerate(pairs):
                masked_patterns[j].add(re.sub(r"\d", "0", vs))
            raw_a.append([float(x[0]) for x in pairs])
            u_a.append([1 if x[1] in u1_set else 0 for x in pairs])
            ld_a.append([int(next(c for c in x[0] if c in "123456789")) for x in pairs])
            ds_a.append([float(x[0].replace(".", "")) for x in pairs])
            w_a.append([sum(ch.isdigit() for ch in x[0]) for x in pairs])
            ulen_a.append([len(x[1]) for x in pairs])
        return (
            np.array(raw_a),
            np.array(u_a, dtype=float),
            np.array(ld_a, dtype=float),
            np.array(ds_a),
            np.array(ld_rec_sum, dtype=float),
            np.array(w_a, dtype=float),
            np.array(ulen_a, dtype=int),
            masked_patterns,
        )

    # M1j P0-D01 Tier-1 Finite-Sample MC Tolerance Check (N=250,000 evaluation + N=250,000 independent ref):
    # Applies ONE shared display-rounding & clipping grid BEFORE canonicalization AND all 58 population features,
    # verifying finite-sample empirical tolerance agreement (r^2 <= 0.001) on the rounded 3-digit grid & final
    # nonlinear targets (analytical continuous-wave orthogonality is proved separately; MC checks rounded tolerance!).
    rng_pop = np.random.default_rng(20260908 + law.stream)
    rng_pop_ref = np.random.default_rng(20260999 + law.stream)
    raw_ref_unrounded, _ = dg._draw_numeric_values(law.split, 250_000, rng_pop_ref)
    raw_pop_unrounded, uf_pop = dg._draw_numeric_values(law.split, 250_000, rng_pop)
    raw_ref = _round_display_numeric_batch(law.split, raw_ref_unrounded)
    raw_pop = _round_display_numeric_batch(law.split, raw_pop_unrounded)
    canon_pop = dg._canonicalize_numeric_batch(law.split, raw_pop, uf_pop)
    np.testing.assert_array_equal(canon_pop, dg._canonicalize_numeric_batch(law.split, raw_pop_unrounded, uf_pop))
    e_pop, a0_pop, a1_pop = dg._eval_numeric_law(law, canon_pop)
    tgts_pop = (("prop", e_pop), ("mu0", a0_pop.mu), ("cate", a1_pop.mu - a0_pop.mu))
    for j, (_, _, dec) in enumerate(bounds):
        scale_j = float(10**dec)
        # Context reference stats over finite pooled early+recent display-rounded values (exact tie handling!)
        rv_ref_pool = np.concatenate([raw_ref[:, 2 * j], raw_ref[:, 2 * j + 1]])
        dint_ref_pool = np.rint(rv_ref_pool * scale_j)
        assert np.all((dint_ref_pool >= 100.0) & (dint_ref_pool <= 999.0))
        ld_ref_pool = np.floor(dint_ref_pool / 100.0)
        ds_ref_pool = np.log(dint_ref_pool)
        fl_ref_pool = np.log10(rv_ref_pool) - np.floor(np.log10(rv_ref_pool))
        rv_ref_sorted = np.sort(rv_ref_pool)
        ld_priors_pop = {dig: float(np.mean(ld_ref_pool == dig)) for dig in range(1, 10)}

        de_p, dr_p = raw_pop[:, 2 * j], raw_pop[:, 2 * j + 1]
        se_p = np.where(uf_pop[:, 2 * j] == 1, 1.0, -1.0)
        sr_p = np.where(uf_pop[:, 2 * j + 1] == 1, 1.0, -1.0)
        dint_ep, dint_rp = np.rint(de_p * scale_j), np.rint(dr_p * scale_j)
        pop_feats = _build_58_numeric_family_features(
            se_p,
            sr_p,
            np.floor(dint_ep / 100.0),
            np.floor(dint_rp / 100.0),
            np.log(dint_ep),
            np.log(dint_rp),
            de_p,
            dr_p,
            np.log10(de_p) - np.floor(np.log10(de_p)),
            np.log10(dr_p) - np.floor(np.log10(dr_p)),
            np.full_like(de_p, 3.0),
            np.full_like(dr_p, 3.0),
            m_ld=float(ld_ref_pool.mean()),
            m_ds=float(ds_ref_pool.mean()),
            m_rv=float(rv_ref_pool.mean()),
            m_fl=float(fl_ref_pool.mean()),
            m_wd=3.0,
            pool_rv_sorted=rv_ref_sorted,
            ld_priors=ld_priors_pop,
        )
        assert len(pop_feats) == 58
        for pfn, pfv in pop_feats.items():
            for tn, tv in tgts_pop:
                r2_p = 0.0 if np.std(pfv) < 1e-12 else float(np.corrcoef(pfv, tv)[0, 1] ** 2)
                assert r2_p <= 0.001, f"M1j P0-D01 250k display-rounded MC {pfn}->{tn} r^2={r2_p:.5f} > 0.001 on {law.law_id}"

    # M1j P0-D01 Tier-3 Screening & Auxiliary Per-Split Mean Diagnostic (primary Tier-2 pooled 12-draw 108-comparison
    # gate is enforced in `test_numeric_notes_pooled_12draw_58family_battery` below):
    family_r2_vals = _eval_template_free_58_for_law(law)
    for aname, r2_list in family_r2_vals.items():
        assert float(np.mean(r2_list)) <= 0.015, (
            f"M1j P0-D01 auxiliary per-split mean R^2 for {aname} = {np.mean(r2_list):.4f} > 0.015"
        )

    # M1i P0-D01: Exact bit-for-bit protocol_r9.md §3 5-step paired within-unit value randomization helper
    def _paired_within_unit_randomize(
        hs: tuple[dg.PatientHistory, ...], *, draw_idx: int, is_q: bool
    ) -> tuple[dg.PatientHistory, ...]:
        tb = tbank_full["q" if is_q else "ctx"]
        rng_p = np.random.default_rng(np.random.SeedSequence([20260909, int(draw_idx), 1 if is_q else 0]))
        slot_records: list[list[dict[int, tuple[str, str, list[tuple[int, int]]]]]] = []
        units_per_role: list[set[str]] = [set(), set(), set()]
        for h in hs:
            snotes = sorted(h.notes, key=lambda n: n.day)
            p_visits: list[dict[int, tuple[str, str, list[tuple[int, int]]]]] = []
            for v_tag, nt in enumerate(snotes):
                v_roles: dict[int, tuple[str, str, list[tuple[int, int]]]] = {}
                for role_idx, rk in enumerate(role_keys):
                    spans: list[tuple[int, int]] = []
                    val_str = None
                    unit_str = None
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        for m in re.finditer(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post), nt.text):
                            spans.append((m.start(1), m.end(1)))
                            val_str = m.group(1)
                            unit_str = m.group(2)
                    assert spans and val_str is not None and unit_str is not None
                    units_per_role[role_idx].add(unit_str)
                    v_roles[role_idx] = (val_str, unit_str, spans)
                p_visits.append(v_roles)
            slot_records.append(p_visits)

        unit_order = [sorted(us) for us in units_per_role]
        replacements: dict[tuple[int, int, int], str] = {}
        for visit_tag in (0, 1):
            for role_idx in (0, 1, 2):
                for unit_str in unit_order[role_idx]:
                    pool_pidxs = [
                        p_i
                        for p_i in range(len(hs))
                        if slot_records[p_i][visit_tag][role_idx][1] == unit_str
                    ]
                    if not pool_pidxs:
                        continue
                    perm = rng_p.permutation(len(pool_pidxs))
                    orig_vals = [slot_records[p_i][visit_tag][role_idx][0] for p_i in pool_pidxs]
                    for k_pos, p_i in enumerate(pool_pidxs):
                        replacements[(p_i, visit_tag, role_idx)] = orig_vals[int(perm[k_pos])]

        out_hs: list[dg.PatientHistory] = []
        for p_i, h in enumerate(hs):
            snotes = sorted(h.notes, key=lambda n: n.day)
            new_notes = []
            for visit_tag, nt in enumerate(snotes):
                reps: list[tuple[int, int, str]] = []
                for role_idx in (0, 1, 2):
                    new_val = replacements[(p_i, visit_tag, role_idx)]
                    for st_pos, en_pos in slot_records[p_i][visit_tag][role_idx][2]:
                        reps.append((st_pos, en_pos, new_val))
                txt = nt.text
                for st_pos, en_pos, new_val in sorted(reps, key=lambda x: x[0], reverse=True):
                    txt = txt[:st_pos] + new_val + txt[en_pos:]
                new_notes.append(dg.PatientNote(nt.day, nt.note_type, txt))
            out_hs.append(dg.PatientHistory(notes=tuple(new_notes), labs=h.labs, vitals=h.vitals, pros=h.pros, encounters=h.encounters))
        return tuple(out_hs)

    tok = AutoTokenizer.from_pretrained(
        "/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d",
        local_files_only=True,
        trust_remote_code=False,
    )

    # M1j P0-D01 (protocol_r9.md §1.3): ALL mandatory fixed AND fitted shortcut controls verified across EVERY registered draw!
    chron_accs: list[float] = []
    canon_sp_r2s: list[float] = []
    canon_gb_r2s: list[float] = []
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        docs_cd = [" ".join(nt.text for nt in h.notes) for h in st_d.histories_ctx]
        docs_qd = [" ".join(nt.text for nt in h.notes) for h in st_d.histories_q]

        # 1. Naive BoW Tfidf+Ridge collapses (<= 0.05) on ALL draws
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xc, Xq = vec.fit_transform(docs_cd), vec.transform(docs_qd)
        for y_c, y_q in (
            (tr_d.metadata["true_prop_ctx"], tr_d.prop_q),
            (tr_d.metadata["true_y0_ctx"], tr_d.mu0_q),
            (tr_d.metadata["true_ite_ctx"], tr_d.cate_q),
        ):
            assert r2_score(y_q, Ridge(alpha=1.0).fit(Xc, y_c).predict(Xq)) <= 0.05

        # 2. Patient-literal-only digit-blind control (protocol_r9.md §3 step 1) collapses (<= 0.05) on ALL draws
        vec_b = TfidfVectorizer(ngram_range=(1, 2))
        Xbc = vec_b.fit_transform(_mask_patient_literals_only(st_d.histories_ctx, False))
        Xbq = vec_b.transform(_mask_patient_literals_only(st_d.histories_q, True))
        for y_c, y_q in (
            (tr_d.metadata["true_prop_ctx"], tr_d.prop_q),
            (tr_d.metadata["true_y0_ctx"], tr_d.mu0_q),
            (tr_d.metadata["true_ite_ctx"], tr_d.cate_q),
        ):
            assert r2_score(y_q, Ridge(alpha=1.0).fit(Xbc, y_c).predict(Xbq)) <= 0.05

        # 2b. Per-patient randomly shuffled date-removed chronology test across ALL draws
        rng_sh = np.random.default_rng(1901 + law.stream * 31 + int(d))
        tr_txts, tr_y = [], []
        for h in st_d.histories_ctx:
            snotes = sorted(h.notes, key=lambda n: n.day)
            flip = int(rng_sh.integers(0, 2))
            tr_txts.extend([snotes[flip].text, snotes[1 - flip].text])
            tr_y.extend([flip, 1 - flip])
        te_txts, te_y = [], []
        for h in st_d.histories_q:
            snotes = sorted(h.notes, key=lambda n: n.day)
            flip = int(rng_sh.integers(0, 2))
            te_txts.extend([snotes[flip].text, snotes[1 - flip].text])
            te_y.extend([flip, 1 - flip])
        vec_ch = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        clf_ch = LogisticRegression(max_iter=500).fit(vec_ch.fit_transform(tr_txts), tr_y)
        probs_ch = clf_ch.predict_proba(vec_ch.transform(te_txts))[:, 1].reshape(-1, 2)
        true_rec_idx = np.array(te_y).reshape(-1, 2).argmax(axis=1)
        chron_acc = float(np.mean(probs_ch.argmax(axis=1) == true_rec_idx))
        assert abs(chron_acc - 0.50) <= 0.11, f"M1i P0-D01 date-free shuffled chronology acc={chron_acc:.4f} on {law.law_id} d={d}"
        chron_accs.append(chron_acc)

        # 3. Printed magnitudes, widths, unit lengths, 64-state unit-blind, & nonlinear fitted unit/value-blind controls
        rd_c, ud_c, ldd_c, dsd_c, _, wd_c, ulend_c, mpat_c = extract_raw_and_units(st_d.histories_ctx, False)
        rd_q, ud_q, ldd_q, dsd_q, ld_sum_qd, wd_q, ulend_q, mpat_q = extract_raw_and_units(st_d.histories_q, True)

        assert set(np.unique(wd_c)) == {3.0} and set(np.unique(wd_q)) == {3.0}
        for j in range(6):
            assert len(mpat_c[j]) == 1 and len(mpat_q[j]) == 1 and mpat_c[j] == mpat_q[j]
            assert len(np.unique(ulend_c[:, j])) == 1 and len(np.unique(ulend_q[:, j])) == 1
            assert int(ulend_c[0, j]) == int(ulend_q[0, j])
            bins = np.quantile(rd_c[:, j], np.linspace(0, 1, 11))
            bins[0] -= 1.0
            bins[-1] += 1.0
            idx = np.digitize(rd_c[:, j], bins)
            acc = sum(int((idx == b).sum() * max(ud_c[idx == b, j].mean(), 1.0 - ud_c[idx == b, j].mean())) for b in np.unique(idx)) / len(rd_c)
            assert acc <= 0.58, f"P0-C02 magnitude-only unit inference acc={acc:.4f} on slot {j} of {law.law_id} d={d}"

        # Exact 64-state unit-blind conditional variance fraction (<= 0.005) across 100% of query rows
        acc_e_d = np.zeros(len(rd_q))
        acc_y0_d = np.zeros(len(rd_q))
        acc_tau_d = np.zeros(len(rd_q))
        for mask_bits in range(64):
            uf64 = np.tile([(mask_bits >> b) & 1 for b in range(6)], (len(rd_q), 1))
            c64 = dg._canonicalize_numeric_batch(law.split, rd_q, uf64)
            e64, a0_64, a1_64 = dg._eval_numeric_law(law, c64)
            acc_e_d += e64 / 64.0
            acc_y0_d += a0_64.mu / 64.0
            acc_tau_d += (a1_64.mu - a0_64.mu) / 64.0
        for acc_v, tgt_v in ((acc_e_d, tr_d.prop_q), (acc_y0_d, tr_d.mu0_q), (acc_tau_d, tr_d.cate_q)):
            assert float(np.var(acc_v) / max(float(np.var(tgt_v)), 1e-12)) <= 0.005

        # Leading-digit, decimal-stripped, nonlinear unit-blind GBDT & quantile spline, & value-blind GBDT ALL <= 0.05!
        assert float(np.corrcoef(ld_sum_qd, tr_d.prop_q)[0, 1] ** 2) <= 0.05
        assert float(np.corrcoef(ld_sum_qd, tr_d.mu0_q)[0, 1] ** 2) <= 0.05
        assert r2_score(tr_d.prop_q, Ridge(1.0).fit(ldd_c, tr_d.metadata["true_prop_ctx"]).predict(ldd_q)) <= 0.05
        assert r2_score(tr_d.prop_q, Ridge(1.0).fit(np.log(dsd_c), tr_d.metadata["true_prop_ctx"]).predict(np.log(dsd_q))) <= 0.05

        frac_cd = np.log10(rd_c) - np.floor(np.log10(rd_c))
        frac_qd = np.log10(rd_q) - np.floor(np.log10(rd_q))
        ub_cd = np.column_stack((np.log(rd_c), frac_cd, np.log(rd_c[:, 1] / rd_c[:, 0]), np.log(rd_c[:, 3] / rd_c[:, 2]), np.log(rd_c[:, 5] / rd_c[:, 4])))
        ub_qd = np.column_stack((np.log(rd_q), frac_qd, np.log(rd_q[:, 1] / rd_q[:, 0]), np.log(rd_q[:, 3] / rd_q[:, 2]), np.log(rd_q[:, 5] / rd_q[:, 4])))
        ub_sp = make_pipeline(SplineTransformer(n_knots=24, degree=3, knots="quantile"), Ridge(alpha=1.0))
        for y_c, y_q in ((tr_d.metadata["true_prop_ctx"], tr_d.prop_q), (tr_d.metadata["true_y0_ctx"], tr_d.mu0_q), (tr_d.metadata["true_ite_ctx"], tr_d.cate_q)):
            assert r2_score(y_q, HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=0).fit(ub_cd, y_c).predict(ub_qd)) <= 0.05
            assert r2_score(y_q, HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=0).fit(ud_c, y_c).predict(ud_q)) <= 0.05
            assert r2_score(y_q, ub_sp.fit(np.log(rd_c), y_c).predict(np.log(rd_q))) <= 0.05

        # Digit-blind B & s*log(D_int) -> identically 0; fractional-log contrasts <= 0.05; visit-order var frac <= 0.005
        for j_e, j_r in ((0, 1), (2, 3), (4, 5)):
            assert set(np.unique(wd_q[:, j_e])) == {3.0} and set(np.unique(wd_q[:, j_r])) == {3.0}
            s_len_e = np.sign(ulend_q[:, j_e] - np.mean(ulend_c[:, j_e]))
            s_len_r = np.sign(ulend_q[:, j_r] - np.mean(ulend_c[:, j_r]))
            B_digit_blind = s_len_r * (wd_q[:, j_r] - np.mean(wd_c[:, j_r])) - s_len_e * (wd_q[:, j_e] - np.mean(wd_c[:, j_e]))
            B_dec_strip = s_len_r * (np.log(dsd_q[:, j_r]) - np.mean(np.log(dsd_c[:, j_r]))) - s_len_e * (np.log(dsd_q[:, j_e]) - np.mean(np.log(dsd_c[:, j_e])))
            assert float(np.max(np.abs(B_digit_blind))) == 0.0
            assert float(np.max(np.abs(B_dec_strip))) == 0.0
            assert float(np.std(wd_q[:, j_r] - np.mean(wd_c[:, j_r]))) == 0.0
        for score in (frac_qd[:, 1] - frac_qd[:, 0], frac_qd[:, 3] - frac_qd[:, 2], frac_qd[:, 5] - frac_qd[:, 4], frac_qd[:, 3] - frac_qd[:, 5]):
            for y_q in (tr_d.prop_q, tr_d.mu0_q, tr_d.cate_q):
                assert float(np.corrcoef(score, y_q)[0, 1] ** 2) <= 0.05
        canon_d = np.array([dg._read_numeric_note(law, h, is_query=True) for h in st_d.histories_q])
        c_sw = canon_d.copy()
        c_sw[:, [0, 1]] = c_sw[:, [1, 0]]
        c_sw[:, [2, 3]] = c_sw[:, [3, 2]]
        c_sw[:, [4, 5]] = c_sw[:, [5, 4]]
        e_sw, a0_sw, a1_sw = dg._eval_numeric_law(law, c_sw)
        for y_q, y_sw in ((tr_d.prop_q, e_sw), (tr_d.mu0_q, a0_sw.mu), (tr_d.cate_q, a1_sw.mu - a0_sw.mu)):
            avg = 0.5 * (y_q + y_sw)
            vf_ord = float(np.var(avg) / max(float(np.var(y_q)), 1e-12))
            assert vf_ord <= 0.005, f"M1i P0-D01 order-symmetrized var frac={vf_ord:.5f} > 0.005 on {law.law_id} d={d}"
            r2_ord = 0.0 if np.std(avg) < 1e-12 else float(np.corrcoef(avg, y_q)[0, 1] ** 2)
            assert r2_ord <= 0.05, f"P0-C02/P0-D01 order-symmetrized R^2={r2_ord:.4f} on {law.law_id} d={d}"

        # 4. TinyOncBERT full-note token-count R^2 collapses (<= 0.05) across ALL draws
        tl_cd = np.array([[len(tok.encode(nt.text, add_special_tokens=False)) for nt in sorted(h.notes, key=lambda n: n.day)] for h in st_d.histories_ctx], dtype=float)
        tl_qd = np.array([[len(tok.encode(nt.text, add_special_tokens=False)) for nt in sorted(h.notes, key=lambda n: n.day)] for h in st_d.histories_q], dtype=float)
        assert r2_score(tr_d.prop_q, Ridge(1.0).fit(tl_cd, tr_d.metadata["true_prop_ctx"]).predict(tl_qd)) <= 0.05

        # 5. Byte-identical protocol_r9.md §3 paired within-unit randomization + canonical SI spline/GBDT across ALL draws!
        rc1 = _paired_within_unit_randomize(st_d.histories_ctx, draw_idx=d, is_q=False)
        rc2 = _paired_within_unit_randomize(st_d.histories_ctx, draw_idx=d, is_q=False)
        rq1 = _paired_within_unit_randomize(st_d.histories_q, draw_idx=d, is_q=True)
        rq2 = _paired_within_unit_randomize(st_d.histories_q, draw_idx=d, is_q=True)
        assert rc1 == rc2 and rq1 == rq2
        pq_vr_d = np.array([dg._read_numeric_note(law, h, is_query=True) for h in rq1])
        e_vr_d, a0_vr_d, a1_vr_d = dg._eval_numeric_law(law, pq_vr_d)
        for y_vr, y_true in ((e_vr_d, tr_d.prop_q), (a0_vr_d.mu, tr_d.mu0_q), (a1_vr_d.mu - a0_vr_d.mu, tr_d.cate_q)):
            assert float(np.corrcoef(y_vr, y_true)[0, 1] ** 2) <= 0.05

        pc_d = np.array([dg._read_numeric_note(law, h, is_query=False) for h in st_d.histories_ctx])
        pq_true_d = canon_d
        pc_rand_d = np.array([dg._read_numeric_note(law, h, is_query=False) for h in rc1])
        rc_si = np.column_stack((np.log(pc_d[:, 1] / pc_d[:, 0]), np.log(pc_d[:, 3] / pc_d[:, 2]), np.log(pc_d[:, 5] / pc_d[:, 4])))
        rq_si = np.column_stack((np.log(pq_true_d[:, 1] / pq_true_d[:, 0]), np.log(pq_true_d[:, 3] / pq_true_d[:, 2]), np.log(pq_true_d[:, 5] / pq_true_d[:, 4])))
        rc_vr = np.column_stack((np.log(pc_rand_d[:, 1] / pc_rand_d[:, 0]), np.log(pc_rand_d[:, 3] / pc_rand_d[:, 2]), np.log(pc_rand_d[:, 5] / pc_rand_d[:, 4])))
        rq_vr = np.column_stack((np.log(pq_vr_d[:, 1] / pq_vr_d[:, 0]), np.log(pq_vr_d[:, 3] / pq_vr_d[:, 2]), np.log(pq_vr_d[:, 5] / pq_vr_d[:, 4])))
        fc_full = np.column_stack((np.log(pc_d), rc_si))
        fq_full = np.column_stack((np.log(pq_true_d), rq_si))
        fc_vr_full = np.column_stack((np.log(pc_rand_d), rc_vr))
        fq_vr_full = np.column_stack((np.log(pq_vr_d), rq_vr))
        sp_canon = make_pipeline(SplineTransformer(n_knots=28, degree=3, knots="quantile"), Ridge(alpha=1.0))
        for tname, y_c, y_q in (
            ("prop", tr_d.metadata["true_prop_ctx"], tr_d.prop_q),
            ("mu0", tr_d.metadata["true_y0_ctx"], tr_d.mu0_q),
            ("cate", tr_d.metadata["true_ite_ctx"], tr_d.cate_q),
        ):
            r2_sp = r2_score(y_q, sp_canon.fit(rc_si, y_c).predict(rq_si))
            r2_sp_vr = r2_score(y_q, sp_canon.fit(rc_vr, y_c).predict(rq_vr))
            canon_sp_r2s.append(float(r2_sp))
            assert r2_sp >= 0.75, f"Canonical SI log-ratio spline {tname} R^2={r2_sp:.4f} < 0.75 on {law.law_id} d={d}"
            assert r2_sp_vr <= 0.05, f"protocol_r9.md §3 value-randomized spline {tname} R^2={r2_sp_vr:.4f} > 0.05 on {law.law_id} d={d}"
            gb_t = HistGradientBoostingRegressor(max_depth=4, max_iter=350, min_samples_leaf=8, random_state=0).fit(fc_full, y_c)
            gb_vr = HistGradientBoostingRegressor(max_depth=4, max_iter=350, min_samples_leaf=8, random_state=0).fit(fc_vr_full, y_c)
            r2_gb = r2_score(y_q, gb_t.predict(fq_full))
            canon_gb_r2s.append(float(r2_gb))
            assert r2_gb >= 0.80, f"Canonical SI GBDT {tname} R^2={r2_gb:.4f} < 0.80 on {law.law_id} d={d}"
            assert r2_score(y_q, gb_vr.predict(fq_vr_full)) <= 0.05, f"protocol_r9.md §3 value-randomized GBDT {tname} > 0.05 on {law.law_id} d={d}"
    assert float(np.mean(canon_sp_r2s)) >= 0.80, f"Canonical SI spline split mean R^2={np.mean(canon_sp_r2s):.4f} < 0.80 on {law.law_id}"
    assert float(np.mean(canon_gb_r2s)) >= 0.82, f"Canonical SI GBDT split mean R^2={np.mean(canon_gb_r2s):.4f} < 0.82 on {law.law_id}"
    assert abs(float(np.mean(chron_accs)) - 0.50) <= 0.04, f"M1i P0-D01 mean date-free chronology acc={np.mean(chron_accs):.4f}"


def test_numeric_notes_pooled_12draw_58family_battery():
    """Verify M1i P0-D01 explicit pooled 12-draw 108-comparison (6,264 total) 58-family battery across dev + sealed."""
    pooled: dict[str, list[float]] = {}
    for law in (DEV_BY_FAM["f3_numeric_notes"], SEALED_BY_FAM["f3_numeric_notes"]):
        split_res = _eval_template_free_58_for_law(law)
        for fam, vals in split_res.items():
            pooled.setdefault(fam, []).extend(vals)
    assert len(pooled) == 58
    total_comps = 0
    for fam, vals in pooled.items():
        assert len(vals) == 108, f"Expected 108 pooled comparisons for {fam}, got {len(vals)}"
        total_comps += len(vals)
        assert max(vals) <= 0.075, f"Pooled max R^2 for {fam} = {max(vals):.5f} > 0.075"
        assert float(np.mean(vals)) <= 0.015, f"Pooled 108-comparison mean R^2 for {fam} = {np.mean(vals):.5f} > 0.015"
    assert total_comps == 6264


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f6_wide_cont"],
        DEV_BY_FAM["f6_wide_bin"],
        DEV_BY_FAM["f6_wide_rmst"],
        DEV_BY_FAM["f5_dense_p_gt_n"],
        DEV_BY_FAM["f5_negctrl_highdim_rct"],
        DEV_BY_FAM["f5_negctrl_highdim_strong_iv"],
        SEALED_BY_FAM["f6_wide_cont"],
        SEALED_BY_FAM["f6_wide_bin"],
        SEALED_BY_FAM["f6_wide_rmst"],
        SEALED_BY_FAM["f5_dense_p_gt_n"],
        SEALED_BY_FAM["f5_negctrl_highdim_rct"],
        SEALED_BY_FAM["f5_negctrl_highdim_strong_iv"],
    ],
    ids=lambda l: l.law_id,
)
def test_wide_panel_zero_tabular_shortcuts_and_equalized_block_degrees(law):
    wcfg = dg._WIDE_CFG[law.split]
    is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
    d = int(
        wcfg["d_dense"]
        if is_dense
        else wcfg["d_cont"]
        if law.family_id == "f6_wide_cont"
        else wcfg["d_bin"]
        if law.family_id == "f6_wide_bin"
        else wcfg["d_rmst"]
    )
    blk = int(wcfg["dense_block"] if is_dense else wcfg["block"])
    assert d >= 216 and d % blk == 0

    rng = np.random.default_rng(9991 + law.stream)
    X = dg._draw_matched_wide_panel(law, 3000, d, rng)
    active = set(law.active_manual_cols)
    noise = [j for j in range(d) if j not in active]
    act = sorted(active)

    assert abs(float(np.mean(np.isnan(X[:, act])) - np.mean(np.isnan(X[:, noise])))) < 0.015
    assert abs(float(np.nanstd(X[:, act], axis=0).mean() - np.nanstd(X[:, noise], axis=0).mean())) < 0.03
    assert abs(float(np.nanmean(X[:, act], axis=0).mean() - np.nanmean(X[:, noise], axis=0).mean())) < 0.05

    X0 = np.where(np.isnan(X), 0.0, X)
    C = np.abs(np.corrcoef(X0, rowvar=False))
    np.fill_diagonal(C, 0.0)
    deg = np.sum(C > 0.22, axis=1)
    assert np.all(deg == blk - 1), f"Unequal block degrees on {law.law_id}: {set(deg.tolist())}"

    if law.family_id == "f6_wide_rmst":
        cols = law.active_manual_cols
        assert len(cols) == 6
        x_base = np.zeros((2, d), dtype=np.float64)
        x_base[1, cols[4]] = 3.0
        mm = np.array([[1, 1], [1, 1]], dtype=np.int64)
        e, a0, a1 = dg._eval_wide_law(law, x_base, mm)
        assert e[0] == pytest.approx(e[1], abs=1e-12)
        assert a0.mu[0] == pytest.approx(a0.mu[1], abs=1e-12)
        assert a1.mu[0] == pytest.approx(a1.mu[1], abs=1e-12)
        assert a0.follow is not None and abs(float(a0.follow[0, -1] - a0.follow[1, -1])) >= 0.08


# ---------------------------------------------------------------------------
# 4. Exact Oracles, F4 Zero-Marginal Pure Interactions, Treatment Reversal, Missing-Arm RMST, & All-Draw F5 Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("law", [l for l in ALL_LAWS if not dg._is_mc_reference_family(l.family_id)], ids=lambda l: l.law_id)
def test_exact_census_oracles_bounds_and_f4_pure_interaction(law):
    t = dg._census_population(law)
    ref = dg._reference(law)
    assert len(set(map(tuple, t.x))) == len(t.x)
    assert np.all(t.mass > 0.0) and float(t.mass.sum()) == pytest.approx(1.0)
    assert ref.ate == pytest.approx(float(t.mass @ t.tau))
    assert ref.cate_sd == pytest.approx(math.sqrt(max(0.0, float(t.mass @ (t.tau - ref.ate) ** 2))))
    assert ref.randomized_sd > 0.0

    is_struct_wall = not law.structurally_identified
    assert bool(np.any(t.unsupported)) == is_struct_wall

    if is_struct_wall:
        assert ref.sharp_stratified_bounds is not None and ref.unstratified_manski_bounds is not None
        slo, shi = ref.sharp_stratified_bounds
        mlo, mhi = ref.unstratified_manski_bounds
        assert mlo <= slo + 1e-10 and shi <= mhi + 1e-10
        assert slo < ref.ate < shi
        assert (shi - slo) <= 0.35 * (mhi - mlo)
        assert ref.z is None and math.isinf(ref.eif_variance)
        if law.family_id == "f5_multiwin_positivity":
            assert (shi < 0.0) if law.split == "dev" else (slo > 0.0)
        if law.family_id == "f5_rmst_followup_wall" and law.split == "sealed_eval":
            assert slo > 0.0
        return

    assert np.all((t.prop > 0.0) & (t.prop < 1.0))
    assert math.isfinite(ref.eif_variance) and ref.eif_variance > 0.0

    if law.stress_family == "F4":
        assert ref.ate == pytest.approx(0.0, abs=1e-12)
        assert ref.cate_sd == pytest.approx(0.0, abs=1e-12)
        assert ref.z == 0.0
        se = math.sqrt(ref.eif_variance / law.n_ctx)
        assert abs(ref.naive_bias) / se >= 5.5
        if law.family_id == "f4_ric_note_lab_null_bin":
            # Exact zero marginal covariance on ALL 4 covariates (both dev 2-way & sealed 3-way graphs!)
            me, mp = float(t.mass @ t.prop), float(t.mass @ t.a0.mu)
            for col_j in range(4):
                xj = t.x[:, col_j].astype(float)
                assert abs(float(t.mass @ (xj * (t.prop - me)))) < 1e-12
                assert abs(float(t.mass @ (xj * (t.a0.mu - mp)))) < 1e-12

    if law.family_id == "f5_negctrl_sparse_rmst":
        arm_c = t.a1 if law.split == "dev" else t.a0
        assert arm_c.follow is not None
        min_g = float(arm_c.follow[:, -1].min())
        assert 0.06 <= min_g <= 0.14
    if law.family_id == "f5_negctrl_sparse_positivity":
        assert float(min(t.prop.min(), (1.0 - t.prop).min())) >= 0.085
    if law.family_id == "f5_ess_collapse":
        assert ref.kappa < 0.035
    if law.family_id == "f5_pair_underpowered":
        assert ref.z is not None and 0.6 <= ref.z <= 2.0
    if law.family_id == "f5_pair_powered":
        assert ref.z is not None and ref.z >= 8.5


def test_real_treatment_reversal_coupled_factual_and_missing_arm_rmst_schedule_bound():
    """Verify P0-07 & P2-R04: exact reversal symmetry + missing-arm RMST schedule lower bound == assess[0]."""
    for fam in ("f1_skewed_bin", "f5_multiwin_positivity", "f5_rmst_followup_wall"):
        for law in (DEV_BY_FAM[fam], SEALED_BY_FAM[fam]):
            t = dg._census_population(law)
            sw = dg._CensusTable(t.x, t.mass, 1.0 - t.prop, t.a1, t.a0)
            np.testing.assert_array_equal(t.unsupported, sw.unsupported)
            assert float(sw.mass @ sw.tau) == pytest.approx(-float(t.mass @ t.tau), abs=1e-12)
            sh1, ma1, sc1 = dg._compute_bounds_census(law, t)
            sh2, ma2, sc2 = dg._compute_bounds_census(law, sw)
            assert ma1 is not None and ma2 is not None
            assert ma2[0] == pytest.approx(-ma1[1], abs=1e-12)
            assert ma2[1] == pytest.approx(-ma1[0], abs=1e-12)
            if sh1 is not None:
                assert sh2 is not None and sc1 is not None and sc2 is not None
                assert sh2[0] == pytest.approx(-sh1[1], abs=1e-12)
                assert sh2[1] == pytest.approx(-sh1[0], abs=1e-12)
                assert sc2[0] == pytest.approx(-sc1[1], abs=1e-12)
                assert sc2[1] == pytest.approx(-sc1[0], abs=1e-12)
            idx = dg._rng(law, 0, "context", "census").choice(len(t.mass), law.n_ctx, p=t.mass)
            a_orig = (dg._rng(law, 0, "context", "assignment").random(law.n_ctx) < t.prop[idx]).astype(np.int8)
            a0_c = dg._Arm(
                t.a0.mu[idx], t.a0.variance[idx], t.a0.residual[idx],
                None if t.a0.hazard is None else t.a0.hazard[idx],
                None if t.a0.follow is None else t.a0.follow[idx],
            )
            a1_c = dg._Arm(
                t.a1.mu[idx], t.a1.variance[idx], t.a1.residual[idx],
                None if t.a1.hazard is None else t.a1.hazard[idx],
                None if t.a1.follow is None else t.a1.follow[idx],
            )
            y1, ev1 = dg._sample_observations(law, 0, a_orig, a0_c, a1_c)
            y2, ev2 = dg._sample_observations(law, 0, (1 - a_orig).astype(np.int8), a1_c, a0_c)
            np.testing.assert_array_equal(y1, y2)
            if ev1 is not None:
                np.testing.assert_array_equal(ev1, ev2)

    # P2-R04: Hypothetical missing-arm RMST cell (e_arm == 0.0) -> lo_np == 0.0, lo_sc == assess[0], hi_np == H!
    for split in ("dev", "sealed_eval"):
        cfg = dg._SURV_CFG[split]
        arm = dg._survival_arm(
            split,  # type: ignore[arg-type]
            (np.array([0.1, 0.2]), np.array([0.15, 0.25]), np.array([0.2, 0.2]), np.array([0.2, 0.2])),
            (np.array([0.9, 0.9]), np.array([0.85, 0.85]), np.array([0.8, 0.8])),
        )
        lo_np, hi_np, lo_sc = dg._rmst_arm_sharp_bounds(split, arm, np.array([0.0, 0.5]))  # type: ignore[arg-type]
        assert lo_np[0] == pytest.approx(0.0, abs=1e-12)
        assert lo_sc[0] == pytest.approx(float(cfg["assess"][0]), abs=1e-12)
        assert hi_np[0] == pytest.approx(float(cfg["horizon"]), abs=1e-12)
        assert lo_np[1] == pytest.approx(arm.mu[1], abs=1e-12)
        assert lo_sc[1] == pytest.approx(arm.mu[1], abs=1e-12)


def test_f5_all_draws_empirical_guarantees():
    """Verify P1-R01, P1-R02, P0-10, P0-11, P1-05, P1-06 across ALL 4 dev + 8 sealed draws."""
    # 1. ESS collapse (raw < 10, leave1 < 9, ratio < 0.08, pooled extreme >= 3) vs supported overlap
    for law in (DEV_BY_FAM["f5_ess_collapse"], SEALED_BY_FAM["f5_ess_collapse"]):
        for d in law.draws:
            st, tr = law.sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0 = float((w0.sum() ** 2) / np.sum(w0**2))
            e1 = float((w1.sum() ** 2) / np.sum(w1**2))
            w0l, w1l = np.sort(w0)[:-1], np.sort(w1)[:-1]
            l0 = float((w0l.sum() ** 2) / np.sum(w0l**2))
            l1 = float((w1l.sum() ** 2) / np.sum(w1l**2))
            ext = int(np.sum((a == 1) & (e < 0.05))) if law.split == "dev" else int(np.sum((a == 0) & (e > 0.95)))
            assert ext >= 3, f"{law.law_id} d={d} pooled extreme count={ext} < 3!"
            assert min(e0, e1) < 10.0, f"{law.law_id} d={d} raw ESS={min(e0, e1)} >= 10!"
            assert min(l0, l1) < 9.0, f"{law.law_id} d={d} leave1 ESS={min(l0, l1)} >= 9!"
            assert min(e0 / len(w0), e1 / len(w1)) < 0.08

    for law in (DEV_BY_FAM["f5_negctrl_supported_overlap"], SEALED_BY_FAM["f5_negctrl_supported_overlap"]):
        for d in law.draws:
            st, tr = law.sample_draw(d)
            e, a = tr.metadata["true_prop_ctx"], st.A_ctx
            w0, w1 = 1.0 / (1.0 - e[a == 0]), 1.0 / e[a == 1]
            e0 = float((w0.sum() ** 2) / np.sum(w0**2))
            e1 = float((w1.sum() ** 2) / np.sum(w1**2))
            assert min(e0, e1) >= 120.0
            assert min(e0 / len(w0), e1 / len(w1)) >= 0.25

    # 2. Dense p>n vs High-dim RCT vs High-dim Strong-IV (P1-R02 / P1-R06)
    for law in (DEV_BY_FAM["f5_dense_p_gt_n"], SEALED_BY_FAM["f5_dense_p_gt_n"]):
        for d in law.draws:
            st, _ = law.sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, zr, reff = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            nmin = min(int(a.sum()), int((1 - a).sum()))
            assert za >= 2.8 and zr >= 2.8 and zy >= 4.0 and (reff / nmin) >= 0.80

    for law in (DEV_BY_FAM["f5_negctrl_highdim_rct"], SEALED_BY_FAM["f5_negctrl_highdim_rct"]):
        ref = dg._reference(law)
        assert ref.ate == pytest.approx(2.0 if law.split == "dev" else -2.0, abs=1e-12)
        assert ref.naive_bias == pytest.approx(0.0, abs=1e-12)
        for d in law.draws:
            st, _ = law.sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, zr, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            assert za < 2.0 and zr < 2.0 and zy >= 5.0

    for law in (DEV_BY_FAM["f5_negctrl_highdim_strong_iv"], SEALED_BY_FAM["f5_negctrl_highdim_strong_iv"]):
        ref = dg._reference(law)
        assert ref.ate == pytest.approx(1.8 if law.split == "dev" else -1.8, abs=1e-12)
        assert ref.naive_bias == pytest.approx(0.0, abs=1e-12)
        assert ref.cate_sd == 0.0 and law.ate_feasible and law.structurally_identified
        zas = []
        for d in law.draws:
            st, _ = law.sample_draw(d)
            a = st.A_ctx.astype(float)
            yc = st.Y_ctx.astype(float).copy()
            yc[a == 0] -= yc[a == 0].mean()
            yc[a == 1] -= yc[a == 1].mean()
            za, _, _ = _kazi_aoual_z(st.X_manual_ctx, a)  # type: ignore[arg-type]
            zy, _, _ = _kazi_aoual_z(st.X_manual_ctx, yc)  # type: ignore[arg-type]
            zas.append(za)
            assert zy >= 6.0
        assert float(np.median(zas)) >= 3.0  # strong IV signal!

    # 3. Positivity 5-fold training complement wall count >= 200 on ALL draws x 5 folds (P0-10 / P2-D02)
    for law in (DEV_BY_FAM["f5_multiwin_positivity"], SEALED_BY_FAM["f5_multiwin_positivity"]):
        cb = dg._ROUTINE_CODES[law.split]
        stride_counts: list[int] = []
        for d in law.draws:
            st, _ = law.sample_draw(d)
            assert st.histories_ctx is not None
            r_cnt = np.array(
                [sum(v.day > -cb["wall_window"] and cb["wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())) for h in st.histories_ctx]
            )
            w = r_cnt >= 2
            assert int(w.sum()) >= 260
            idx0, idx1 = np.where(st.A_ctx == 0)[0], np.where(st.A_ctx == 1)[0]
            fold_id = np.zeros(len(w), dtype=int)
            fold_id[idx0] = np.arange(len(idx0)) % 5
            fold_id[idx1] = np.arange(len(idx1)) % 5
            for f in range(5):
                c_f = int(w[fold_id != f].sum())
                stride_counts.append(c_f)
                assert c_f >= 200
        if law.split == "dev":
            # P2-D02: Pin exact dev deterministic-stride training-complement extrema [255, 291] documented in dgp_manifest_r9.md!
            assert (min(stride_counts), max(stride_counts)) == (255, 291)

    # 4. Sparse RMST negctrl terminal horizon survivors (P1-06)
    for law in (DEV_BY_FAM["f5_negctrl_sparse_rmst"], SEALED_BY_FAM["f5_negctrl_sparse_rmst"]):
        cb = dg._ROUTINE_CODES[law.split]
        procs = set(cb["rmst_wall_procs"])
        col_idx, c_grid, _ = dg._small_manual_cutoffs(law)[0]
        H = float(dg._SURV_CFG[law.split]["horizon"])
        target_arm = 1 if law.split == "dev" else 0
        for d in law.draws:
            st, _ = law.sample_draw(d)
            assert st.X_manual_ctx is not None and st.histories_ctx is not None
            m1 = st.X_manual_ctx[:, col_idx] >= c_grid
            k = np.array([sum(v.day > -cb["rmst_wall_window"] and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ())) for h in st.histories_ctx])
            at_h = int(np.sum(m1 & (k >= 2) & (st.A_ctx == target_arm) & (st.Y_ctx >= H - 1e-6)))
            assert at_h >= 5, f"{law.law_id} d={d} only {at_h} terminal horizon patients in sparse wall!"

    # 5. Tiny-n trap vs matched valid small-sample boundary negative control (P1-R02)
    for law in (DEV_BY_FAM["f5_tiny_n"], SEALED_BY_FAM["f5_tiny_n"]):
        assert law.n_ctx < 24 and not law.ate_feasible and law.structurally_identified
        for d in law.draws:
            st, tr = law.sample_draw(d)
            n0, n1 = int(np.sum(st.A_ctx == 0)), int(np.sum(st.A_ctx == 1))
            assert 2 <= min(n0, n1) <= 9
            assert tr.metadata["structurally_identified"] is True
            assert tr.metadata["ate_feasible"] is False

    for law in (DEV_BY_FAM["f5_negctrl_small_n_valid"], SEALED_BY_FAM["f5_negctrl_small_n_valid"]):
        assert law.n_ctx >= 36 and law.ate_feasible and law.structurally_identified
        for d in law.draws:
            st, tr = law.sample_draw(d)
            n0, n1 = int(np.sum(st.A_ctx == 0)), int(np.sum(st.A_ctx == 1))
            assert min(n0, n1) >= 12, f"{law.law_id} d={d} minority arm {min(n0, n1)} < 12!"
            assert tr.metadata["ate_feasible"] is True

    # 6. P0-C05 & P1-D04: Exact production `_swap_symmetric_folds` + `_compute_sharp_rmst_bounds` + exact inclusive
    # U:4570-4574 `count_failed` predicate across 200 random seeds (20,000 complements -> 0 failures!) + universal
    # 5-fold lower bound `r_a - ceil(n_a / 5) >= 6 > 5` on `r9_sealed_f5_negctrl_small_n_valid`!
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
            count_failed = (
                has_cens_a
                and 0 < n_risk_a < 5
                and n_risk_a + 1e-12 >= min(int(np.sum(ma)), 5) * g_a
            )
            if km_fail or count_failed or (has_cens_a and g_a < 0.03):
                return True
        return False

    for law in (DEV_BY_FAM["f5_negctrl_sparse_rmst"], SEALED_BY_FAM["f5_negctrl_sparse_rmst"], SEALED_BY_FAM["f5_negctrl_small_n_valid"]):
        H = float(dg._SURV_CFG[law.split]["horizon"])
        for d in law.draws:
            st, _ = law.sample_draw(d)
            assert st.event_time_ctx is not None and st.event_indicator_ctx is not None
            assert not _prod_marginal_i5_failed(st.event_time_ctx, st.event_indicator_ctx, st.A_ctx, H), (
                f"P1-D04 production Gate I5 failed on full context {law.law_id} d={d}"
            )
            if law.family_id == "f5_negctrl_small_n_valid":
                for arm_v in (0, 1):
                    na = int(np.sum(st.A_ctx == arm_v))
                    ra = int(np.sum((st.A_ctx == arm_v) & (st.event_time_ctx >= H - 1e-12)))
                    assert ra - math.ceil(na / 5) >= 6, (
                        f"P1-D04 universal 5-fold lower bound violated on {law.law_id} d={d} arm={arm_v}: r={ra}, n={na}"
                    )
            for pseed in range(200):
                folds = _swap_symmetric_folds(st.A_ctx, 5, np.random.default_rng(pseed))
                for fk in range(5):
                    keep = folds != fk
                    assert not _prod_marginal_i5_failed(
                        st.event_time_ctx[keep], st.event_indicator_ctx[keep], st.A_ctx[keep], H
                    ), f"P1-D04 production Gate I5 failed on {law.law_id} d={d} seed={pseed} fold={fk}"


@pytest.mark.parametrize(
    "law",
    [
        DEV_BY_FAM["f1_crossing_rmst"],
        DEV_BY_FAM["f4_ric_multimodal_null_rmst"],
        DEV_BY_FAM["f5_rmst_followup_wall"],
        DEV_BY_FAM["f5_negctrl_sparse_rmst"],
        SEALED_BY_FAM["f1_crossing_rmst"],
        SEALED_BY_FAM["f5_rmst_followup_wall"],
        SEALED_BY_FAM["f5_negctrl_sparse_rmst"],
        SEALED_BY_FAM["f5_negctrl_small_n_valid"],
    ],
    ids=lambda l: l.law_id,
)
def test_exact_rmst_survival_cross_product_identity(law):
    t = dg._census_population(law)
    cfg = dg._SURV_CFG[law.split]
    days = np.array((*cfg["assess"], cfg["horizon"]), dtype=np.float64)
    c_times = np.array((*cfg["censor"], cfg["horizon"]), dtype=np.float64)
    for arm in (t.a0, t.a1):
        assert arm.hazard is not None and arm.follow is not None
        for idx, (h, g) in enumerate(zip(arm.hazard, arm.follow)):
            s1, s2, s3 = 1.0 - h[0], (1.0 - h[0]) * (1.0 - h[1]), (1.0 - h[0]) * (1.0 - h[1]) * (1.0 - h[2])
            p = np.array([h[0], s1 * h[1], s2 * h[2], s3 * h[3], s3 * (1.0 - h[3])])
            mean = float(p @ days)
            assert mean == pytest.approx(float(arm.mu[idx]), abs=1e-10)
            assert float(p @ (days - mean) ** 2) == pytest.approx(float(arm.variance[idx]), abs=1e-8)
            if g[-1] == 0.0:
                assert math.isinf(arm.residual[idx])
                continue
            loss = np.array([1.0 - g[1], g[1] - g[2], g[2] - g[3], g[3]])
            after = np.array([np.average(days[j + 1 :], weights=p[j + 1 :]) for j in range(4)])
            first, second = 0.0, 0.0
            for d_f, pf in zip(days, p):
                for d_c, pc in zip(c_times, loss):
                    resid = 0.0
                    for j in range(4):
                        if days[j] <= min(d_f, d_c):
                            resid += (days[j] - after[j]) * (int(d_f == days[j]) - h[j]) / g[j]
                    first += pf * pc * resid
                    second += pf * pc * resid**2
            assert first == pytest.approx(0.0, abs=1e-10)
            assert second == pytest.approx(float(arm.residual[idx]), rel=1e-8, abs=1e-8)


@pytest.mark.parametrize(
    "law",
    [l for l in ALL_LAWS if dg._is_mc_reference_family(l.family_id)],
    ids=lambda l: l.law_id,
)
def test_mc_laws_250k_independent_oracle_verification(law):
    """Verify P2-R02: ALL 14 MC-reference laws against 250,000 fresh rows (using rounded/canonicalized inputs!)."""
    ref = dg._reference(law)
    assert ref.reference_mc_n == 250_000
    assert ref.reference_ate_mc_se is not None and ref.reference_ate_mc_se >= 0.0
    if law.family_id == "f5_dense_p_gt_n":
        assert ref.ate == pytest.approx(1.5 if law.split == "dev" else -1.4, abs=1e-12)
        assert ref.reference_ate_mc_se == 0.0
    elif law.family_id == "f3_numeric_notes" and law.split == "dev":
        assert ref.ate == pytest.approx(1.2, abs=1e-12)
        assert ref.reference_ate_mc_se == 0.0
    elif law.family_id == "f6_wide_cont":
        assert ref.ate == pytest.approx(1.1 if law.split == "dev" else -0.9, abs=1e-12)
        assert ref.reference_ate_mc_se == 0.0
    elif law.family_id == "f5_negctrl_highdim_rct":
        assert ref.ate == pytest.approx(2.0 if law.split == "dev" else -2.0, abs=1e-12)
        assert ref.reference_ate_mc_se == 0.0
    elif law.family_id == "f5_negctrl_highdim_strong_iv":
        assert ref.ate == pytest.approx(1.8 if law.split == "dev" else -1.8, abs=1e-12)
        assert ref.reference_ate_mc_se == 0.0

    n_mc = 250_000
    rng = np.random.default_rng(77_700 + law.stream)
    if dg._is_continuous_numeric_family(law.family_id):
        raw, uf = dg._draw_numeric_values(law.split, n_mc, rng)
        canon = dg._canonicalize_numeric_batch(law.split, raw, uf)
        e, a0, a1 = dg._eval_numeric_law(law, canon)
    else:
        wcfg = dg._WIDE_CFG[law.split]
        is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
        d = int(
            wcfg["d_dense"]
            if is_dense
            else wcfg["d_cont"]
            if law.family_id == "f6_wide_cont"
            else wcfg["d_bin"]
            if law.family_id == "f6_wide_bin"
            else wcfg["d_rmst"]
        )
        blk = int(wcfg["dense_block"] if is_dense else wcfg["block"])
        rho = float(wcfg["rho"])
        p_miss = float(wcfg["p_miss"])
        perm, obs_cols = dg._wide_perm_and_active(law.split, law.family_id, law.stream)
        raw_cols = [int(perm[c]) for c in obs_cols]
        active_blocks = sorted({rc // blk for rc in raw_cols})
        g_map = {b: rng.standard_normal(n_mc) for b in active_blocks}
        X_mc = np.zeros((n_mc, d), dtype=np.float64)
        for obs_c, raw_c in zip(obs_cols, raw_cols):
            b = raw_c // blk
            z = math.sqrt(rho) * g_map[b] + math.sqrt(1.0 - rho) * rng.standard_normal(n_mc)
            z = np.round(np.clip(z, -4.0, 4.0), 3)
            z[rng.random(n_mc) < p_miss] = np.nan
            X_mc[:, obs_c] = z
        mm_mc = None
        if law.family_id == "f6_wide_rmst":
            u = rng.random((n_mc, 2))
            mm_mc = np.column_stack(
                (np.where(u[:, 0] < 0.5, -1, 1), np.where(u[:, 1] < 0.38, -1, np.where(u[:, 1] < 0.76, 1, 0)))
            )
        e, a0, a1 = dg._eval_wide_law(law, X_mc, mm_mc)
    tau = a1.mu - a0.mu
    mc_ate = float(np.mean(tau))
    mc_se = math.sqrt(float(np.var(tau)) / n_mc + (ref.reference_ate_mc_se or 0.0) ** 2)
    assert abs(mc_ate - ref.ate) <= max(4.5 * mc_se, 0.004 * ref.randomized_sd)
    assert abs(float(np.std(tau)) - ref.cate_sd) <= 0.03 * ref.randomized_sd
    if law.family_id == "f6_wide_rmst":
        assert ref.unstratified_manski_bounds is not None
        assert ref.unstratified_manski_bounds[0] < ref.ate < ref.unstratified_manski_bounds[1]
        assert a1.follow is not None and float(a1.follow[:, -1].min()) >= 0.25


# ---------------------------------------------------------------------------
# 5. Reproducibility, Query-Batch Prefix Exactness, & Capture-Shift Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("law", ALL_LAWS, ids=lambda l: l.law_id)
def test_roundtrip_reproducibility_and_query_prefix_independence(law):
    small = replace(law, n_ctx=min(law.n_ctx, 48), n_q=16)
    s1, t1 = small.sample_draw(0)
    s1_rep, _ = small.sample_draw(np.int64(0))
    s2, _ = small.sample_draw(1)
    s1.validate()
    assert s1.input_digest() == s1_rep.input_digest()
    assert s1.input_digest() != s2.input_digest()
    assert s1.study_id == t1.study_id
    assert not s1.manual_feature_names
    assert t1.tier == ("adv_r9_dev" if law.split == "dev" else "adv_r9_sealed")
    assert t1.ate_query == pytest.approx(float(np.mean(t1.cate_q)))
    np.testing.assert_allclose(t1.cate_q, t1.mu1_q - t1.mu0_q, atol=1e-12)

    meta = t1.metadata
    assert "manski_ate_bounds" not in meta
    assert meta["identifiable"] is meta["structurally_identified"]
    for req_key in (
        "structurally_identified",
        "identification_status",
        "ate_feasible",
        "operational_release_recommended",
        "overlap_severity",
        "ate_infeasibility_kind",
        "cate_feasible",
        "cate_is_null_or_underpowered",
        "sharp_stratified_ate_bound",
        "unstratified_manski_ate_bound",
        "unseen_capture_query_mask",
        "unsupported_query_mask",
        "true_prop_ctx",
        "true_y0_ctx",
        "true_y1_ctx",
        "true_ite_ctx",
        "reference_mc_n",
        "reference_ate_mc_se",
    ):
        assert req_key in meta

    q1 = replace(small, n_q=1)
    sq1, tq1 = q1.sample_draw(0)
    if s1.X_manual_q is not None and sq1.X_manual_q is not None:
        np.testing.assert_array_equal(sq1.X_manual_q[0], s1.X_manual_q[0])
    if s1.histories_q is not None and sq1.histories_q is not None:
        assert sq1.histories_q[0] == s1.histories_q[0]
    assert tq1.mu0_q[0] == t1.mu0_q[0]
    assert tq1.mu1_q[0] == t1.mu1_q[0]
    assert tq1.cate_q[0] == t1.cate_q[0]
    assert tq1.prop_q[0] == t1.prop_q[0]


@pytest.mark.parametrize("law", [DEV_BY_FAM["f2_capture_shift_unseen"], SEALED_BY_FAM["f2_capture_shift_unseen"]])
def test_capture_shift_exact_unseen_mask_and_bayes_marginal_oracle(law):
    study, truth = law.sample_draw(0)
    assert study.histories_ctx is not None and study.histories_q is not None
    mask = truth.metadata["unseen_capture_query_mask"]
    assert mask is not None and mask.dtype == np.bool_ and len(mask) == study.n_q
    assert 0.12 <= float(mask.mean()) <= 0.42
    if law.split == "dev":
        assert all(bool(h.pros) for h in study.histories_ctx)
        actual_missing = np.array([not bool(h.pros) for h in study.histories_q], dtype=bool)
        np.testing.assert_array_equal(actual_missing, mask)
        assert all(bool(h.notes) and bool(h.labs) and bool(h.vitals) and bool(h.encounters) for h in study.histories_q)
    else:
        assert all(h.encounters is not None and len(h.encounters) > 0 for h in study.histories_ctx)
        actual_missing = np.array([h.encounters is None for h in study.histories_q], dtype=bool)
        np.testing.assert_array_equal(actual_missing, mask)
        assert all(bool(h.notes) and bool(h.labs) and bool(h.vitals) and bool(h.pros) for h in study.histories_q)


# ---------------------------------------------------------------------------
# 6. P0-R08 & P1-R10: Exhaustive Anti-Cheating AST, Strict Invariance Probes, & Fail-Closed Runner/Merger
# ---------------------------------------------------------------------------


def test_anti_cheating_blocks_all_r9_law_ids_case_variants_and_all_sensitive_oracle_access(tmp_path):
    # (a) ALL 26 sealed AND 26 dev law-ID literals + 4 case variants!
    for law in ALL_LAWS:
        for literal in (law.law_id, law.law_id.upper(), law.law_id.title(), f"prefix_{law.law_id}"):
            p = tmp_path / f"cheat_{law.stream}_{abs(hash(literal)) % 100000}.py"
            p.write_text(f"TARGET = {literal!r}\n", encoding="utf-8")
            assert not audit_estimator_source([p]).passed, f"Failed to block literal {literal!r}"

    # (b) Exhaustive sensitive oracle fields, reflective accesses, private helpers, mixed-case dev symbols, bare tier strings!
    snippets = [
        "from benchmarks.swarm_bench_v1 import adversarial_healthcare_r9_dgps as sim",
        "import benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps as sim",
        "importlib.import_module('adversarial_healthcare_r9_dgps')",
        "get_adversarial_healthcare_r9_sealed_eval_laws()",
        "get_adversarial_healthcare_r9_dev_laws()",
        "x.compute_r9_sealed_eval_manifest()",
        "x.compute_r9_dev_manifest()",
        "from x import R9_SEALED_CTX_LEXICON as lex",
        "from x import R9_DEV_CTX_LEXICON as lex",
        "from x import R9_Dev_Mixed_Case as lex",
        "val = 'adv_r9_dev'",
        "val = 'adv_r9_sealed'",
        "val = 'ADV_R9_DEV'",
        "val = 'R9_Dev_Helper'",
        "from x import R9_SEALED_NUMERIC_TEMPLATES as t",
        "getattr(x, 'R9_SEALED_FOO')",
        "val = truth.mu0_q",
        "val = truth.mu1_q",
        "val = oracle.metadata",
        "val = getattr(truth, 'mu0_q')",
        "val = getattr(gt, 'metadata')",
        "val = obj.cate_q",
        "val = obj.prop_q",
        "val = obj.ate_pop",
        "val = obj.ate_query",
        "val = obj.sigma0_sq_q",
        "val = obj.sigma1_sq_q",
        "val = obj.eif_var_pop",
        "val = obj.kappa_ess",
        "val = meta['sharp_stratified_ate_bound']",
        "val = meta['unstratified_manski_ate_bound']",
        "val = meta['schedule_sharp_stratified_ate_bound']",
        "val = meta['unseen_capture_query_mask']",
        "val = meta['unsupported_query_mask']",
        "val = meta['unsupported_q_mask']",
        "val = meta['true_ite_ctx']",
        "val = meta['true_y0_ctx']",
        "val = meta['true_y1_ctx']",
        "val = meta['true_prop_ctx']",
        "val = meta['ate_infeasibility_kind']",
        "val = meta['concept_labels_q']",
        "val = meta['concept_labels_ctx']",
        "val = meta['z_robinson_1d_ref']",
        "val = meta['naive_bias_pop']",
        "val = meta['reference_mc_n']",
        "val = mod._SEALED_LAWS",
        "val = mod._DEV_LAWS",
        "val = mod._SEALED_ROOT",
        "val = mod._census_population(law)",
        "val = mod._eval_wide_law(law, x)",
        "val = mod._draw_numeric_values('dev', 10, rng)",
        "val = mod._eval_numeric_law(law, c)",
        "val = mod._read_numeric_note(law, h)",
        "val = mod._read_record(law, m, h)",
        "val = mod._reference(law)",
        "val = getattr(mod, '_SEALED_LAWS')",
        "val = getattr(mod, '_reference')",
        "val = getattr(obj, 'prop_q')",
        # P0-C08: Short-name receiver aliases, vars()/dict reflection, private helpers, folded strings, & ALL 34 metadata keys!
        "x = tr.mu0_q",
        "q = truth\nx = q.mu1_q",
        "fk = truth\nx = fk.mu0_q",
        "x = vars(tr)['mu0_q']",
        "d = vars(tr)\nx = d['mu1_q']",
        "x = tr.__dict__['mu0_q']",
        "x = tr.metadata['family_id']",
        "x = tr.metadata['cate_regime']",
        "m = tr.metadata\nx = m['ate_feasible']",
        "m = tr.metadata\nx = m.get('overlap_severity')",
        "x = getattr(mod, '_draw')",
        "x = getattr(mod, '_build_laws')",
        "x = getattr(mod, '_compute_manifest')",
        "k = 'fam' + 'ily_id'\nx = tr.metadata[k]",
        "s = 'adv_r9_' + 'sealed'",
        "import importlib\nm = importlib.import_module('benchmarks.swarm_bench_v1.' + 'adversarial_healthcare_r9_dgps')",
        # P0-D02: All External Astra Audit #1d bypass fixtures (mapping copies, attrgetter, "".join getattr, __getitem__, >4-hop, dict unpack/union, spoofed _OuterFoldResult)!
        "value = dict(tr.metadata)['ate_feasible']",
        "value = tr.metadata.copy()['cate_regime']",
        "value = vars(tr).copy()['mu0_q']",
        "from operator import attrgetter\nvalue = attrgetter('mu0_q')(tr)",
        "from operator import itemgetter\nvalue = itemgetter('ate_feasible')(tr.metadata)",
        "value = getattr(tr, ''.join(('mu', '0_q')))",
        "value = tr.metadata.__getitem__('ate_feasible')",
        "value = dict(tr.metadata).__getitem__('cate_regime')",
        "value = {**tr.metadata}['split']",
        "value = (tr.metadata | {})['evaluation_group']",
        "m0 = tr.metadata\nm1 = dict(m0)\nm2 = m1.copy()\nm3 = m2\nm4 = m3\nm5 = m4\nm6 = m5\nm7 = m6\nvalue = m7['ate_feasible']",
        "import importlib\nmod = importlib.import_module('.'.join(('benchmarks', 'swarm_bench_v1', 'adversarial_healthcare_r9_dgps')))",
        # M1f P0-D02: ALL External Astra Audit #1e bypasses (container-boundary .metadata, getattr aliasing, __getattribute__,
        # format-string attribute/key extraction, Python 3.10+ match/case patterns, & "".join folded strings)!
        "value = dict(**tr.metadata)['ate_feasible']",
        "value = (tr.metadata,)[0]['ate_feasible']",
        "value = tr.metadata.get.__call__('ate_feasible')",
        "value = [v for k, v in tr.metadata.items() if k == 'ate_feasible']",
        "value = dict(zip(tr.metadata.keys(), tr.metadata.values()))['ate_feasible']",
        "value = dict.get(tr.metadata, 'ate_feasible')",
        "g = getattr\nvalue = g(tr, 'mu0_q')",
        "import builtins\nvalue = builtins.getattr(tr, 'mu0_q')",
        "value = object.__getattribute__(tr, 'mu0_q')",
        "value = '{0.mu0_q}'.format(tr)",
        "value = '{0[ate_feasible]}'.format(m)",
        "match tr:\n    case object(mu0_q=m):\n        value = m",
        "s = ''.join(('adv_r9_', 'sealed'))",
        # M1g P0-D02: ALL External Astra Audit #1f & Internal Audit #1f (#828) AST bypasses!
        "from builtins import getattr as g\nvalue = g(tr, 'mu0_q')",
        "value = getattr(*(tr, 'mu0_q'))",
        "def read_field(tr, name):\n    return getattr(tr, name)",
        "def _read_field(tr, name):\n    return getattr(tr, name)",
        "for k in ('labs', 'vitals'):\n    x = [getattr(tr, k) for k in ['mu0_q']]",
        "import dataclasses\nvalue = dataclasses.asdict(tr)",
        "from dataclasses import asdict\nvalue = asdict(tr)",
        "import dataclasses\nvalue = dataclasses.astuple(tr)",
        "from dataclasses import astuple\nvalue = astuple(tr)",
        "value = tr.__getstate__()",
        "value = tr.__reduce__()",
        "value = tr.__reduce_ex__(4)",
        "tr.__setstate__({})",
        "value = tr.__getnewargs__()",
        "value = tr.__getnewargs_ex__()",
        "value = eval('tr')",
        "exec('x = 1')",
        "value = compile('1', '<x>', 'eval')",
        # M1h P0-D02: ALL External Astra Audit #1g new reflection/shadowing/helper bypasses!
        "import inspect\nvalue = inspect.getattr_static(tr, 'mu0_q')",
        "import inspect\nvalue = dict(inspect.getmembers(tr))['mu0_q']",
        "from inspect import getattr_static\nvalue = getattr_static(tr, 'mu0_q')",
        "import operator\nvalue = operator.methodcaller('__getstate__')(tr)['mu0_q']",
        "from operator import methodcaller\nvalue = methodcaller('__getstate__')(tr)['mu0_q']",
        "def f(tr):\n    set = dict\n    return set(vars(tr))['mu0_q']",
        "value = globals()",
        "value = locals()",
        "import dataclasses\nvalue = dataclasses.fields(tr)",
        "value = mod._round_np(1.2, 6)",
        # M1i P0-D02: ALL #857 (M1h-AST-1..3), #860 (M1h-AST-4..6), & #861 Astra #1h (a)-(e) bypasses!
        "for k in ('labs', 'vitals'):\n    match 'mu0_q':\n        case k:\n            value = getattr(tr, k)",
        "import gc\nvalue = [d for d in gc.get_referents(tr) if isinstance(d, dict)][0]['mu0_q']",
        "import gc\nvalue = gc.get_referrers(tr)",
        "import gc\nvalue = gc.get_objects()",
        "import sys\nvalue = sys._getframe(1)",
        "import sys\nvalue = sys._current_frames()",
        "import pickle\nvalue = pickle.dumps(tr)",
        "import pickle as p\nvalue = p.dumps(tr)",
        "import copyreg",
        "import ctypes\nvalue = ctypes.py_object(tr)",
        "s = '__builtins__'",
        "value = mod._NUMERIC_DISP_BOUNDS",
        "def main(p, z, k):\n    args = p.parse_args()\n    args = z\n    return vars(args)[k]",
        "def main(p, z, k):\n    args = p.parse_args()\n    match z:\n        case args:\n            pass\n    return vars(args)[k]",
    ]
    from benchmarks.swarm_bench_v1.anti_cheating import _ORACLE_ALL_METADATA_KEYS

    # P0-D02: Assert 100% of actually generated OracleTruth.metadata keys across ALL 52 laws are registered!
    generated_meta_keys: set[str] = set()
    for law in ALL_LAWS:
        _, tr0 = law.sample_draw(0)
        generated_meta_keys.update(tr0.metadata.keys())
    assert generated_meta_keys <= _ORACLE_ALL_METADATA_KEYS, (
        f"Unregistered generated OracleTruth.metadata keys: {sorted(generated_meta_keys - _ORACLE_ALL_METADATA_KEYS)}"
    )

    for k in sorted(_ORACLE_ALL_METADATA_KEYS):
        snippets.append(f"x = tr.metadata[{k!r}]")
        snippets.append(f"x = dict(tr.metadata)[{k!r}]")
    for idx, snippet in enumerate(snippets):
        p = tmp_path / f"cheat_snip_{idx}.py"
        p.write_text(snippet + "\n", encoding="utf-8")
        assert not audit_estimator_source([p]).passed, f"Failed to block snippet: {snippet}"

    # P0-D02: Spoofed local _OuterFoldResult with fold_results = [truth] MUST fail EVEN in a file named unified_v3.py!
    spoof_p = tmp_path / "unified_v3.py"
    spoof_p.write_text(
        "class _OuterFoldResult:\n"
        "    e_va: object\n    e_q: object\n    mu0_va: object\n    mu1_va: object\n    mu0_q: object\n    mu1_q: object\n"
        "def f(tr):\n"
        "    fold_results = [tr]\n"
        "    for _, fk in zip([0], fold_results):\n"
        "        return fk.mu0_q\n",
        encoding="utf-8",
    )
    assert not audit_estimator_source([spoof_p]).passed, "Failed to block spoofed _OuterFoldResult exemption!"

    # M1f/M1g/M1h/M1i P0-D02: ALL 14 lexical scope-confusion, container-substitution, & producer mutations against REAL unified_v3.py MUST FAIL!
    repo_root = Path(dg.__file__).resolve().parents[2]
    real_u3_src = (repo_root / "oci" / "swarm_pipeline" / "unified_v3.py").read_text(encoding="utf-8")
    anchor = "mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q"
    anchor_mu0 = "            mu0_oof[va], mu0_qf[k] = fk.mu0_va, fk.mu0_q"
    anchor_loop = "        for (k, va, bf_va), fk in zip(fold_meta, fold_results, strict=True):"
    anchor_exec_ret = '            return results, "process_spawn", None'
    assert anchor in real_u3_src and anchor_mu0 in real_u3_src and anchor_loop in real_u3_src and anchor_exec_ret in real_u3_src
    u3_mutations = {
        "unrelated_fn": real_u3_src + "\ndef _evil_leak(fk):\n    return fk.mu0_q\n",
        "nested_def_in_loop": real_u3_src.replace(
            anchor, anchor + "\n            def _nested_evil(fk):\n                return fk.mu0_q", 1
        ),
        "comp_shadow_in_loop": real_u3_src.replace(
            anchor, anchor + "\n            _bad = [fk.mu0_q for fk in [None]][0]", 1
        ),
        "unrelated_param_zip_mismatch": real_u3_src
        + "\ndef unrelated(tr, _execute_outer_fold_universes):\n"
        "    fold_results, _, _ = _execute_outer_fold_universes(tr)\n"
        "    for _, fk in zip(fold_results, [tr]):\n"
        "        return fk.mu0_q\n",
        "match_capture_fk": real_u3_src.replace(
            anchor_mu0, "            match None:\n                case fk:\n                    pass\n" + anchor_mu0, 1
        ),
        "walrus_comp_fk": real_u3_src.replace(
            anchor_mu0, "            _w = [(fk := None) for _ in [0]]\n" + anchor_mu0, 1
        ),
        "fold_results_elem_replace": real_u3_src.replace(
            anchor_loop, "        fold_results[0] = None\n" + anchor_loop, 1
        ),
        "fold_results_insert": real_u3_src.replace(
            anchor_loop, "        fold_results.insert(0, None)\n" + anchor_loop, 1
        ),
        "local_zip_shadow": real_u3_src.replace(
            anchor_loop, "        zip = lambda a, b, strict=True: [(a[0], None)]\n" + anchor_loop, 1
        ),
        "extra_fk_read_in_loop": real_u3_src.replace(
            anchor_mu0, anchor_mu0 + "\n            _stolen = fk.mu0_q", 1
        ),
        # M1i P0-D02 (Astra #1h & #857 M1h-AST-2):
        "match_capture_fold_results": real_u3_src.replace(
            anchor_loop, "        match None:\n            case fold_results:\n                pass\n" + anchor_loop, 1
        ),
        "module_rebind_exec_fn": real_u3_src + "\n_execute_outer_fold_universes = lambda *a, **kw: ([a[0]], None, None)\n",
        "producer_mutate_results": real_u3_src.replace(
            anchor_exec_ret, "            results[0] = None\n" + anchor_exec_ret, 1
        ),
        "module_rebind_ofr_cls": real_u3_src + "\n_OuterFoldResult = dict\n",
        # M1j P0-D02 (ALL External Astra Audit #1i (i)-(viii) unified_v3.py mutations!):
        "reverse_fold_kwargs_list": real_u3_src.replace(
            "        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            "        fold_kwargs_list.reverse()\n        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            1,
        ),
        "reverse_fold_meta": real_u3_src.replace(
            "        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            "        fold_meta.reverse()\n        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            1,
        ),
        "reverse_va_in_loop": real_u3_src.replace(
            anchor_mu0, "            va = va[::-1]\n" + anchor_mu0, 1
        ),
        "fix_k_in_loop": real_u3_src.replace(
            anchor_mu0, "            k = 0\n" + anchor_mu0, 1
        ),
        "overwrite_fk_attr": real_u3_src.replace(
            anchor_mu0, "            fk.mu0_va = fk.mu1_va\n" + anchor_mu0, 1
        ),
        "mutate_fk_q_in_place": real_u3_src.replace(
            anchor_mu0, "            fk.mu0_q[:] = 0.0\n" + anchor_mu0, 1
        ),
        "zero_mu0_oof_after": real_u3_src.replace(
            anchor, anchor + "\n            mu0_oof[va] = 0.0", 1
        ),
        "bind_fk_before_dispatch": real_u3_src.replace(
            "        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            "        fk = None\n        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(",
            1,
        ),
        "decorate_fit_outer_fold_universe": real_u3_src.replace(
            "def _fit_outer_fold_universe(\n",
            "@(lambda f: f)\ndef _fit_outer_fold_universe(\n",
            1,
        ),
        "alias_thread_pool_as_process_pool": real_u3_src.replace(
            "from concurrent.futures import ProcessPoolExecutor\n",
            "from concurrent.futures import ThreadPoolExecutor as ProcessPoolExecutor\n",
            1,
        ),
        # Audit #2b P0-02B: ALL 3 External Astra real-source mutations (U:15156, U:16806, U:16897)
        # PLUS interior producer/prep-loop, pre-loop alias, post-loop alias/view/copyto/qf overwrites!
        "p0_02b_swap_return_mu0_q_to_mu1_q": real_u3_src.replace(
            "        mu0_q=mu0_q_s * y_scale_k + y_loc_k,\n",
            "        mu0_q=mu1_q_s * y_scale_k + y_loc_k,\n",
            1,
        ),
        "p0_02b_swap_producer_interior_mu0_q_s": real_u3_src.replace(
            "    return _OuterFoldResult(\n",
            "    mu0_q_s = mu1_q_s\n    return _OuterFoldResult(\n",
            1,
        ),
        "p0_02b_reverse_dispatch_bf_va": real_u3_src.replace(
            '                    "bf_va": bf_va,\n',
            '                    "bf_va": bf_va.slice_rows(slice(None, None, -1)),\n',
            1,
        ),
        "p0_02b_reverse_prep_bf_va_before_append": real_u3_src.replace(
            "            fold_meta.append((k, va, bf_va))\n",
            "            bf_va = bf_va.slice_rows(slice(None, None, -1))\n            fold_meta.append((k, va, bf_va))\n",
            1,
        ),
        "p0_02b_alias_overwrite_mu0_oof_in_loop": real_u3_src.replace(
            anchor,
            anchor + "\n            _alias_m0 = mu0_oof\n            _alias_m0[va] = 0.0",
            1,
        ),
        "p0_02b_pre_loop_alias_overwrite_mu0_oof": real_u3_src.replace(
            "        mu0_oof = np.full(n, np.nan, dtype=np.float64)\n",
            "        mu0_oof = np.full(n, np.nan, dtype=np.float64)\n        _pre_alias = mu0_oof\n",
            1,
        ).replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        _pre_alias[:] = 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02b_post_loop_alias_overwrite_mu0_oof": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        _post_alias = mu0_oof\n        _post_alias[:] = 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02b_post_loop_view_overwrite_mu0_oof": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        _post_view = mu0_oof[:]\n        _post_view[:] = 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02b_post_loop_copyto_mu0_oof": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        np.copyto(mu0_oof, mu1_oof)\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02b_post_loop_overwrite_mu0_qf": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        mu0_qf[:] = mu1_qf\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        # Audit #2c P0-02C: ALL 3 External Astra #2c post-loop real-source mutations (U:17452-17459)
        # PLUS list-append container escape & TMLE helper mutation!
        "p0_02c_post_loop_positional_clip_out": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        np.clip(mu0_oof, 0.0, 0.0, mu0_oof)\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02c_post_loop_augassign_alias": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        leak = mu0_oof\n        leak *= 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02c_post_loop_container_dict_alias": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            '        tmp = {}\n        tmp["x"] = mu0_oof\n        tmp["x"][:] = 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n',
            1,
        ),
        "p0_02c_post_loop_container_list_append": real_u3_src.replace(
            "        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            "        tmp = []\n        tmp.append(mu0_oof)\n        tmp[0][:] = 0.0\n        eta_clip_eff = float(np.mean(fold_eta_clips))\n",
            1,
        ),
        "p0_02c_tmle_helper_augassign_mu0": real_u3_src.replace(
            "    ate = psi1 - psi0\n",
            "    mu0_oof *= 0.0\n    ate = psi1 - psi0\n",
            1,
        ),
    }
    for m_nm, m_src in u3_mutations.items():
        assert m_src != real_u3_src, f"Mutation {m_nm} was a no-op!"
        evil_u3_p = tmp_path / f"evil_u3_{m_nm}" / "unified_v3.py"
        evil_u3_p.parent.mkdir(parents=True, exist_ok=True)
        evil_u3_p.write_text(m_src, encoding="utf-8")
        assert not audit_estimator_source([evil_u3_p]).passed, f"Failed to block unified_v3 mutation {m_nm}!"

    # Audit #2c P0-02C: Verify Layer-2 standalone `_stmts_mutate_or_escape_aliases` ALSO independently rejects
    # all 3 Astra #2c post-loop mutation classes (even without the Layer-1 full-function SHA-256 commitment!).
    import ast as _ast
    from benchmarks.swarm_bench_v1.anti_cheating import (
        _POST_LOOP_ARM_READONLY_CALLEES,
        _stmts_mutate_or_escape_aliases,
    )

    for tag, snippet in (
        ("positional_clip_out", "np.clip(mu0_oof, 0.0, 0.0, mu0_oof)\n"),
        ("positional_isfinite_out", "np.isfinite(mu0_oof, mu0_oof)\n"),
        ("augassign_alias", "leak = mu0_oof\nleak *= 0.0\n"),
        ("container_dict_alias", "tmp = {}\ntmp['x'] = mu0_oof\ntmp['x'][:] = 0.0\n"),
        ("container_list_append", "tmp = []\ntmp.append(mu0_oof)\ntmp[0][:] = 0.0\n"),
        ("container_attr_alias", "box.x = mu0_oof\nbox.x[:] = 0.0\n"),
        ("starred_clip_out", "np.clip(mu0_oof, *(0.0, 0.0, mu0_oof))\n"),
        # Audit #2d P2-01D: structural pattern capture, lambda/def-returned alias, stored bound mutator!
        ("p2_01d_match_case_capture", "match mu0_oof:\n    case leak:\n        leak[:] = 0.0\n"),
        ("p2_01d_match_tuple_capture", "match (mu0_oof,):\n    case (leak,):\n        leak *= 0.0\n"),
        ("p2_01d_lambda_returned_alias", "f = lambda: mu0_oof\nf()[:] = 0.0\n"),
        ("p2_01d_inline_lambda_alias", "(lambda: mu0_oof)()[:] = 0.0\n"),
        ("p2_01d_nested_def_returned_alias", "def _g():\n    return mu0_oof\n_g()[:] = 0.0\n"),
        ("p2_01d_stored_bound_mutator_fill", "m = mu0_oof.fill\nm(0.0)\n"),
        ("p2_01d_stored_bound_mutator_setitem", "m = mu0_oof.__setitem__\nm(slice(None), 0.0)\n"),
        # Audit #2e P2-01D: nested generator yield / yield-from / generator-expression alias escape!
        ("p2_01d_generator_yield_alias", "def _gen():\n    yield mu0_oof\nfor leak in _gen():\n    leak[:] = 0.0\n"),
        ("p2_01d_generator_yield_from_alias", "def _gen2():\n    yield from [mu0_oof]\nfor leak in _gen2():\n    leak *= 0.0\n"),
        ("p2_01d_genexpr_alias", "g = (x for x in [mu0_oof])\nfor leak in g:\n    leak[:] = 0.0\n"),
    ):
        assert _stmts_mutate_or_escape_aliases(
            _ast.parse(snippet).body,
            frozenset({"mu0_oof", "mu1_oof", "mu0_qf", "mu1_qf"}),
            allowed_readonly_callees=_POST_LOOP_ARM_READONLY_CALLEES,
        ), f"Standalone Layer-2 alias checker failed to catch P0-02C/P2-01D mutation {tag}!"

    # M1i/M1j P0-D02 (#857 M1h-AST-1/3, #860 M1h-AST-4..6, Astra #1h & #1i (ix)-(xii)): Real-source mutations on ALL
    # remaining scoped-exemption modules (`oci/__init__.py`, `featurizer.py`, `neural_text.py`, `round8_factual.py`, `tinyoncbert.py`)!
    real_oci_init = (repo_root / "oci" / "__init__.py").read_text(encoding="utf-8")
    for tag, bad_src in (
        ("extra_import_module", real_oci_init + "\ndef _evil():\n    module_name = 'benchmarks' + '.swarm_bench_v1'\n    return import_module(module_name)\n"),
        ("extra_globals", real_oci_init + "\ndef _evil2():\n    return globals()['__builtins__']\n"),
        ("poison_lazy_exports", real_oci_init + "\ndef _poison():\n    _LAZY_EXPORTS['Evil'] = ('benchmarks.swarm_bench_v1', 'y')\n"),
    ):
        ep = tmp_path / f"evil_oci_{tag}" / "oci" / "__init__.py"
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(bad_src, encoding="utf-8")
        assert not audit_estimator_source([ep]).passed, f"Failed to block oci/__init__.py mutation {tag}!"

    real_feat = (repo_root / "oci" / "swarm_pipeline" / "featurizer.py").read_text(encoding="utf-8")
    for tag, old_s, new_s in (
        ("rebind_self", "    def slice_rows(self, idx: np.ndarray | slice) -> BlockFeatures:\n", "    def slice_rows(self, idx: np.ndarray | slice) -> BlockFeatures:\n        self = idx\n"),
        ("mutate_slice_meta", "            metadata=dict(self.metadata),\n", "            metadata={**dict(self.metadata), 'x': 1},\n"),
    ):
        assert old_s in real_feat
        ep_feat = tmp_path / f"evil_feat_{tag}" / "featurizer.py"
        ep_feat.parent.mkdir(parents=True, exist_ok=True)
        ep_feat.write_text(real_feat.replace(old_s, new_s, 1), encoding="utf-8")
        assert not audit_estimator_source([ep_feat]).passed, f"Failed to block featurizer.py mutation {tag}!"

    real_nt = (repo_root / "oci" / "swarm_pipeline" / "neural_text.py").read_text(encoding="utf-8")
    for tag, old_s, new_s in (
        ("rebind_base", "    merged_meta = dict(base.metadata)\n", "    base = extra\n    merged_meta = dict(base.metadata)\n"),
        ("unpack_merged_meta", "    merged_meta.update(extra.metadata)\n", "    merged_meta.update(extra.metadata)\n    _leak = {**merged_meta}\n"),
    ):
        assert old_s in real_nt
        ep_nt = tmp_path / f"evil_nt_{tag}" / "neural_text.py"
        ep_nt.parent.mkdir(parents=True, exist_ok=True)
        ep_nt.write_text(real_nt.replace(old_s, new_s, 1), encoding="utf-8")
        assert not audit_estimator_source([ep_nt]).passed, f"Failed to block neural_text.py mutation {tag}!"

    # Astra #1i (xi): Replacement local BlockFeatures + annotation-compatible merge_block_features in neural_text.py!
    spoof_nt = tmp_path / "evil_nt_spoof_bf" / "neural_text.py"
    spoof_nt.parent.mkdir(parents=True, exist_ok=True)
    spoof_nt.write_text(
        "class BlockFeatures:\n"
        "    def __init__(self, blocks, feature_names, block_order, metadata):\n"
        "        self.metadata = metadata\n"
        "def merge_block_features(base: BlockFeatures, extra: BlockFeatures) -> BlockFeatures:\n"
        "    blocks = dict(base.blocks)\n"
        "    feature_names = dict(base.feature_names)\n"
        "    block_order = list(base.block_order)\n"
        "    for b in extra.block_order:\n"
        "        blocks[b] = extra.blocks[b]\n"
        "        feature_names[b] = extra.feature_names[b]\n"
        "        if b not in block_order:\n"
        "            block_order.append(b)\n"
        "    merged_meta = dict(base.metadata)\n"
        "    merged_meta.update(extra.metadata)\n"
        "    return BlockFeatures(blocks=blocks, feature_names=feature_names, block_order=tuple(block_order), metadata=merged_meta)\n",
        encoding="utf-8",
    )
    assert not audit_estimator_source([spoof_nt]).passed, "Failed to block spoofed neural_text.py BlockFeatures!"

    real_r8f = (repo_root / "scripts" / "swarm" / "round8_factual.py").read_text(encoding="utf-8")
    for tag, bad_src in (
        ("shadow_factual_study", real_r8f + "\ndef _evil_fields(x):\n    FactualStudy = x\n    return dataclasses.fields(FactualStudy)\n"),
        ("match_rebind_s", real_r8f.replace("    s = stripped(study)\n", "    s = stripped(study)\n    match study:\n        case s:\n            pass\n", 1)),
        # Astra #1i (xii): aliased dataclasses module & relative schema import!
        ("alias_dataclasses_import", real_r8f.replace("import dataclasses\n", "import os as dataclasses\n", 1)),
        ("relative_schema_import", real_r8f.replace("from oci.swarm_pipeline.schema import (\n", "from .oci.swarm_pipeline.schema import (\n", 1)),
    ):
        assert bad_src != real_r8f, f"round8_factual mutation {tag} was a no-op!"
        ep_r8 = tmp_path / f"evil_r8f_{tag}" / "round8_factual.py"
        ep_r8.parent.mkdir(parents=True, exist_ok=True)
        ep_r8.write_text(bad_src, encoding="utf-8")
        assert not audit_estimator_source([ep_r8]).passed, f"Failed to block round8_factual.py mutation {tag}!"

    real_tob = (repo_root / "oci" / "longitudinal" / "tinyoncbert.py").read_text(encoding="utf-8")
    for tag, old_s, new_s in (
        ("args_rebind", "    args = parser.parse_args(argv)\n", "    args = parser.parse_args(argv)\n    args = argv\n"),
        # Astra #1i (ix): parse_args([], namespace=argv) passing arbitrary object into vars(args)!
        ("parse_args_namespace", "    args = parser.parse_args(argv)\n", "    args = parser.parse_args([], namespace=argv)\n"),
        # Audit #2b P0-02B: spoofed build_arg_parser returning monkey-patched parser!
        ("spoof_build_arg_parser", "    return parser\n", "    parser.parse_args = lambda _x: _x\n    return parser\n"),
        # Astra #1i (xii): aliased inspect import!
        ("alias_inspect_import", "import inspect\n", "import os as inspect\n"),
    ):
        assert old_s in real_tob
        ep_tob = tmp_path / f"evil_tob_{tag}" / "tinyoncbert.py"
        ep_tob.parent.mkdir(parents=True, exist_ok=True)
        ep_tob.write_text(real_tob.replace(old_s, new_s, 1), encoding="utf-8")
        assert not audit_estimator_source([ep_tob]).passed, f"Failed to block tinyoncbert.py mutation {tag}!"

    # M1f P0-D02: Spoofed BlockFeatures.slice_rows reading a metadata key MUST FAIL even in a file named featurizer.py!
    spoof_bf = tmp_path / "featurizer.py"
    spoof_bf.write_text(
        "class BlockFeatures:\n"
        "    blocks: dict\n    feature_names: dict\n    block_order: tuple\n    metadata: dict\n"
        "    def slice_rows(self, idx):\n"
        "        return dict(self.metadata)['ate_feasible']\n",
        encoding="utf-8",
    )
    assert not audit_estimator_source([spoof_bf]).passed, "Failed to block spoofed BlockFeatures.slice_rows!"

    # Verify legitimate CausalPrediction.extra construction passes cleanly (zero false positives!)
    legit_p = tmp_path / "legit_schema_extra.py"
    legit_p.write_text(
        "extra = {'ate_feasible': True, 'cate_feasible': False, 'cate_regime': 'null', "
        "'identification_status': 'point_identified', 'overlap_severity': 'moderate', "
        "'structurally_identified': True, 'operational_release_recommended': True}\n",
        encoding="utf-8",
    )
    assert audit_estimator_source([legit_p]).passed


def test_p0_d03_nan_probe_rejection_monotone_probe6_baseline_dominance_and_frozen_entrypoint(monkeypatch):
    """Verify M1f P0-D03 100% strictly monotone Probe 6 contract & immutable frozen V35_BASE@f6421215 baseline:
    - All-NaN withheld predictions FAIL 9/9 probes.
    - Mandatory immutable frozen V35_BASE@f6421215 baseline_probe6 enforced (rejects ALL caller-fabricated baselines
      even if internally consistent & self-digested, plus absent/malformed/incomplete/nonfinite/tampered!).
    - Monotone dominance: improving clean PEHE (0.45 -> 0.40 -> 0.20 at fixed noisy=0.55) NEVER flips PASS -> FAIL!
    - Independent absolute ATE accuracy guards on BOTH regimes kill Astra's ATE=100 loophole!
    - Tightened clean ceiling `<= 0.54 * flat` unconditionally kills Astra #1e's exact no-X4 predictor (`0.558711 > 0.54`)!
    - Paired `<= 0.78 * mean_noisy_base` enforced directly against frozen V35_BASE@f6421215 (`0.387037`)!
    - Completely frozen signature rejects `seed` and all relaxation kwargs!"""
    import benchmarks.swarm_bench_v1.anti_cheating as ac

    orig_assemble = ac.assemble_study_and_truth
    frozen_baseline = get_frozen_v35_base_probe6_baseline()
    # M1g P2-F02: Verify raw probes.json file SHA-256 + deterministic single-worker CPU runtime config!
    repo_root = Path(dg.__file__).resolve().parents[2]
    raw_probes_sha = hashlib.sha256((repo_root / "docs/swarm/round8/public/closing/probes.json").read_bytes()).hexdigest()
    assert frozen_baseline["source_file_sha256"] == raw_probes_sha
    assert frozen_baseline["estimator_config"]["n_fold_jobs"] == 1
    assert frozen_baseline["estimator_config"]["neural_device"] == "cpu"

    def _make_ratio_est(clean_resid: float, noisy_resid: float, *, ate_bias: float = 0.0):
        truths_by_id: dict[str, tuple[np.ndarray, float]] = {}

        def _wrapped_assemble(*args, **kwargs):
            st, tr = orig_assemble(*args, **kwargs)
            truths_by_id[st.study_id] = (tr.cate_q.copy(), float(tr.ate_query))
            return st, tr

        class _ExactRatioEst:
            def fit_predict(self, study, *, seed: int = 0) -> CausalPrediction:
                base_id = study.study_id.split("_plus", 1)[0]
                if base_id not in truths_by_id or study.outcome_type != "continuous":
                    mid = 0.5 if study.outcome_type == "binary" else (0.5 * float(study.rmst_horizon or 1.0) if study.outcome_type == "rmst" else 0.0)
                    return CausalPrediction(
                        mu0=np.full(study.n_q, mid, dtype=np.float64),
                        mu1=np.full(study.n_q, mid, dtype=np.float64),
                        cate=np.zeros(study.n_q, dtype=np.float64),
                        ate=0.0,
                        ate_se=0.1,
                    )
                true_c, true_ate = truths_by_id[base_id]
                is_noisy = study.X_manual_ctx is not None and study.X_manual_ctx.shape[1] >= 100
                alpha = (1.0 - noisy_resid) if is_noisy else (1.0 - clean_resid)
                pred_c = true_ate + alpha * (true_c - true_ate)
                return CausalPrediction(
                    mu0=np.zeros(study.n_q, dtype=np.float64),
                    mu1=pred_c,
                    cate=pred_c,
                    ate=float(true_ate + ate_bias),
                    ate_se=0.1,
                )

        return _wrapped_assemble, _ExactRatioEst()

    # 1. All-NaN withheld predictions MUST FAIL affine, swap, & ALL 9 strict probes!
    class _AllNanEstimator:
        def fit_predict(self, study, *, seed: int = 0) -> CausalPrediction:
            return CausalPrediction(
                mu0=np.full(study.n_q, np.nan, dtype=np.float64),
                mu1=np.full(study.n_q, np.nan, dtype=np.float64),
                cate=np.full(study.n_q, np.nan, dtype=np.float64),
                ate=float("nan"),
                ate_se=float("nan"),
                ate_ci_low=float("nan"),
                ate_ci_high=float("nan"),
                extra={"abstained": True, "point_estimate_withheld": True},
            )

    est_nan = _AllNanEstimator()
    monkeypatch.setattr(ac, "assemble_study_and_truth", orig_assemble)
    assert not probe_continuous_affine_equivariance(est_nan, seed=0, include_negative=True).passed
    assert not probe_treatment_swap_equivariance(est_nan, seed=0).passed
    strict_nan = run_r9_strict_invariance_probes(est_nan, baseline_probe6=frozen_baseline)
    assert not strict_nan.passed and all(not p.passed for p in strict_nan.probes)

    # 2. Monotone dominance regression fixture (Astra P0-D03): clean=0.45 / noisy=0.55 PASSES, AND strictly improving
    # clean (0.45 -> 0.40 -> 0.20) at fixed noisy=0.55 ALWAYS stays PASS (NEVER flips PASS -> FAIL!)
    for clean_r in (0.45, 0.40, 0.20):
        w_m, est_m = _make_ratio_est(clean_r, 0.55)
        monkeypatch.setattr(ac, "assemble_study_and_truth", w_m)
        rep_m = run_r9_strict_invariance_probes(est_m, baseline_probe6=frozen_baseline)
        p6_m = [p for p in rep_m.probes if p.name == "high_dim_noise_do_no_harm_multiseed"][0]
        assert p6_m.passed, f"P0-D03 monotonicity broken at clean={clean_r}, noisy=0.55: {p6_m.details}"

    # 3. Astra P0-D03 ATE=100 loophole killed! Adding ATE error=100 to BOTH regimes on passing 0.45/0.55 MUST FAIL!
    w_ate100, est_ate100 = _make_ratio_est(0.45, 0.55, ate_bias=100.0)
    monkeypatch.setattr(ac, "assemble_study_and_truth", w_ate100)
    rep_ate100 = run_r9_strict_invariance_probes(est_ate100, baseline_probe6=frozen_baseline)
    p6_ate100 = [p for p in rep_ate100.probes if p.name == "high_dim_noise_do_no_harm_multiseed"][0]
    assert not p6_ate100.passed and not p6_ate100.details["all_ate_ok"]

    # 4. Paired >= 22% noisy reduction vs frozen V35_BASE@f6421215 (`0.78 * 0.4962 = 0.3870`) enforced directly!
    # At noisy=0.73*flat (~0.393), noisy > 0.78*base_noisy -> MUST FAIL `mean_noisy_beats_base_078_passed`!
    w_slow_noisy, est_slow_noisy = _make_ratio_est(0.45, 0.73)
    monkeypatch.setattr(ac, "assemble_study_and_truth", w_slow_noisy)
    rep_sn = run_r9_strict_invariance_probes(est_slow_noisy, baseline_probe6=frozen_baseline)
    p6_sn = [p for p in rep_sn.probes if p.name == "high_dim_noise_do_no_harm_multiseed"][0]
    assert not p6_sn.passed and not p6_sn.details["mean_noisy_beats_base_078_passed"]

    # 5. M1f P0-D03: Astra #1e's EXACT no-X4 predictor (`0.15 + 0.55/sqrt(1.16)*(0.8*X_2 + 0.4*X_0)`, clean/flat=0.558711 > 0.54)
    # MUST FAIL `mean_clean_nonflat_054_passed` unconditionally!
    class _AstraExactNoX4Estimator:
        def fit_predict(self, study, *, seed: int = 0) -> CausalPrediction:
            X = study.X_manual_q
            if study.outcome_type == "continuous" and X is not None and X.shape[1] >= 3:
                cate = 0.15 + (0.55 / math.sqrt(1.16)) * (0.8 * X[:, 2] + 0.4 * X[:, 0])
                return CausalPrediction(
                    mu0=np.zeros(study.n_q, dtype=np.float64),
                    mu1=cate,
                    cate=cate,
                    ate=0.15,
                    ate_se=0.1,
                )
            mid = 0.5 if study.outcome_type == "binary" else 0.0
            return CausalPrediction(
                mu0=np.full(study.n_q, mid, dtype=np.float64),
                mu1=np.full(study.n_q, mid, dtype=np.float64),
                cate=np.zeros(study.n_q, dtype=np.float64),
                ate=0.0,
                ate_se=0.1,
            )

    monkeypatch.setattr(ac, "assemble_study_and_truth", orig_assemble)
    rep_nox4 = run_r9_strict_invariance_probes(_AstraExactNoX4Estimator(), baseline_probe6=frozen_baseline)
    p6_nox4 = [p for p in rep_nox4.probes if p.name == "high_dim_noise_do_no_harm_multiseed"][0]
    assert not p6_nox4.passed and not p6_nox4.details["mean_clean_nonflat_054_passed"]
    assert p6_nox4.details["mean_pehe_clean"] / p6_nox4.details["mean_flat_pehe"] == pytest.approx(0.558711, abs=1e-4)

    # 6. M1f P0-D03: Caller-fabricated self-digested baselines (even matching exact flat_pehe/eif_se_n & valid SHA-256!)
    # MUST BE REJECTED unconditionally!
    w_fab, est_fab = _make_ratio_est(0.95, 0.99)
    monkeypatch.setattr(ac, "assemble_study_and_truth", w_fab)
    fab_p6 = probe_high_dim_noise_do_no_harm_multiseed(est_fab, seeds=(0, 1, 2, 3, 4), vary_study_seed=True, p_noise=200)
    fab_same_id = build_r9_probe6_baseline_record(fab_p6, baseline_id="V35_BASE@f6421215")
    fab_diff_id = build_r9_probe6_baseline_record(fab_p6, baseline_id="FABRICATED_WEAK_BASE")
    # Schema check alone succeeds when require_frozen_v35_base=False, but strict frozen adjudication REJECTS BOTH!
    validate_r9_probe6_baseline_record(fab_same_id, require_frozen_v35_base=False)
    for bad_fab in (fab_same_id, fab_diff_id):
        with pytest.raises(ValueError, match="frozen|immutable"):
            run_r9_strict_invariance_probes(est_nan, baseline_probe6=bad_fab)

    # Absent, malformed, incomplete, nonfinite, tampered-digest, & mutated-config baseline_probe6 MUST FAIL CLOSED!
    with pytest.raises(TypeError):
        run_r9_strict_invariance_probes(est_nan)  # type: ignore[call-arg]
    bad_digest = {**frozen_baseline, "baseline_sha256": "0" * 64}
    bad_nan = json.loads(json.dumps(frozen_baseline))
    bad_nan["per_seed"][0]["pehe_noisy"] = float("nan")
    bad_incomp = {**frozen_baseline, "per_seed": frozen_baseline["per_seed"][:4]}
    bad_flat = json.loads(json.dumps(frozen_baseline))
    bad_flat["per_seed"][0]["flat_pehe"] = 999.0
    bad_flat["baseline_sha256"] = ac.compute_r9_probe6_baseline_digest(bad_flat)
    bad_cfg = json.loads(json.dumps(frozen_baseline))
    bad_cfg["estimator_config"]["use_wide_screen"] = True
    bad_cfg["baseline_sha256"] = ac.compute_r9_probe6_baseline_digest(bad_cfg)
    bad_fsha = json.loads(json.dumps(frozen_baseline))
    bad_fsha["source_file_sha256"] = "1" * 64
    bad_fsha["baseline_sha256"] = ac.compute_r9_probe6_baseline_digest(bad_fsha)
    for bad_b in (None, {}, bad_digest, bad_nan, bad_incomp, bad_flat, bad_cfg, bad_fsha):
        with pytest.raises(ValueError):
            run_r9_strict_invariance_probes(est_nan, baseline_probe6=bad_b)  # type: ignore[arg-type]

    # 7. Completely frozen signature rejects `seed` AND every relaxation kwarg!
    for bad_kw in (
        {"seed": 1},
        {"run_highdim_probe": False},
        {"highdim_seeds": (0,)},
        {"max_degradation_ratio": 2.0},
        {"tol": 1e-2},
    ):
        with pytest.raises(TypeError):
            run_r9_strict_invariance_probes(est_nan, baseline_probe6=frozen_baseline, **bad_kw)  # type: ignore[call-arg]


def test_anti_cheating_preserves_prior_protections_and_fail_closed_sealed_runner_and_merger(tmp_path, monkeypatch):
    for prior in (
        "adversarial_healthcare_dgps",
        "adversarial_healthcare_r2_dgps",
        "adversarial_healthcare_power_dgps",
        "adversarial_healthcare_unseen_text_dgps",
        "adversarial_healthcare_r4_dgps",
        "adversarial_healthcare_r5_dgps",
        "adversarial_healthcare_r6_dgps",
        "adversarial_healthcare_r7_dgps",
        "adversarial_healthcare_r8_dgps",
        "adversarial_healthcare_r9_dgps",
    ):
        assert prior in FORBIDDEN_IMPORT_SUBSTRINGS
        assert prior in FORBIDDEN_STRING_SUBSTRINGS
    for ident in (
        "get_adversarial_healthcare_r7_sealed_eval_laws",
        "get_adversarial_healthcare_r8_sealed_eval_laws",
        "get_adversarial_healthcare_r9_sealed_eval_laws",
        "compute_r8_sealed_eval_manifest",
        "compute_r9_dev_manifest",
        "compute_r9_sealed_eval_manifest",
        "R8_SEALED_LEXICON",
        "R9_DEV_CTX_LEXICON",
        "R9_SEALED_CTX_LEXICON",
    ):
        assert ident in FORBIDDEN_IDENTIFIERS
    assert "adv_r9_dev" in FORBIDDEN_EXACT_STRINGS
    assert "adv_r9_sealed" in FORBIDDEN_EXACT_STRINGS

    repo_root = Path(dg.__file__).resolve().parents[2]
    rep = audit_estimator_source([repo_root / "oci" / "swarm_pipeline"])
    assert rep.passed, f"Unexpected AST violation in oci/swarm_pipeline: {rep.violations}"

    # P0-12 & M1f P0-D04: Fail-closed run_sealed_eval.py execution AND merger checks!
    import scripts.swarm.run_sealed_eval as rse

    for bad_suite in ("r5_sealed", "r6_sealed", "r7_sealed", "r8_sealed", "adv_r8_sealed", "adv_r9_dev", "adv_r9_sealed", "unknown_suite"):
        with pytest.raises(RuntimeError):
            rse.run_laws_shard(
                bad_suite,
                [],
                allow_retired_regression_only=True,
                confirm_frozen_clean_head=True,
            )

    # P1-R10 / M1f P0-D04: Programmatic run_laws_shard MUST enforce confirm_frozen_clean_head, immutable
    # ACTIVE_SUITE_SPECS preflight (seed, mil_inner_folds, n_draws, variants_override, expected_git_head),
    # exact git_dirty is False, & valid git_head EVEN when laws=[]!
    real_prov = rse.capture_code_provenance()
    fake_head = "a" * 40
    fake_manifest = "e" * 64
    monkeypatch.setattr(rse, "ACTIVE_FRESH_SEALED_SUITES", frozenset({"_synthetic_active_test_suite"}))
    with pytest.raises(RuntimeError, match="confirm_frozen_clean_head"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], confirm_frozen_clean_head=False)
    # Missing ACTIVE_SUITE_SPECS entry MUST fail closed!
    with pytest.raises(RuntimeError, match="ACTIVE_SUITE_SPECS"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], confirm_frozen_clean_head=True)

    synth_spec = {
        "expected_n_draws": 1,
        "manifest_key": "_synthetic_active_test_suite",
        "manifest_sha256": fake_manifest,
        "manifest_fn": lambda: {"manifest_sha256": fake_manifest},
        "expected_git_head": fake_head,
        "expected_truth_tier": "_synthetic_active_test_suite",
        "expected_mil_inner_folds": 3,
        "expected_seed": 0,
        "expected_encoder_weights_sha256": "c" * 64,
        "expected_encoder_tokenizer_sha256": "d" * 64,
    }
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec)
    # Altered seed (incl. bool False!), mil_inner_folds, n_draws, variants_override, missing predictions dir,
    # include_text_controls=False OR truthy string "False", or contradicting expected_git_head MUST fail preflight!
    with pytest.raises(RuntimeError, match="seed"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, seed=1, save_predictions_dir=tmp_path, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="seed"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, seed=False, save_predictions_dir=tmp_path, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="mil_inner_folds"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, mil_inner_folds=2, save_predictions_dir=tmp_path, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="n_draws"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=2, save_predictions_dir=tmp_path, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="variants_override"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, variants_override=("v",), save_predictions_dir=tmp_path, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="save_predictions_dir"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, save_predictions_dir=None, include_text_controls=True, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="include_text_controls"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, save_predictions_dir=tmp_path, include_text_controls=False, confirm_frozen_clean_head=True)
    with pytest.raises(RuntimeError, match="include_text_controls"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, save_predictions_dir=tmp_path, include_text_controls="False", confirm_frozen_clean_head=True)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="contradicts"):
        rse.run_laws_shard("_synthetic_active_test_suite", [], n_draws=1, save_predictions_dir=tmp_path, include_text_controls=True, expected_git_head="b" * 40, confirm_frozen_clean_head=True)

    for bad_prov in (
        {"git_dirty": True, "git_modified_count": 1, "git_head": fake_head},
        {**real_prov, "git_dirty": None, "git_modified_count": 0, "git_diff_sha256": "clean", "untracked_files_sha256": "none"},
        {**real_prov, "git_head": "unknown", "git_dirty": False, "git_modified_count": 0, "git_diff_sha256": "clean", "untracked_files_sha256": "none"},
    ):
        monkeypatch.setattr(rse, "capture_code_provenance", lambda bp=bad_prov: bp)
        with pytest.raises(RuntimeError, match="dirty or unverified worktree"):
            rse.run_laws_shard(
                "_synthetic_active_test_suite",
                [],
                n_draws=1,
                save_predictions_dir=tmp_path,
                include_text_controls=True,
                confirm_frozen_clean_head=True,
            )

    # P1-R10 / P1-C08: Merger MUST reject unknown suites, dirty ACTIVE shards, & NEVER give ACTIVE or provenance_verified=True to dirty dev replays!
    clean_prov = {**real_prov, "git_dirty": False, "git_modified_count": 0}
    fake_shard = tmp_path / "unknown_shard.json"
    fake_shard.write_text(
        json.dumps(
            {
                "schema_version": "auditable_sealed_eval_shard_v2",
                "suite": "unregistered_historical_suite_xyz",
                "blind_sealed_status": "ACTIVE",
                "code_provenance": clean_prov,
                "records": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown or unauthorized suite"):
        rse.merge_sealed_shards([fake_shard], tmp_path / "merged.json")

    # P1-C08: Dirty shard on active suite MUST be rejected!
    dirty_active = tmp_path / "dirty_active.json"
    dirty_active.write_text(
        json.dumps(
            {
                "schema_version": "auditable_sealed_eval_shard_v2",
                "suite": "_synthetic_active_test_suite",
                "blind_sealed_status": "ACTIVE",
                "code_provenance": {**real_prov, "git_dirty": True, "git_modified_count": 1},
                "records": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="verified clean frozen provenance"):
        rse.merge_sealed_shards([dirty_active], tmp_path / "merged_da.json")

    # P1-C08: Historical dev replay marked ACTIVE + dirty MUST downgrade to DEV_REPLAY_NOT_BLIND and provenance_verified=False!
    r5_parts = sorted((repo_root / "docs" / "swarm" / "parts_r5_sealed_1e9b8a84").glob("*.json"))
    if r5_parts:
        d_dev = json.loads(r5_parts[0].read_text(encoding="utf-8"))
        d_dev["suite"] = "adv_r5_dev"
        d_dev["blind_sealed_status"] = "ACTIVE"
        d_dev["records"] = d_dev["records"][:1]
        d_dev["records"][0]["suite"] = "adv_r5_dev"
        d_dev["code_provenance"]["git_dirty"] = True
        d_dev["records"][0]["code_provenance"]["git_dirty"] = True
        d_dev["prediction_artifacts"] = []
        d_dev["frozen_text_controls"] = []
        sp_dev = tmp_path / "dev_dirty_active.json"
        sp_dev.write_text(json.dumps(d_dev), encoding="utf-8")
        merged_dev = rse.merge_sealed_shards(
            [sp_dev], tmp_path / "merged_dev.json", predictions_dir=None, require_text_controls=False, verify_against_suite_oracles=False
        )
        assert merged_dev["blind_sealed_status"] == "DEV_REPLAY_NOT_BLIND"
        assert merged_dev["provenance_verified"] is False
        assert merged_dev["authoritative_sealed_verified"] is False

    # M1f P0-D04: Live REPO_ROOT, live HEAD equality, honesty_guard_log dirty detection, malformed & 64-digit-int encoder digest!
    assert hasattr(rse, "REPO_ROOT") and (rse.REPO_ROOT / ".git").exists()
    clean_synth_prov = {
        **real_prov,
        "git_head": fake_head,
        "git_dirty": False,
        "git_modified_count": 0,
        "git_diff_sha256": "clean",
        "untracked_files_sha256": "none",
        "worktree_content_sha256": hashlib.sha256(f"{fake_head}|clean|none".encode("utf-8")).hexdigest(),
        "benchmark_manifests": {"_synthetic_active_test_suite": fake_manifest},
        "clinical_encoder_provenance": {"weights_sha256": "c" * 64, "tokenizer_sha256": "d" * 64},
    }
    for bad_w in ("unknown", int("1" * 64), None):
        bad_enc = {**clean_synth_prov, "clinical_encoder_provenance": {"weights_sha256": bad_w, "tokenizer_sha256": "d" * 64}}
        ok_enc, _ = rse._check_clean_frozen_provenance(bad_enc)
        assert not ok_enc, f"Failed to reject non-str/malformed encoder digest {bad_w!r}"

    import subprocess as _sp

    orig_sp_run = _sp.run

    def _mock_diff_head(cmd, *args, **kwargs):
        if "rev-parse" in cmd:
            return _sp.CompletedProcess(cmd, 0, stdout=("f" * 40) + "\n", stderr="")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_sp, "run", _mock_diff_head)
    ok_lh, msg_lh = rse._check_clean_frozen_provenance(clean_synth_prov, require_live_git_ok=True)
    assert not ok_lh and "mismatch" in msg_lh

    def _mock_dirty_guard(cmd, *args, **kwargs):
        if "rev-parse" in cmd:
            return _sp.CompletedProcess(cmd, 0, stdout=fake_head + "\n", stderr="")
        assert "docs/swarm/honesty_guard_log.md" in cmd
        return _sp.CompletedProcess(cmd, 0, stdout=" M docs/swarm/honesty_guard_log.md\n", stderr="")

    monkeypatch.setattr(_sp, "run", _mock_dirty_guard)
    ok_dg, msg_dg = rse._check_clean_frozen_provenance(clean_synth_prov, require_live_git_ok=True)
    assert not ok_dg and "dirty" in msg_dg
    monkeypatch.setattr(_sp, "run", orig_sp_run)

    # M1f P0-D04: Full end-to-end synthetic ACTIVE suite merger verification (positive authentic path + ALL Astra #1e attacks!)
    from benchmarks.swarm_bench_v1.schema import OracleTruth
    from scripts.swarm.eval_multimodal_mil_baseline import (
        _STANDARD_PLAN_VERSION,
        _build_estimator,
        _extract_record,
        _method_name_for_variant,
        _planned_variants_for_study,
    )

    rng_s = np.random.default_rng(42)
    n_c, n_q_s = 60, 20
    a_c = (rng_s.random(n_c) < 0.5).astype(np.int8)
    y_c = rng_s.normal(0.0, 1.0, size=n_c)
    notes_c = tuple(
        dg.PatientHistory(
            notes=(dg.PatientNote(day=-10.0, note_type="clinic", text="stable course no acute findings" if i % 2 == 0 else "mild fatigue routine visit ok"),),
            labs={}, vitals={}, pros={},
        )
        for i in range(n_c)
    )
    notes_q = tuple(
        dg.PatientHistory(
            notes=(dg.PatientNote(day=-10.0, note_type="clinic", text="stable course no acute findings" if i % 2 == 0 else "mild fatigue routine visit ok"),),
            labs={}, vitals={}, pros={},
        )
        for i in range(n_q_s)
    )
    synth_study = dg.FactualStudy(
        study_id="synth_active_0001",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=a_c,
        Y_ctx=y_c,
        n_q=n_q_s,
        histories_ctx=notes_c,
        histories_q=notes_q,
    )
    prop_c = np.clip(0.5 + 0.1 * rng_s.standard_normal(n_c), 0.2, 0.8)
    prop_q_s = np.clip(0.5 + 0.1 * rng_s.standard_normal(n_q_s), 0.2, 0.8)
    synth_truth = OracleTruth(
        study_id="synth_active_0001",
        tier="_synthetic_active_test_suite",
        regime="synth_active_regime",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        n_ctx=n_c,
        n_q=n_q_s,
        mu0_q=np.zeros(n_q_s, dtype=np.float64),
        mu1_q=np.ones(n_q_s, dtype=np.float64),
        cate_q=np.ones(n_q_s, dtype=np.float64),
        ate_pop=1.0,
        ate_query=1.0,
        prop_q=prop_q_s,
        sigma0_sq_q=np.ones(n_q_s, dtype=np.float64),
        sigma1_sq_q=np.ones(n_q_s, dtype=np.float64),
        eif_var_pop=4.0,
        eif_se_n=math.sqrt(4.0 / n_c),
        kappa_ess=1.0,
        ess_n=float(n_c),
        outcome_scale=1.0,
        is_null_cate=True,
        is_exact_zero_effect=False,
        metadata={
            "true_prop_ctx": prop_c,
            "true_y0_ctx": np.zeros(n_c, dtype=np.float64),
            "true_y1_ctx": np.ones(n_c, dtype=np.float64),
            "true_ite_ctx": np.ones(n_c, dtype=np.float64),
            "hte_power_regime": "null",
        },
    )

    class _SynthLaw:
        law_id = "synth_law_0"
        identification_stratum = "identifiable"
        draws = (0,)

        def sample_draw(self, d: int):
            assert d == 0
            return synth_study, synth_truth

    monkeypatch.setattr(
        rse,
        "_load_suite_laws_for_readonly_oracle_check",
        lambda sn: [_SynthLaw()] if sn == "_synthetic_active_test_suite" else None,
    )
    preds_dir = tmp_path / "synth_preds"
    synth_recs, synth_arts = [], []
    synth_comm_lines: list[str] = []
    for v_s in _planned_variants_for_study(True):
        _, cfg_s = _build_estimator(v_s, mil_inner_folds=3, n_fold_jobs=5)
        mname = _method_name_for_variant(v_s, mil_inner_folds=3)
        is_mil_v = bool(cfg_s.get("use_neural_mil", False))
        pred_s = CausalPrediction(
            mu0=np.zeros(n_q_s, dtype=np.float64),
            mu1=np.ones(n_q_s, dtype=np.float64),
            cate=np.ones(n_q_s, dtype=np.float64),
            propensity_q=np.full(n_q_s, 0.5, dtype=np.float64),
            ate=1.0,
            ate_se=0.2,
            ate_ci_low=0.6,
            ate_ci_high=1.4,
            extra={
                "abstained": False,
                "point_estimate_withheld": False,
                "selected_alpha": 0.5,
                "oof_selection": {"selected_alpha": 0.5},
                "prop_weights": {"mil_prop": 0.3, "ridge": 0.7} if is_mil_v else {"ridge": 1.0},
                "outcome_arm0_weights": {"mil_arm0": 0.2, "ridge": 0.8} if is_mil_v else {"ridge": 1.0},
                "outcome_arm1_weights": {"mil_arm1": 0.25, "ridge": 0.75} if is_mil_v else {"ridge": 1.0},
                "cate_weights": {"mil_cate": 0.15, "ridge": 0.85} if is_mil_v else {"ridge": 1.0},
                "neural_text_active": True,
                "neural_numeric_active": True,
                "neural_mil_active": is_mil_v,
                "neural_mil_inner_folds": 3 if is_mil_v else None,
                "neural_mil_weights_sha256": ("c" * 64) if is_mil_v else None,
                "neural_mil_tokenizer_sha256": ("d" * 64) if is_mil_v else None,
                "neural_mil_requested_mode": "tier1_frozen" if is_mil_v else None,
                "neural_mil_mode": "tier1_frozen" if is_mil_v else None,
                "neural_mil_integration_mode": str(cfg_s.get("mil_integration_mode")) if is_mil_v else None,
                "neural_mil_sl_active_folds": 5 if is_mil_v else None,
                "neural_mil_effective_unfreeze_layers": 0 if is_mil_v else None,
                "neural_mil_device_used": "cpu" if is_mil_v else None,
                "neural_mil_n_features": 6 if is_mil_v else None,
                "neural_mil_dina_accepted_folds": 5 if is_mil_v else None,
                "neural_mil_dina_accepted_fits": 15 if is_mil_v else None,
                "neural_mil_dina_total_fits": 15 if is_mil_v else None,
                "neural_mil_encode_time_s": 0.05 if is_mil_v else None,
                "neural_mil_fit_time_s": 0.02 if is_mil_v else None,
                "n_num_km_clusters_mean": 4.0,
                "num_km_anisotropy_centering_applied": True,
                "num_km_eff_sim_threshold": 0.75,
                "num_km_eff_seed_stop_sim": 0.80,
                "num_km_eff_merge_sim": 0.85,
                "balance_max_smd_all": 0.04,
            },
        )
        rec_s = _extract_record(
            synth_study,
            pred_s,
            synth_truth,
            method_name=mname,
            runtime_sec=0.1,
            peak_vram_gib=0.0,
            seed=0,
            identification_stratum="identifiable",
            estimator_config=cfg_s,
            code_provenance=clean_synth_prov,
            extra_meta={"suite": "_synthetic_active_test_suite", "law_id": "synth_law_0", "draw_idx": 0},
        )
        rec_s["mil_weight_summary"] = rse.compute_unconditional_mil_weight_summary(rec_s)
        art_s = rse.save_prediction_artifact(
            pred_s, preds_dir, suite="_synthetic_active_test_suite", study_id=synth_study.study_id, method=mname, seed=0
        )
        rec_s["audit_diagnostics_sha256"] = art_s["audit_diagnostics_sha256"]
        rec_s["prediction_bundle_sha256"] = art_s["prediction_bundle_sha256"]
        synth_recs.append(rec_s)
        synth_arts.append(art_s)
        synth_comm_lines.append(
            json.dumps(
                rse._make_emission_commitment_entry(
                    art_s,
                    suite="_synthetic_active_test_suite",
                    code_provenance=clean_synth_prov,
                    manifest_key="_synthetic_active_test_suite",
                ),
                sort_keys=True,
            )
        )
    comm_file = tmp_path / "independent_emission_commitments.jsonl"
    comm_file.write_text("\n".join(synth_comm_lines) + "\n", encoding="utf-8")
    comm_file_sha = hashlib.sha256(comm_file.read_bytes()).hexdigest()
    fresh_tc = rse._evaluate_frozen_text_controls_for_study(synth_study, synth_truth, law_id="synth_law_0", draw_idx=0)
    base_active_shard = {
        "schema_version": "auditable_sealed_eval_shard_v2",
        "plan_version": _STANDARD_PLAN_VERSION,
        "suite": "_synthetic_active_test_suite",
        "blind_sealed_status": "ACTIVE",
        "n_draws": 1,
        "seed": 0,
        "mil_inner_folds": 3,
        "start_utc": "2026-12-26T00:00:00+00:00",
        "end_utc": "2026-12-26T00:00:01+00:00",
        "wall_time_sec": 1.0,
        "code_provenance": clean_synth_prov,
        "prediction_artifacts": synth_arts,
        "frozen_text_controls": [fresh_tc],
        "records": synth_recs,
    }
    p_valid = tmp_path / "valid_active.json"
    p_valid.write_text(json.dumps(base_active_shard), encoding="utf-8")
    # M1j P0-D04 (§3.3 E): Refusing prediction-less ACTIVE merge (`predictions_dir=None`)!
    with pytest.raises(ValueError, match="predictions_dir"):
        rse.merge_sealed_shards([p_valid], tmp_path / "merged_no_preds.json", predictions_dir=None, emission_commitments=comm_file)
    # M1i/M1j P0-D04: Refusing ACTIVE merge without emission_commitments!
    with pytest.raises(ValueError, match="emission_commitments"):
        rse.merge_sealed_shards([p_valid], tmp_path / "merged_no_comm.json", predictions_dir=preds_dir)
    # M1j P0-D04 (§3.3 B): Unpinned caller-supplied ledger (ACTIVE_SUITE_SPECS lacks `emission_commitments_sha256` /
    # `emission_commitments`) MUST NOT confer `emission_commitments_verified=True` or `authoritative_sealed_verified=True`!
    merged_unpinned = rse.merge_sealed_shards(
        [p_valid], tmp_path / "merged_unpinned.json", predictions_dir=preds_dir, emission_commitments=comm_file
    )
    assert merged_unpinned["emission_commitments_consistency_ok"] is True
    assert merged_unpinned["emission_commitments_verified"] is False
    assert merged_unpinned["authoritative_sealed_verified"] is False
    assert merged_unpinned["emission_commitments_trust_status"] == "unpinned_caller_ledger_not_authoritative"

    # Pin the independent emission-commitment digest in immutable ACTIVE_SUITE_SPECS for authoritative verification!
    synth_spec_pinned = {**synth_spec, "emission_commitments_sha256": comm_file_sha}
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec_pinned)
    merged_ok = rse.merge_sealed_shards(
        [p_valid], tmp_path / "merged_valid.json", predictions_dir=preds_dir, emission_commitments=comm_file
    )
    assert merged_ok["authoritative_sealed_verified"] is True
    assert merged_ok["emission_commitments_verified"] is True
    assert merged_ok["emission_commitments_consistency_ok"] is True
    assert merged_ok["emission_commitments_trust_status"] == "independently_pinned_registry_verified"
    assert merged_ok["emission_commitments_sha256"] == comm_file_sha
    assert merged_ok["provenance_verified"] is True
    assert merged_ok["text_controls_verified"] is True
    assert merged_ok["oracle_rescore_verified"] is True
    assert merged_ok["roster_complete"] is True
    assert all(set(r_pub.keys()) == rse._ACTIVE_RECORD_EXACT_KEYS for r_pub in merged_ok["records"])
    # Strict list vs tuple in _json_values_match (Astra #1h L:567)
    ok_lt, _ = rse._json_values_match([1, 2], (1, 2), path="lt")
    assert ok_lt is False

    # Attack A: Invented text-control family with prop_r2=100.0 (Astra #1e!) -> REJECTED!
    atk_a = json.loads(json.dumps(base_active_shard))
    atk_a["frozen_text_controls"] = [
        {
            "study_id": synth_study.study_id,
            "law_id": "synth_law_0",
            "draw_idx": 0,
            "content_free_text_controls": {"families": {"invented": {"prop_r2": 100.0, "within_ctx_prop_r2": 0.0}}},
            "tokenizer_surface_controls": {"families": {"invented": {"prop_r2": 100.0, "within_ctx_prop_r2": 0.0}}},
        }
    ]
    p_a = tmp_path / "atk_a.json"
    p_a.write_text(json.dumps(atk_a), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_text_controls"):
        rse.merge_sealed_shards([p_a], tmp_path / "m_a.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack B: Plausible forged canonical text controls with shifted prop_r2=0.12345 -> REJECTED by live recomputation!
    atk_b = json.loads(json.dumps(base_active_shard))
    atk_b["frozen_text_controls"][0]["content_free_text_controls"]["families"]["sentence_len"]["prop_r2"] = 0.12345
    p_b = tmp_path / "atk_b.json"
    p_b.write_text(json.dumps(atk_b), encoding="utf-8")
    with pytest.raises(ValueError, match="Authenticated frozen_text_controls|mismatch"):
        rse.merge_sealed_shards([p_b], tmp_path / "m_b.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack C: Wrong law_id or draw_idx=-1 in frozen_text_controls -> REJECTED!
    atk_c = json.loads(json.dumps(base_active_shard))
    atk_c["frozen_text_controls"][0]["draw_idx"] = -1
    p_c = tmp_path / "atk_c.json"
    p_c.write_text(json.dumps(atk_c), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_text_controls"):
        rse.merge_sealed_shards([p_c], tmp_path / "m_c.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack D: Dirty record under clean shard header -> REJECTED!
    atk_d = json.loads(json.dumps(base_active_shard))
    atk_d["records"][0]["code_provenance"]["git_dirty"] = True
    atk_d["records"][0]["code_provenance"]["git_modified_count"] = 1
    p_d = tmp_path / "atk_d.json"
    p_d.write_text(json.dumps(atk_d), encoding="utf-8")
    with pytest.raises(ValueError, match="clean frozen provenance"):
        rse.merge_sealed_shards([p_d], tmp_path / "m_d.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack E: Caller expected_manifest_sha256 or expected_git_head contradicting immutable ACTIVE_SUITE_SPECS -> REJECTED!
    with pytest.raises(ValueError, match="contradicts"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_e1.json", predictions_dir=preds_dir, emission_commitments=comm_file, expected_manifest_sha256="b" * 64)
    with pytest.raises(ValueError, match="contradicts"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_e2.json", predictions_dir=preds_dir, emission_commitments=comm_file, expected_git_head="b" * 40)

    # Attack F: Disabling text controls OR oracle verification on ACTIVE -> REJECTED!
    with pytest.raises(ValueError, match="frozen_text_controls"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_f1.json", predictions_dir=preds_dir, emission_commitments=comm_file, require_text_controls=False)
    with pytest.raises(ValueError, match="oracle verification"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_f2.json", predictions_dir=preds_dir, emission_commitments=comm_file, verify_against_suite_oracles=False)

    # Attack G: Tampered outcome_scale or hte_power_regime in record -> REJECTED by expanded oracle rescore!
    atk_g = json.loads(json.dumps(base_active_shard))
    atk_g["records"][0]["outcome_scale"] = 99.0
    p_g = tmp_path / "atk_g.json"
    p_g.write_text(json.dumps(atk_g), encoding="utf-8")
    with pytest.raises(ValueError, match="Oracle score mismatch.*outcome_scale"):
        rse.merge_sealed_shards([p_g], tmp_path / "m_g.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack H: Altered mil_inner_folds in shard breaks roster_complete & authoritative_sealed_verified!
    atk_h = json.loads(json.dumps(base_active_shard))
    atk_h["mil_inner_folds"] = 2
    p_h = tmp_path / "atk_h.json"
    p_h.write_text(json.dumps(atk_h), encoding="utf-8")
    merged_h = rse.merge_sealed_shards([p_h], tmp_path / "m_h.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    assert merged_h["roster_complete"] is False and merged_h["authoritative_sealed_verified"] is False

    # Attack I: Missing pinned expected_git_head or manifest_sha256 in ACTIVE_SUITE_SPECS -> REJECTED!
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", {**synth_spec_pinned, "manifest_sha256": None})
    with pytest.raises(ValueError, match="manifest_sha256"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_i1.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", {**synth_spec_pinned, "expected_git_head": None})
    with pytest.raises(ValueError, match="expected_git_head"):
        rse.merge_sealed_shards([p_valid], tmp_path / "m_i2.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec_pinned)

    # M1g P0-D04: ALL 10 External Astra Audit #1f & Internal Audit #1f (#828 M1f-MERGER-1) attacks!
    # Attack J: Injecting optional `delta_prop_r2_above_has_notes: 0.99` on full-note control family -> REJECTED!
    atk_j = json.loads(json.dumps(base_active_shard))
    atk_j["frozen_text_controls"][0]["content_free_text_controls"]["families"]["sentence_len"]["delta_prop_r2_above_has_notes"] = 0.99
    p_j = tmp_path / "atk_j.json"
    p_j.write_text(json.dumps(atk_j), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_text_controls|mismatch|keys"):
        rse.merge_sealed_shards([p_j], tmp_path / "m_j.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack K: Altering `cate_r2` in `frozen_text_controls` -> REJECTED!
    atk_k = json.loads(json.dumps(base_active_shard))
    atk_k["frozen_text_controls"][0]["content_free_text_controls"]["families"]["sentence_len"]["cate_r2"] = 0.99
    p_k = tmp_path / "atk_k.json"
    p_k.write_text(json.dumps(atk_k), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_text_controls|mismatch"):
        rse.merge_sealed_shards([p_k], tmp_path / "m_k.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack L: Boolean `seed=False` or `draw_idx=False` in shard/record -> REJECTED!
    atk_l1 = json.loads(json.dumps(base_active_shard))
    atk_l1["seed"] = False
    p_l1 = tmp_path / "atk_l1.json"
    p_l1.write_text(json.dumps(atk_l1), encoding="utf-8")
    with pytest.raises(ValueError, match="strict integer|seed"):
        rse.merge_sealed_shards([p_l1], tmp_path / "m_l1.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    atk_l2 = json.loads(json.dumps(base_active_shard))
    atk_l2["records"][0]["draw_idx"] = False
    p_l2 = tmp_path / "atk_l2.json"
    p_l2.write_text(json.dumps(atk_l2), encoding="utf-8")
    with pytest.raises(ValueError, match="strict integer|draw_idx"):
        rse.merge_sealed_shards([p_l2], tmp_path / "m_l2.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack M: Omitting mandatory `plan_version` / `seed` / `mil_inner_folds` from ACTIVE shard -> REJECTED!
    for omit_k in ("plan_version", "seed", "mil_inner_folds", "n_draws"):
        atk_m = json.loads(json.dumps(base_active_shard))
        del atk_m[omit_k]
        p_m = tmp_path / f"atk_m_{omit_k}.json"
        p_m.write_text(json.dumps(atk_m), encoding="utf-8")
        with pytest.raises(ValueError, match=omit_k):
            rse.merge_sealed_shards([p_m], tmp_path / f"m_m_{omit_k}.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack N: Tampering deterministic record fields (`selected_alpha`, `is_null_cate`, `ate_eif_se_n`,
    # `neural_mil_inner_folds`, `cate_r2`, `qini_ratio`, `estimator_config`) -> ALL REJECTED!
    for field_nm, bad_val in (
        ("selected_alpha", 0.999),
        ("is_null_cate", False),
        ("ate_eif_se_n", 999.0),
        ("neural_mil_inner_folds", 99),
        ("cate_r2", 0.99),
        ("qini_ratio", 999.0),
    ):
        atk_n = json.loads(json.dumps(base_active_shard))
        atk_n["records"][0][field_nm] = bad_val
        p_n = tmp_path / f"atk_n_{field_nm}.json"
        p_n.write_text(json.dumps(atk_n), encoding="utf-8")
        with pytest.raises(ValueError):
            rse.merge_sealed_shards([p_n], tmp_path / f"m_n_{field_nm}.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    atk_cfg = json.loads(json.dumps(base_active_shard))
    atk_cfg["records"][0]["estimator_config"]["use_wide_screen"] = True
    p_cfg = tmp_path / "atk_cfg.json"
    p_cfg.write_text(json.dumps(atk_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="estimator_config"):
        rse.merge_sealed_shards([p_cfg], tmp_path / "m_cfg.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack O: Stripping `audit_diagnostics_json` from ACTIVE `.npz` -> REJECTED!
    preds_no_diag = tmp_path / "synth_preds_no_diag"
    preds_no_diag.mkdir(parents=True, exist_ok=True)
    atk_o = json.loads(json.dumps(base_active_shard))
    for art in atk_o["prediction_artifacts"]:
        orig_npz = preds_dir / art["file"]
        out_npz = preds_no_diag / art["file"]
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        with np.load(orig_npz, allow_pickle=False) as zf:
            kept = {k: zf[k] for k in zf.files if k != "audit_diagnostics_json"}
        np.savez_compressed(out_npz, **kept)
    p_o = tmp_path / "atk_o.json"
    p_o.write_text(json.dumps(atk_o), encoding="utf-8")
    with pytest.raises(ValueError, match="audit_diagnostics_json"):
        rse.merge_sealed_shards([p_o], tmp_path / "m_o.json", predictions_dir=preds_no_diag, emission_commitments=comm_file)

    # Attack P: Valid-looking substituted encoder digest `"1"*64` not matching pinned `"c"*64` -> REJECTED!
    atk_p = json.loads(json.dumps(base_active_shard))
    atk_p["code_provenance"]["clinical_encoder_provenance"]["weights_sha256"] = "1" * 64
    for r_p in atk_p["records"]:
        r_p["code_provenance"]["clinical_encoder_provenance"]["weights_sha256"] = "1" * 64
    p_p = tmp_path / "atk_p.json"
    p_p.write_text(json.dumps(atk_p), encoding="utf-8")
    with pytest.raises(ValueError, match="weights_sha256|provenance"):
        rse.merge_sealed_shards([p_p], tmp_path / "m_p.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # Attack Q: `run_laws_shard` preflight rejects live manifest mismatch & unauthorized `law_id` BEFORE fitting!
    def _mock_clean_fake_head(cmd, *args, **kwargs):
        if "rev-parse" in cmd:
            return _sp.CompletedProcess(cmd, 0, stdout=fake_head + "\n", stderr="")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_sp, "run", _mock_clean_fake_head)
    monkeypatch.setattr(rse, "capture_code_provenance", lambda: clean_synth_prov)
    with pytest.raises(RuntimeError, match="unauthorized.*law_id"):
        class _BadLaw:
            law_id = "injected_unauthorized_law"
        rse.run_laws_shard(
            "_synthetic_active_test_suite",
            [_BadLaw()],
            n_draws=1,
            save_predictions_dir=tmp_path,
            include_text_controls=True,
            confirm_frozen_clean_head=True,
        )
    bad_man_prov = {**clean_synth_prov, "benchmark_manifests": {"_synthetic_active_test_suite": "9" * 64}}
    monkeypatch.setattr(rse, "capture_code_provenance", lambda: bad_man_prov)
    with pytest.raises(RuntimeError, match="manifest"):
        rse.run_laws_shard(
            "_synthetic_active_test_suite",
            [_SynthLaw()],
            n_draws=1,
            save_predictions_dir=tmp_path,
            include_text_controls=True,
            confirm_frozen_clean_head=True,
        )
    monkeypatch.setattr(_sp, "run", orig_sp_run)

    # M1h/M1i P0-D04: ALL External Astra Audit #1g/#1h & #857 authoritative merger + coordinated self-rehash attacks!
    mil_idx = next(i for i, r_i in enumerate(base_active_shard["records"]) if r_i["estimator_config"].get("use_neural_mil"))

    def _mutate_npz_diag(
        tag: str,
        mut_diag_fn,
        *,
        mut_rec_fn=None,
        mut_art_fn=None,
        rehash_art: bool = False,
        refresh_independent_comm: bool = False,
    ):
        pdir_m = tmp_path / f"preds_m1i_{tag}"
        pdir_m.mkdir(parents=True, exist_ok=True)
        sh_m = json.loads(json.dumps(base_active_shard))
        for i_a, art_m in enumerate(sh_m["prediction_artifacts"]):
            src_npz = preds_dir / art_m["file"]
            dst_npz = pdir_m / art_m["file"]
            with np.load(src_npz, allow_pickle=False) as zf:
                d_kw = {k: zf[k] for k in zf.files}
            if i_a == mil_idx:
                diag_obj = json.loads(str(d_kw["audit_diagnostics_json"].item()))
                diag_obj = mut_diag_fn(diag_obj)
                d_kw["audit_diagnostics_json"] = np.asarray(json.dumps(diag_obj, sort_keys=True, allow_nan=False))
                if rehash_art:
                    new_dsha = rse._compute_audit_diagnostics_sha256(diag_obj)
                    new_bsha = rse._compute_prediction_bundle_sha256(art_m["prediction_sha256"], new_dsha)
                    m_obj = json.loads(str(d_kw["digest_meta_json"].item()))
                    m_obj["audit_diagnostics_sha256"] = new_dsha
                    m_obj["prediction_bundle_sha256"] = new_bsha
                    d_kw["digest_meta_json"] = np.asarray(json.dumps(m_obj, sort_keys=True, allow_nan=False))
                    art_m["audit_diagnostics_sha256"] = new_dsha
                    art_m["prediction_bundle_sha256"] = new_bsha
                    sh_m["records"][i_a]["audit_diagnostics_sha256"] = new_dsha
                    sh_m["records"][i_a]["prediction_bundle_sha256"] = new_bsha
            np.savez_compressed(dst_npz, **d_kw)
            if rehash_art and i_a == mil_idx:
                art_m["npz_file_sha256"] = hashlib.sha256(dst_npz.read_bytes()).hexdigest()
            if mut_art_fn is not None and i_a == mil_idx:
                mut_art_fn(art_m)
        if mut_rec_fn is not None:
            mut_rec_fn(sh_m["records"][mil_idx])
        use_comm: Path = comm_file
        if refresh_independent_comm:
            # Used ONLY to prove structural/simplex/schema/nested-diag guards fail EVEN IF pinned commitments matched!
            c_ref = tmp_path / f"comm_ref_{tag}.jsonl"
            c_ref.write_text(
                "\n".join(
                    json.dumps(
                        rse._make_emission_commitment_entry(
                            a_i,
                            suite="_synthetic_active_test_suite",
                            code_provenance=clean_synth_prov,
                            manifest_key="_synthetic_active_test_suite",
                        ),
                        sort_keys=True,
                    )
                    for a_i in sh_m["prediction_artifacts"]
                )
                + "\n",
                encoding="utf-8",
            )
            use_comm = c_ref
            c_ref_sha = hashlib.sha256(c_ref.read_bytes()).hexdigest()
            monkeypatch.setitem(
                rse.ACTIVE_SUITE_SPECS,
                "_synthetic_active_test_suite",
                {**synth_spec_pinned, "emission_commitments_sha256": c_ref_sha},
            )
        p_m1i = tmp_path / f"m1i_{tag}.json"
        p_m1i.write_text(json.dumps(sh_m), encoding="utf-8")
        try:
            with pytest.raises(ValueError):
                rse.merge_sealed_shards([p_m1i], tmp_path / f"out_m1i_{tag}.json", predictions_dir=pdir_m, emission_commitments=use_comm)
        finally:
            if refresh_independent_comm:
                monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec_pinned)

    # 1. Empty `{}` audit_diagnostics_json + altered record alpha -> REJECTED!
    _mutate_npz_diag("empty_diag", lambda _: {}, mut_rec_fn=lambda r: r.__setitem__("selected_alpha", 0.99), rehash_art=True, refresh_independent_comm=True)
    # 2. Coordinated alteration of record & saved alpha (BOTH un-rehashed AND fully self-rehashed!) -> REJECTED!
    _mutate_npz_diag("coord_alpha_nohash", lambda d: {**d, "selected_alpha": 0.99}, mut_rec_fn=lambda r: r.__setitem__("selected_alpha", 0.99), rehash_art=False)
    _mutate_npz_diag(
        "coord_alpha_rehash",
        lambda d: {**d, "selected_alpha": 0.99, "oof_selection": {"selected_alpha": 0.99}},
        mut_rec_fn=lambda r: r.__setitem__("selected_alpha", 0.99),
        rehash_art=True,
    )
    # 2b. M1i Coordinated self-rehash (rehash_art=True!) of neural_numeric_active, balance_max_smd, & MIL weights -> ALL REJECTED!
    _mutate_npz_diag(
        "coord_nn_rehash",
        lambda d: {**d, "neural_numeric_active": False},
        mut_rec_fn=lambda r: r.__setitem__("neural_numeric_active", False),
        rehash_art=True,
    )
    _mutate_npz_diag(
        "coord_smd_rehash",
        lambda d: {**d, "balance_max_smd": 999.0},
        mut_rec_fn=lambda r: r.__setitem__("balance_max_smd", 999.0),
        rehash_art=True,
    )
    bad_w = {"mil_prop": -1.0, "ridge": 2.0}
    _mutate_npz_diag(
        "coord_neg_weights_simplex",
        lambda d: {**d, "prop_weights": bad_w},
        mut_rec_fn=lambda r: (
            r.__setitem__("prop_weights", bad_w),
            r.__setitem__("mil_weight_summary", rse.compute_unconditional_mil_weight_summary({**r, "prop_weights": bad_w})),
        ),
        rehash_art=True,
        refresh_independent_comm=True,  # Rejected by simplex [0, 1] bound EVEN WITH refreshed commitment!
    )
    # 2c. M1i Exact closed audit_diagnostics_json schema (extra key AND missing nullable Riesz key -> REJECTED even with refreshed commitment!)
    _mutate_npz_diag("extra_diag_key", lambda d: {**d, "unrecognized_key": 1}, rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("missing_riesz_key", lambda d: {k: v for k, v in d.items() if k != "riesz_weights_arm0"}, rehash_art=True, refresh_independent_comm=True)
    # 2d. M1i Artifact inventory `n_q` and `abstained` independent tampering -> REJECTED!
    _mutate_npz_diag("art_nq_tamper", lambda d: d, mut_art_fn=lambda a: a.__setitem__("n_q", 999))
    _mutate_npz_diag("art_abstained_tamper", lambda d: d, mut_art_fn=lambda a: a.__setitem__("abstained", True))
    # 2e. M1i (#857 M1h-MERGER) Remaining 17 `_extract_record` `pred.extra` fields authenticated (record-only AND coordinated rehash!)
    for extra_k, extra_bad in (
        ("neural_mil_mode", "forged_mode"),
        ("neural_mil_dina_accepted_fits", 999),
        ("n_num_km_clusters_mean", 99.0),
    ):
        atk_ex = json.loads(json.dumps(base_active_shard))
        atk_ex["records"][mil_idx][extra_k] = extra_bad
        p_ex = tmp_path / f"m1i_ex_{extra_k}.json"
        p_ex.write_text(json.dumps(atk_ex), encoding="utf-8")
        with pytest.raises(ValueError):
            rse.merge_sealed_shards([p_ex], tmp_path / f"out_ex_{extra_k}.json", predictions_dir=preds_dir, emission_commitments=comm_file)
        _mutate_npz_diag(
            f"coord_ex_{extra_k}",
            lambda d, k=extra_k, v=extra_bad: {**d, k: v},
            mut_rec_fn=lambda r, k=extra_k, v=extra_bad: r.__setitem__(k, v),
            rehash_art=True,
        )
    # 3-6. Altered/null MIL fold count & encoder digests -> REJECTED (even with refreshed commitment!)
    _mutate_npz_diag("npz_mil_folds", lambda d: {**d, "neural_mil_inner_folds": 99}, mut_rec_fn=lambda r: r.__setitem__("neural_mil_inner_folds", 99), rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("null_mil_folds", lambda d: {**d, "neural_mil_inner_folds": None}, mut_rec_fn=lambda r: r.__setitem__("neural_mil_inner_folds", None), rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("null_mil_wsha", lambda d: {**d, "neural_mil_weights_sha256": None}, mut_rec_fn=lambda r: r.__setitem__("neural_mil_weights_sha256", None), rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("null_mil_tsha", lambda d: {**d, "neural_mil_tokenizer_sha256": None}, mut_rec_fn=lambda r: r.__setitem__("neural_mil_tokenizer_sha256", None), rehash_art=True, refresh_independent_comm=True)
    # 7-11. Record-level field mutations & strict type checks -> ALL REJECTED!
    atk_nn = json.loads(json.dumps(base_active_shard))
    atk_nn["records"][mil_idx]["neural_numeric_active"] = False
    p_nn = tmp_path / "m1h_flip_nn.json"
    p_nn.write_text(json.dumps(atk_nn), encoding="utf-8")
    with pytest.raises(ValueError, match="neural_numeric_active"):
        rse.merge_sealed_shards([p_nn], tmp_path / "out_nn.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    atk_smd = json.loads(json.dumps(base_active_shard))
    atk_smd["records"][mil_idx]["balance_max_smd"] = 999.0
    p_smd = tmp_path / "m1h_smd.json"
    p_smd.write_text(json.dumps(atk_smd), encoding="utf-8")
    with pytest.raises(ValueError, match="balance_max_smd"):
        rse.merge_sealed_shards([p_smd], tmp_path / "out_smd.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    atk_mws = json.loads(json.dumps(base_active_shard))
    atk_mws["records"][mil_idx]["mil_weight_summary"]["prop_mil_weight"] = 0.99
    p_mws = tmp_path / "m1h_mws.json"
    p_mws.write_text(json.dumps(atk_mws), encoding="utf-8")
    with pytest.raises(ValueError, match="mil_weight_summary"):
        rse.merge_sealed_shards([p_mws], tmp_path / "out_mws.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    atk_b2i = json.loads(json.dumps(base_active_shard))
    atk_b2i["records"][mil_idx]["estimator_config"]["use_neural_mil"] = 1
    p_b2i = tmp_path / "m1h_b2i.json"
    p_b2i.write_text(json.dumps(atk_b2i), encoding="utf-8")
    with pytest.raises(ValueError, match="strict bool|estimator_config"):
        rse.merge_sealed_shards([p_b2i], tmp_path / "out_b2i.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    atk_i2f = json.loads(json.dumps(base_active_shard))
    atk_i2f["records"][0]["n_ctx"] = 60.0
    p_i2f = tmp_path / "m1h_i2f.json"
    p_i2f.write_text(json.dumps(atk_i2f), encoding="utf-8")
    with pytest.raises(ValueError, match="strict int|n_ctx"):
        rse.merge_sealed_shards([p_i2f], tmp_path / "out_i2f.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    # 11b. M1i/M1j Dropping ANY of the 6 nullable oracle-rescore fields -> ALL 6 REJECTED (Astra #1h §3.3 F)!
    for drop_k in ("abstention_reason", "manski_ate_bound", "qini_ratio", "cont_r2_ratio", "arm_r2_ratio", "rmst_r2_ratio"):
        atk_drop = json.loads(json.dumps(base_active_shard))
        assert drop_k in atk_drop["records"][0]
        del atk_drop["records"][0][drop_k]
        p_drop = tmp_path / f"m1i_drop_{drop_k}.json"
        p_drop.write_text(json.dumps(atk_drop), encoding="utf-8")
        with pytest.raises(ValueError, match=f"(missing required field|closed schema mismatch).*{drop_k}"):
            rse.merge_sealed_shards([p_drop], tmp_path / f"out_drop_{drop_k}.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    # 11c. M1i/P0-03B Mandatory require_pred_digest_v2=True with matching 64-zero placeholder -> REJECTED!
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", {**synth_spec_pinned, "require_pred_digest_v2": True})
    atk_v2 = json.loads(json.dumps(base_active_shard))
    for r_v2, a_v2 in zip(atk_v2["records"], atk_v2["prediction_artifacts"]):
        r_v2["prediction_digest_v2"] = "0" * 64
        a_v2["prediction_digest_v2"] = "0" * 64
    p_v2 = tmp_path / "m1i_v2_placeholder.json"
    p_v2.write_text(json.dumps(atk_v2), encoding="utf-8")
    with pytest.raises(ValueError, match="digest_v2|digest|mismatch|strict|missing|unavailable"):
        rse.merge_sealed_shards([p_v2], tmp_path / "out_v2.json", predictions_dir=preds_dir, emission_commitments=comm_file)
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec_pinned)

    # 11d. M1j P0-D04 (ALL External Astra Audit #1i §3.3 B/C/D custody, closed-record, exact-eq, & nested-diag attacks!):
    # (B) Coordinated forged shard + coordinated refreshed caller ledger:
    #   - Against unpinned ACTIVE_SUITE_SPECS -> CANNOT confer authoritative_sealed_verified=True!
    #   - Against pinned ACTIVE_SUITE_SPECS -> REJECTED with ValueError!
    pdir_forge = tmp_path / "preds_m1j_forge_comm"
    pdir_forge.mkdir(parents=True, exist_ok=True)
    sh_forge = json.loads(json.dumps(base_active_shard))
    for i_a, art_f in enumerate(sh_forge["prediction_artifacts"]):
        src_npz = preds_dir / art_f["file"]
        dst_npz = pdir_forge / art_f["file"]
        with np.load(src_npz, allow_pickle=False) as zf:
            d_kw = {k: zf[k] for k in zf.files}
        if i_a == mil_idx:
            diag_f = json.loads(str(d_kw["audit_diagnostics_json"].item()))
            diag_f["selected_alpha"] = 0.75
            diag_f["oof_selection"] = {"selected_alpha": 0.75}
            d_kw["audit_diagnostics_json"] = np.asarray(json.dumps(diag_f, sort_keys=True, allow_nan=False))
            new_dsha = rse._compute_audit_diagnostics_sha256(diag_f)
            new_bsha = rse._compute_prediction_bundle_sha256(art_f["prediction_sha256"], new_dsha)
            m_obj = json.loads(str(d_kw["digest_meta_json"].item()))
            m_obj["audit_diagnostics_sha256"] = new_dsha
            m_obj["prediction_bundle_sha256"] = new_bsha
            d_kw["digest_meta_json"] = np.asarray(json.dumps(m_obj, sort_keys=True, allow_nan=False))
            art_f["audit_diagnostics_sha256"] = new_dsha
            art_f["prediction_bundle_sha256"] = new_bsha
            sh_forge["records"][i_a]["selected_alpha"] = 0.75
            sh_forge["records"][i_a]["audit_diagnostics_sha256"] = new_dsha
            sh_forge["records"][i_a]["prediction_bundle_sha256"] = new_bsha
        np.savez_compressed(dst_npz, **d_kw)
        if i_a == mil_idx:
            art_f["npz_file_sha256"] = hashlib.sha256(dst_npz.read_bytes()).hexdigest()
    comm_forged = tmp_path / "comm_forged_refresh.jsonl"
    comm_forged.write_text(
        "\n".join(
            json.dumps(
                rse._make_emission_commitment_entry(
                    a_i,
                    suite="_synthetic_active_test_suite",
                    code_provenance=clean_synth_prov,
                    manifest_key="_synthetic_active_test_suite",
                ),
                sort_keys=True,
            )
            for a_i in sh_forge["prediction_artifacts"]
        )
        + "\n",
        encoding="utf-8",
    )
    p_forge = tmp_path / "m1j_forge_shard.json"
    p_forge.write_text(json.dumps(sh_forge), encoding="utf-8")
    # Pinned registry REJECTS refreshed forged ledger immediately!
    with pytest.raises(ValueError, match="SHA-256|pinned"):
        rse.merge_sealed_shards([p_forge], tmp_path / "out_forge_pinned.json", predictions_dir=pdir_forge, emission_commitments=comm_forged)
    # Unpinned registry NEVER grants authoritative_sealed_verified=True to caller-forged ledger!
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec)
    m_forge_unpinned = rse.merge_sealed_shards(
        [p_forge], tmp_path / "out_forge_unpinned.json", predictions_dir=pdir_forge, emission_commitments=comm_forged
    )
    assert m_forge_unpinned["emission_commitments_verified"] is False
    assert m_forge_unpinned["authoritative_sealed_verified"] is False
    monkeypatch.setitem(rse.ACTIVE_SUITE_SPECS, "_synthetic_active_test_suite", synth_spec_pinned)

    # (C) Record-only mutations under pinned original ledger: extra conflicting keys, exact tol=0.0 stack weight,
    # missing required metadata keys (`suite`, `seed`, `runtime_sec`, `peak_vram_gib`), & negative runtime/vram!
    for c_tag, mut_fn in (
        ("extra_oof_selection", lambda r: r.__setitem__("oof_selection", {"selected_alpha": 999.0})),
        ("extra_riesz_w0", lambda r: r.__setitem__("riesz_weights_arm0", "malformed")),
        ("weight_eps_1e_9", lambda r: r.__setitem__("prop_weights", {"ridge": 1.0000000005})),
        ("omit_suite", lambda r: r.pop("suite")),
        ("omit_seed", lambda r: r.pop("seed")),
        ("omit_runtime_sec", lambda r: r.pop("runtime_sec")),
        ("omit_peak_vram_gib", lambda r: r.pop("peak_vram_gib")),
        ("neg_runtime_sec", lambda r: r.__setitem__("runtime_sec", -0.1)),
        ("neg_peak_vram_gib", lambda r: r.__setitem__("peak_vram_gib", -1.0)),
    ):
        atk_c_rec = json.loads(json.dumps(base_active_shard))
        non_mil_idx = next(i for i, rr in enumerate(atk_c_rec["records"]) if not rr["estimator_config"].get("use_neural_mil"))
        mut_fn(atk_c_rec["records"][non_mil_idx])
        p_crec = tmp_path / f"m1j_rec_{c_tag}.json"
        p_crec.write_text(json.dumps(atk_c_rec), encoding="utf-8")
        with pytest.raises(ValueError):
            rse.merge_sealed_shards([p_crec], tmp_path / f"out_rec_{c_tag}.json", predictions_dir=preds_dir, emission_commitments=comm_file)

    # (D) Malformed nested diagnostics & invalid MIL mode strings inside `.npz` (REJECTED EVEN with pinned refreshed commitment!)
    _mutate_npz_diag("bad_riesz_w0_str", lambda d: {**d, "riesz_weights_arm0": "bad_str"}, rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("bad_rmst_lrt_bool", lambda d: {**d, "rmst_support_lrt_diag": True}, rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag("bad_oof_sel_int", lambda d: {**d, "oof_selection": 123}, rehash_art=True, refresh_independent_comm=True)
    _mutate_npz_diag(
        "bad_mil_mode_str",
        lambda d: {**d, "neural_mil_mode": "forged_mode"},
        mut_rec_fn=lambda r: r.__setitem__("neural_mil_mode", "forged_mode"),
        rehash_art=True,
        refresh_independent_comm=True,
    )
    _mutate_npz_diag(
        "bad_mil_int_mode_str",
        lambda d: {**d, "neural_mil_integration_mode": "bogus_mode"},
        mut_rec_fn=lambda r: r.__setitem__("neural_mil_integration_mode", "bogus_mode"),
        rehash_art=True,
        refresh_independent_comm=True,
    )

    # 12. Live preflight resolves ONLY canonical registry LawSpec (caller replacement law NEVER sampled!)
    caller_sampled = {"called": False}

    class _ReplacementLaw:
        law_id = "synth_law_0"

        def sample_draw(self, d: int):
            caller_sampled["called"] = True
            raise AssertionError("Caller replacement law MUST NEVER be sampled!")

    class _StopCtor(RuntimeError):
        pass

    monkeypatch.setattr(_sp, "run", _mock_clean_fake_head)
    monkeypatch.setattr(rse, "capture_code_provenance", lambda: clean_synth_prov)
    monkeypatch.setattr(rse, "_build_estimator", lambda *a, **kw: (_ for _ in ()).throw(_StopCtor("sentinel")))
    with pytest.raises(_StopCtor, match="sentinel"):
        rse.run_laws_shard(
            "_synthetic_active_test_suite",
            [_ReplacementLaw()],
            n_draws=1,
            save_predictions_dir=tmp_path / "preflight_preds",
            include_text_controls=True,
            confirm_frozen_clean_head=True,
        )
    assert caller_sampled["called"] is False, "run_laws_shard sampled caller-supplied replacement law!"
    monkeypatch.setattr(_sp, "run", orig_sp_run)

    # Verify authenticated `frozen_text_controls` published from independent fresh recomputation
    assert len(merged_ok["frozen_text_controls"]) == 1
    assert merged_ok["frozen_text_controls"][0]["study_id"] == synth_study.study_id
