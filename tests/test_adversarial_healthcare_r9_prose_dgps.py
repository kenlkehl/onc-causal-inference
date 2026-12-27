"""Comprehensive unit, anti-shortcut, integrity, and secrecy-firewall test suite for
Round 9 Supplemental Realistic Oncology-Prose Stress Bank — Rev 4 Multi-Note Edition
(`adv_r9_prose_dev` & `adv_r9_prose_sealed`).

Strictly ZERO causal estimator fits on ``adv_r9_prose_dev``, ``adv_r9_prose_sealed``, or
any retired/core suite — tests ONLY frozen bank integrity, SHA-256 commitments, exact
pinned 50-tokenizer custody (P2-01), pinned manifest hashes & all-48-draw query-prefix
invariance (P2-02), ALL 5 External Astra Audit #1 P0-01 content-free sentence-shape &
ordered-word-length probes (isolated kernels + reconstructed longitudinal charts),
all-48-draw structural prefix/total/footer floors (P1-01), broadened 1-6 trailing note
counts with explicit chunked single-note interior-block probes for notes[-1..-4] (P1-02),
full conservative rendered prior-suite 4-gram & embedded clinical-code disjointness (P1-03),
single shared exchangeable S3 skeleton inventory + per-patient randomized-order &
skeleton-grouped CV chronology across all 12 S3 draws (P1-04), synchronized masked-span
single-bit & 2-way/3-way word+char parities (P1-05), true 2-cohort paired numeric
randomization (GBDT + Spline) + all-12-draw real-target dummy/parsing/order-blind/controls
+ display-rounding tie regression fixture (P1-06), exact S4 censoring-aware RMST Manski
& shifted-query Bayes marginalization, and strict Sealed-Split Secrecy Firewall on both
public docs.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import pytest
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r9_dgps as core_r9
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r9_prose_dgps as pg
from oci.swarm_pipeline import neural_numeric as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
TINYONCBERT_DIR = Path("/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d")
MANIFEST_DOC = REPO_ROOT / "docs" / "swarm" / "round9" / "dgp_manifest_r9_prose.md"
PLAN_DOC = REPO_ROOT / "docs" / "swarm" / "round9" / "realistic_prose_stress_bank_plan.md"

# P2-02: Pinned Rev 4 cryptographic manifest digests (verified identically against recomputation!)
EXPECTED_DEV_MANIFEST_SHA256 = "a80ab312f167e91a1171bf2002b0665946122c551e19fffdb9225e41651a64a3"
EXPECTED_SEALED_MANIFEST_SHA256 = "9172bcefdef25efe2e96da61b4a8e70789c1d4f2726338c614a92a1c29a856fa"

# P2-01: Exact pinned 50 config-aware local HF tokenizer inventory (fail on ANY addition/removal/revision!)
PINNED_50_TOKENIZER_KEYS: frozenset[tuple[str, str, str]] = frozenset({
    ("0614fe83cada", "ce99033334b5", "none"),
    ("06b9509352d2", "507572b48868", "none"),
    ("07eced375cec", "none", "none"),
    ("0997f410c57a", "c49fd0dc3a8a", "7a4bd36a3715"),
    ("0fc88ec706f8", "af74b9972d00", "none"),
    ("0fc88ec706f8", "b0ffcc0bb1be", "none"),
    ("0fc88ec706f8", "ed7643816191", "none"),
    ("23abe2a8f564", "9c0d1f0d9ac1", "none"),
    ("3154f12784ae", "5e83f204f324", "39843582ec5b"),
    ("435667fab0c0", "b36688ed5a68", "none"),
    ("4d777ef5bdc1", "f0e6556339be", "none"),
    ("4da01372fe84", "b0ffcc0bb1be", "none"),
    ("4da01372fe84", "ed7643816191", "none"),
    ("5789a5bd784a", "5957353f2276", "none"),
    ("5f9e4d4901a9", "289e39e43629", "7a4bd36a3715"),
    ("5f9e4d4901a9", "4431cf3be3cf", "7a4bd36a3715"),
    ("5f9e4d4901a9", "95fd1f3fbf2e", "7a4bd36a3715"),
    ("5f9e4d4901a9", "95fd1f3fbf2e", "none"),
    ("5f9e4d4901a9", "ae4f4c26e2b8", "7a4bd36a3715"),
    ("6b9e4e7fb171", "e9c39c8eaa20", "none"),
    ("6e046044df8a", "3a72ec74c497", "none"),
    ("79489a52be45", "c4292abe69bd", "none"),
    ("7e226e34bfac", "b40a2e225560", "none"),
    ("7f332727f9a3", "6ff40ef5f720", "none"),
    ("83cdf8c3a34f", "76ee50ce0f16", "39843582ec5b"),
    ("91d9cf86906f", "626546e7c432", "none"),
    ("9355eae89d40", "310338e61ba3", "none"),
    ("9fd55248d51d", "e63346cc0052", "none"),
    ("a39eed58008c", "07fcef06f230", "none"),
    ("a39eed58008c", "a213591dfbd2", "none"),
    ("aeb13307a71a", "e171c5722e6e", "39843582ec5b"),
    ("b9e87783a977", "56a114b42f20", "39843582ec5b"),
    ("c0382117ea32", "889dc7103f92", "39843582ec5b"),
    ("c4d6854a7437", "ed7643816191", "none"),
    ("c4d6854a7437", "fe847890f9e9", "none"),
    ("c8eab352ec6b", "58a0af81aa9e", "39843582ec5b"),
    ("cc8d3a0ce364", "07c06dfe7534", "none"),
    ("cc8d3a0ce364", "5437419ca29c", "none"),
    ("cc8d3a0ce364", "626546e7c432", "none"),
    ("cc8d3a0ce364", "dedcf956e5c6", "none"),
    ("cd3384627aac", "a52bd7378fe5", "none"),
    ("d0432ad8b1c2", "0d4bbd84af72", "none"),
    ("d0432ad8b1c2", "4dc297016b57", "none"),
    ("d0432ad8b1c2", "dc3a0c262227", "none"),
    ("d241a60d5e8f", "c60e0b1c7f35", "none"),
    ("def76fb08697", "fdad45c33efd", "39843582ec5b"),
    ("df1d8d5ec5d0", "78aa7d93ce6b", "none"),
    ("df1d8d5ec5d0", "b64a40c1c702", "none"),
    ("eeaa9875b23b", "none", "none"),
    ("fe000e3ed39e", "77e6d30874c1", "7a4bd36a3715"),
})

DEV_LAWS = pg.get_adversarial_healthcare_r9_prose_dev_laws()
SEALED_LAWS = pg.get_adversarial_healthcare_r9_prose_sealed_eval_laws()
ALL_LAWS = DEV_LAWS + SEALED_LAWS
DEV_BY_FAM = {l.family_id: l for l in DEV_LAWS}
SEALED_BY_FAM = {l.family_id: l for l in SEALED_LAWS}

SECTION_HEADERS = ("HPI:", "Interval History:", "Labs/Imaging:", "A&P:")
SECTION_SPLIT_RE = re.compile(r"(HPI:|Interval History:|Labs/Imaging:|A&P:)")
WORD_RE = re.compile(r"[a-z]+")

# Target concept mask regexes for non-target residual boilerplate audit (exact parity with builder concept.mask_regex)
_MASK_REGEXES: dict[tuple[str, str], str] = {
    ("dev", "s1"): (
        r"\b(hemoptysis|blood-streaked|bloody|sputum|phlegm|expector\w*|"
        r"pneumonitis|pulmonary\s+inflam\w*|checkpoint\w*|"
        r"pericard\w*|effusion|fluid\s+collection)\b"
    ),
    ("dev", "s2"): (
        r"\b(neuropath\w*|paresthes\w*|tingl\w*|numb\w*|fingertip\w*|sensory|"
        r"hepatic|liver|lesion\w*|metastas\w*|enlarg\w*|growth|"
        r"mucositis|mucosal|mouth|oral\s+ulcer\w*|ulceration\w*|stomatitis|sores?)\b"
    ),
    ("dev", "s4"): (
        r"\b(skeletal|osseous|bone\s+pain|bone\s+ach\w*|aching|tender\w*|hips?|spine|"
        r"palmar[\s-]plantar|erythrodysesthesia|hand[\s-]foot|peeling|palms?|soles?|"
        r"venous|thrombo\w*|clot\w*|calf|lower[\s-]limb|dvt|doppler|ultrasonograph\w*)\b"
    ),
    ("sealed_eval", "s1"): (
        r"\b(hematuria|urinary\s+bleed\w*|urine|red[\s-]tinged|void\w*|"
        r"colitis|bowel\s+inflam\w*|autoimmune|immunotherapy\s+bowel|diarrhea\w*|"
        r"hydronephros\w*|kidney|renal|backup|collecting\s+system|ureter\w*)\b"
    ),
    ("sealed_eval", "s2"): (
        r"\b(orthostat\w*|postural|dizz\w*|lighthead\w*|faint\w*|standing|vertigo|"
        r"vertebr\w*|lytic|lucenc\w*|spinal|spine|marrow\s+defect|defect|"
        r"zoster|herpes|shingles|dermatom\w*|blister\w*|vesicl\w*|eruption\w*)\b"
    ),
    ("sealed_eval", "s4"): (
        r"\b(satiet\w*|postprandial|fullness|stomach\s+full\w*|small\s+meals?|after\s+meals?|"
        r"alopecia|scalp|hair|shedding|regrowth|"
        r"ascites|peritoneal|pelvic\s+fluid|free\s+fluid|abdominal\s+cavity)\b"
    ),
}


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    ws = _words(text)
    return {tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))}


def _collect_prior_suite_rendered_fourgrams() -> set[tuple[str, ...]]:
    """Conservative P1-03 union of ALL AST string-literal 4-grams AND ALL intra-module pairwise
    boundary 4-grams (incl. template-placeholder splits around `{...}`) across every non-prose file
    in `benchmarks/swarm_bench_v1/`."""
    bench_dir = Path(pg.__file__).resolve().parent
    fg: set[tuple[str, ...]] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "prose" in p.name:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        frags: list[list[str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if " " not in s and "{" not in s:
                    continue
                s_clean = re.sub(r"\{[^}]*\}", " ", s)
                fg.update(_fourgrams(s))
                fg.update(_fourgrams(s_clean))
                ws_all = _words(s_clean)
                if len(ws_all) >= 2:
                    frags.append(ws_all)
                if "{" in s:
                    for part in re.split(r"\{[^}]*\}", s):
                        pw = _words(part)
                        if len(pw) >= 1:
                            frags.append(pw)
        t1 = {tuple(w[-1:]) for w in frags if len(w) >= 1}
        t2 = {tuple(w[-2:]) for w in frags if len(w) >= 2}
        t3 = {tuple(w[-3:]) for w in frags if len(w) >= 3}
        h1 = {tuple(w[:1]) for w in frags if len(w) >= 1}
        h2 = {tuple(w[:2]) for w in frags if len(w) >= 2}
        h3 = {tuple(w[:3]) for w in frags if len(w) >= 3}
        for a in t1:
            for b in h3:
                fg.add(a + b)
        for a in t2:
            for b in h2:
                fg.add(a + b)
        for a in t3:
            for b in h1:
                fg.add(a + b)
    return fg


def _parse_sections(text: str) -> dict[str, str]:
    parts = SECTION_SPLIT_RE.split(text)
    assert len(parts) == 9 and not parts[0].strip()
    return {parts[i]: parts[i + 1].strip() for i in range(1, 9, 2)}


def _extract_p0_content_free_features(txts: list[str], *, structured_sections: bool = True) -> dict[str, object]:
    """Build ALL 5 Astra External Audit #1 P0-01 content-free representations (zero clinical vocabulary!)."""
    sent_surf_rows, sent_cw_rows, ord_wl_pos_rows, ord_wl_nopos_docs, punct_rows = [], [], [], [], []
    for t in txts:
        if structured_sections:
            secs = _parse_sections(t)
            blocks = [secs[h] for h in SECTION_HEADERS]
            max_s = 6
        else:
            blocks = [ln.strip() for ln in t.splitlines() if ln.strip()]
            blocks = (blocks + [""] * 8)[:8]
            max_s = 6
        r_ss, r_cw, r_wlp, r_pt = [], [], [], []
        wl_tokens: list[str] = []
        for body in blocks:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
            for si in range(max_s):
                if si < len(sents):
                    sx = sents[si]
                    ws = sx.split()
                    nw = max(len(ws), 1)
                    wls = [len(w.strip(".,!?;:-")) for w in ws]
                    r_cw.extend([len(sx), len(ws)])
                    r_ss.extend([
                        len(sx), len(ws), sum(wls) / nw, max(wls, default=0),
                        float(np.std(wls)) if wls else 0.0,
                        sx.count(","), sx.count("-"), sum(c.isupper() for c in sx),
                    ])
                    r_wlp.extend((wls + [0] * 14)[:14])
                    r_pt.extend([sx.count(","), sx.count("-"), sx.count("."), sx.count(";"), sx.count(":"), sum(c.isupper() for c in sx)])
                    wl_tokens.extend(f"w{x}" for x in wls)
                    wl_tokens.append("EOS")
                else:
                    r_cw.extend([0, 0])
                    r_ss.extend([0.0] * 8)
                    r_wlp.extend([0] * 14)
                    r_pt.extend([0] * 6)
        sent_surf_rows.append(r_ss)
        sent_cw_rows.append(r_cw)
        ord_wl_pos_rows.append(r_wlp)
        ord_wl_nopos_docs.append(" ".join(wl_tokens))
        punct_rows.append(r_pt)
    return {
        "sent_surf": np.asarray(sent_surf_rows, dtype=np.float64),
        "sent_cw": np.asarray(sent_cw_rows, dtype=np.float64),
        "ord_wl_pos": np.asarray(ord_wl_pos_rows, dtype=np.float64),
        "ord_wl_nopos_docs": ord_wl_nopos_docs,
        "punct": np.asarray(punct_rows, dtype=np.float64),
    }


def _discover_all_local_tokenizers() -> list[tuple[tuple[str, str, str], str, str, object]]:
    """Recursively enumerate ALL local model cache roots & nested snapshots, verifying EXACT set
    equality against PINNED_50_TOKENIZER_KEYS (P1-D01 / P2-01), loading strictly via config-aware
    AutoTokenizer.from_pretrained with local_files_only=True, trust_remote_code=False."""
    from transformers import AutoTokenizer

    roots = (
        TINYONCBERT_DIR,
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/data1/ken/models"),
        Path("/data1/vllm_cache/stage"),
        Path.home() / ".cache" / "grpo_local" / "root" / "models",
    )
    tfiles = ("tokenizer.json", "vocab.txt", "vocab.json", "spiece.model", "tokenizer.model")
    cfg_files = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
    supp_files = ("merges.txt",)
    skip_dirs = frozenset({"blobs", "refs", "xet", "chunk-cache", "__pycache__", "node_modules"})
    skip_pfx = ("datasets--", "spaces--", "kernels--", ".")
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
            dns[:] = [dn for dn in sorted(dns) if dn not in skip_dirs and not dn.startswith(skip_pfx)]
            for fname in tfiles:
                if fname in fns:
                    fp = d / fname
                    try:
                        if not fp.is_file() or fp.stat().st_size == 0:
                            continue
                        key = (_fhash(fp), _combo_hash(d, cfg_files), _combo_hash(d, supp_files))
                        by_key.setdefault(key, []).append((d, fname))
                        break
                    except OSError:
                        pass

    assert frozenset(by_key.keys()) == PINNED_50_TOKENIZER_KEYS, (
        f"P2-01 tokenizer custody mismatch: discovered={len(by_key)}, "
        f"extra={len(frozenset(by_key.keys()) - PINNED_50_TOKENIZER_KEYS)}, "
        f"missing={len(PINNED_50_TOKENIZER_KEYS - frozenset(by_key.keys()))}"
    )

    toks = []
    for key, items in sorted(by_key.items()):
        loaded = False
        for d, _ in items:
            try:
                t = AutoTokenizer.from_pretrained(str(d), local_files_only=True, trust_remote_code=False)
                toks.append((key, d.name, "auto", t))
                loaded = True
                break
            except Exception:
                pass
        assert loaded, f"Failed to load local tokenizer config {key} via config-aware AutoTokenizer"
    assert len(toks) == 50
    return toks


def _count_toks(entry: tuple[tuple[str, str, str], str, str, object], text: str) -> int:
    _, _, _, t = entry
    return int(len(t.encode(text, add_special_tokens=False)))  # type: ignore[attr-defined]


def _embed_tinyoncbert(
    texts: list[str],
    *,
    tail_tokens: int | None = None,
    para_pool: bool = False,
    window_chunks: tuple[int, int] | None = None,
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)
    mod = AutoModel.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)
    mod.eval()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mod.to(dev)

    def _encode_flat(batch_all: list[str], max_len: int = 512) -> np.ndarray:
        out_l = []
        for i in range(0, len(batch_all), 64):
            batch_t = batch_all[i : i + 64]
            if tail_tokens is not None:
                sliced = []
                for tx in batch_t:
                    ids = tok.encode(tx, add_special_tokens=False)[-tail_tokens:]
                    sliced.append(tok.decode(ids, skip_special_tokens=True))
                batch_t = sliced
            enc = tok(batch_t, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                out = mod(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                e = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            arr = e.cpu().numpy()
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            out_l.append(arr)
        return np.vstack(out_l)

    if window_chunks is not None:
        win, n_win = window_chunks
        flat = []
        for tx in texts:
            ids = tok.encode(tx, add_special_tokens=False)
            for wi in range(n_win):
                sl = ids[wi * win : (wi + 1) * win]
                flat.append(tok.decode(sl, skip_special_tokens=True) if sl else "")
        res = _encode_flat(flat, max_len=win + 4).reshape(len(texts), n_win * 384)
    elif para_pool:
        chunks = [[ln.strip() for ln in tx.splitlines() if ln.strip()] or [tx] for tx in texts]
        flat = [ln for row in chunks for ln in row]
        E_flat = _encode_flat(flat, max_len=256)
        pooled = []
        idx = 0
        for row in chunks:
            e = E_flat[idx : idx + len(row)]
            idx += len(row)
            pooled.append(np.concatenate([e.mean(axis=0), e.max(axis=0)]))
        res = np.vstack(pooled)
    else:
        res = _encode_flat(texts, max_len=512)
    if torch.cuda.is_available():
        del mod
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# 1. Manifests, Pinned Digests (P2-02), Disjointness, Embedded Codes, & Rendered 4-Grams (P1-03)
# ---------------------------------------------------------------------------


def test_manifests_sha256_locking_and_strict_disjointness():
    assert len(DEV_LAWS) == 4
    assert len(SEALED_LAWS) == 4
    assert pg.R9_PROSE_DEV_BANK_SHA256 not in ("PENDING_BUILD_FREEZE", "PENDING_REV4_SEALED_FREEZE")
    assert pg.R9_PROSE_SEALED_BANK_SHA256 not in ("PENDING_BUILD_FREEZE", "PENDING_REV4_SEALED_FREEZE")
    assert pg.R9_PROSE_DEV_BANK_SHA256 != pg.R9_PROSE_SEALED_BANK_SHA256

    for fn, tier, draws, expected_sha in (
        (pg.compute_r9_prose_dev_manifest, "adv_r9_prose_dev", tuple(range(4)), EXPECTED_DEV_MANIFEST_SHA256),
        (pg.compute_r9_prose_sealed_eval_manifest, "adv_r9_prose_sealed", tuple(range(8)), EXPECTED_SEALED_MANIFEST_SHA256),
    ):
        m = fn()
        assert m == fn()
        dig = m.pop("manifest_sha256")
        wire = json.dumps(m, sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert dig == hashlib.sha256(wire.encode("utf-8")).hexdigest()
        assert dig == expected_sha, f"P2-02 pinned manifest digest mismatch for {tier}: {dig} != {expected_sha}"
        assert m["tier"] == tier
        assert m["draws"] == draws

    assert set(l.law_id for l in DEV_LAWS).isdisjoint(l.law_id for l in SEALED_LAWS)
    assert set(l.stream for l in DEV_LAWS).isdisjoint(l.stream for l in SEALED_LAWS)
    assert pg._PROSE_DEV_ROOT != pg._PROSE_SEALED_ROOT
    assert pg._SURV_CFG["dev"]["horizon"] != pg._SURV_CFG["sealed_eval"]["horizon"]
    assert pg._SMALL_MANUAL_CFG["dev"]["d"] != pg._SMALL_MANUAL_CFG["sealed_eval"]["d"]
    assert set(pg._PROSE_ENCOUNTER_SETTINGS["dev"]).isdisjoint(pg._PROSE_ENCOUNTER_SETTINGS["sealed_eval"])

    # Verify prose_sealed S3 SI units are 100% disjoint from BOTH prose_dev AND core adv_r9_sealed!
    prose_dev_units = {d.split()[-1] for d in pg._S3_DISTRACTORS["dev"]}
    prose_sealed_units = {d.split()[-1] for d in pg._S3_DISTRACTORS["sealed_eval"]}
    core_sealed_units = set()
    for slot in (0, 2, 4):
        for uf in (0, 1):
            s_val, _ = core_r9._format_si_value("sealed_eval", slot, 3.0, uf)
            core_sealed_units.add(s_val.split()[-1])
    assert prose_sealed_units.isdisjoint(prose_dev_units)
    assert prose_sealed_units.isdisjoint(core_sealed_units)
    assert len(prose_dev_units) == 6 and len(prose_sealed_units) == 6

    # P1-03: Zero normalized clinical-code overlap against ALL embedded codes across ALL non-prose files (incl. numeric_notes_eval.py!)
    emb_code_re = re.compile(r"\b(?:[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?|[0-9]{5})\b")
    norm = lambda c: re.sub(r"[^A-Z0-9]", "", c.upper())
    bench_dir = Path(pg.__file__).resolve().parent
    prior_codes: set[str] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "prose" in p.name:
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m_c in emb_code_re.findall(node.value):
                    prior_codes.add(norm(m_c))

    dev_codes = {norm(c) for c in pg._PROSE_ROUTINE_CODES["dev"]["icd"] + pg._PROSE_ROUTINE_CODES["dev"]["cpt"]}
    sealed_codes = {norm(c) for c in pg._PROSE_ROUTINE_CODES["sealed_eval"]["icd"] + pg._PROSE_ROUTINE_CODES["sealed_eval"]["cpt"]}
    assert dev_codes.isdisjoint(sealed_codes)
    assert dev_codes.isdisjoint(prior_codes), f"Dev code overlap: {dev_codes & prior_codes}"
    assert sealed_codes.isdisjoint(prior_codes), f"Sealed code overlap: {sealed_codes & prior_codes}"

    for bad in (-1, 4, 8, True, False, np.bool_(True), 1.5, "0", None):
        with pytest.raises(ValueError):
            DEV_LAWS[0].sample_draw(bad)  # type: ignore[arg-type]


def test_frozen_bank_pool_sizes_balance_uniqueness_and_zero_rendered_prior_fourgrams():
    prior_fg = _collect_prior_suite_rendered_fourgrams()
    assert len(prior_fg) >= 1_000_000

    seen_global: set[str] = set()
    for split in ("dev", "sealed_eval"):
        bank = pg._load_prose_bank(split)
        for sc in ("s1", "s2", "s4"):
            mre = re.compile(_MASK_REGEXES[(split, sc)], re.IGNORECASE)
            for pl, exp_cur, exp_st in (("ctx", 200, 32), ("q", 48, 16)):
                for pools, metas, exp_n in (
                    (bank.discrete[(sc, pl)], bank.discrete_meta[(sc, pl)], exp_cur),
                    (bank.discrete_stale[(sc, pl)], bank.discrete_stale_meta[(sc, pl)], exp_st),
                ):
                    assert len(pools) == 8
                    ref_persona_srv = Counter(metas[0])
                    ref_persona = Counter(p for p, _ in metas[0])
                    assert ref_persona == {0: exp_n // 4, 1: exp_n // 4, 2: exp_n // 4, 3: exp_n // 4}
                    for c in range(8):
                        assert len(pools[c]) == exp_n
                        assert Counter(metas[c]) == ref_persona_srv
                        for txt in pools[c]:
                            wc = len(txt.split())
                            assert 180 <= wc <= 260, f"Word count {wc} out of [180,260]"
                            _parse_sections(txt)
                            assert not (_fourgrams(txt) & prior_fg), "P1-03 rendered prior-suite 4-gram leakage detected!"
                            th = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode()).hexdigest()
                            assert th not in seen_global, "Duplicate kernel text across pools/splits/k_curr vs k_stale!"
                            seen_global.add(th)
            for pl, exp_sh in (("ctx", 64), ("q", 32)):
                for part in ("ehr_a", "ehr_b_mid", "ehr_b_foot", "ehr_interim"):
                    shells = bank.ehr_shells[(sc, pl, part)]
                    assert len(shells) == exp_sh
                    for txt in shells:
                        assert not mre.search(txt), f"Target concept leaked into {split}/{sc}/{pl}/{part} EHR shell!"
                        for kh in SECTION_HEADERS:
                            assert kh not in txt, f"Kernel header {kh} inside EHR shell {part}!"
                        assert not (_fourgrams(txt) & prior_fg), "P1-03 rendered prior-suite 4-gram in EHR shell!"
                        th = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode()).hexdigest()
                        assert th not in seen_global
                        seen_global.add(th)

        # P1-04: Single shared exchangeable S3 inventory (512 ctx, 128 q)
        for pl, exp_n in (("ctx", 512), ("q", 128)):
            skels = bank.s3[(pl, "shared")]
            assert len(skels) == exp_n
            for txt in skels:
                wc = len(txt.split())
                assert 180 <= wc <= 260
                _parse_sections(txt)
                stripped = txt
                for ph in ("{{VAL_1}}", "{{VAL_2}}", "{{VAL_3}}", "{{DIST_1}}"):
                    assert txt.count(ph) == 1
                    stripped = stripped.replace(ph, " ")
                assert not re.search(r"\d", stripped)
                assert not (_fourgrams(stripped) & prior_fg), "P1-03 rendered prior-suite 4-gram in S3 skeleton!"
                th = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode()).hexdigest()
                assert th not in seen_global
                seen_global.add(th)
        for pl, exp_sh in (("ctx", 64), ("q", 32)):
            for part in ("ehr_a", "ehr_b_mid", "ehr_b_foot", "ehr_interim"):
                shells = bank.ehr_shells[("s3", pl, part)]
                assert len(shells) == exp_sh
                for txt in shells:
                    assert not re.search(r"\d", txt), f"Digit inside S3 EHR shell {split}/{pl}/{part}!"
                    _, vals_sh, _ = nn.extract_masked_clause_mentions_with_units(txt)
                    assert len(vals_sh) == 0, f"neural_numeric parsed mention in S3 EHR shell: {vals_sh}"
                    assert not (_fourgrams(txt) & prior_fg), "P1-03 rendered prior-suite 4-gram in S3 shell!"
                    th = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode()).hexdigest()
                    assert th not in seen_global
                    seen_global.add(th)


# ---------------------------------------------------------------------------
# 2. All-48-Draw Zero CV Duplication, Prefix Invariance (P2-02), Structural Floors (P1-01), & Dates (P2-04)
# ---------------------------------------------------------------------------


def test_all_48_draws_zero_cv_duplication_prefix_invariance_structural_floors_and_dates():
    from transformers import AutoTokenizer

    tok_tiny = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)
    prior_fg = _collect_prior_suite_rendered_fourgrams()

    for law in ALL_LAWS:
        for d in law.draws:
            st, tr = law.sample_draw(d)
            assert st.histories_ctx is not None and st.histories_q is not None
            assert st.manual_feature_names == ()
            assert st.study_id.startswith("r9p_") and len(st.study_id) == 24

            # P2-02: Bit-for-bit query-prefix invariance on n_q truncation verified INSIDE loop across ALL 48 draws!
            st_sub, tr_sub = replace(law, n_q=64).sample_draw(d)
            assert np.array_equal(st.X_manual_q[:64], st_sub.X_manual_q)
            assert st.histories_q[:64] == st_sub.histories_q
            assert np.array_equal(tr.mu0_q[:64], tr_sub.mu0_q)
            assert np.array_equal(tr.mu1_q[:64], tr_sub.mu1_q)
            assert np.array_equal(tr.cate_q[:64], tr_sub.cate_q)
            assert np.array_equal(tr.prop_q[:64], tr_sub.prop_q)

            if law.family_id == "prose_numeric_si_cont":
                # P1-01 & P1-04: ALL 12 S3 draws, BOTH cohorts, EVERY measurement visit!
                ctx_upairs, q_upairs = [], []
                for hs, u_out in ((st.histories_ctx, ctx_upairs), (st.histories_q, q_upairs)):
                    for h in hs:
                        sn = sorted(h.notes, key=lambda x: x.day)
                        assert 6 <= len(sn) <= 8
                        days = [nt.day for nt in sn]
                        assert len(set(days)) == len(days) and days == sorted(days) and days[-1] <= -1.0
                        assert not re.search(r"\d", sn[-1].text)
                        me, mr = pg._extract_s3_measurement_notes(h)
                        b0, b1 = me.text.split("\n\n"), mr.text.split("\n\n")
                        assert b0[:3] == b1[:3] and b0[3] != b1[3]
                        u_out.append(tuple(sorted((b0[3], b1[3]))))
                        for nt in (me, mr):
                            blks = nt.text.split("\n\n")
                            pl = len(tok_tiny.encode(f"{blks[0]}\n\n{blks[1]}\n\n{blks[2]}", add_special_tokens=False))
                            fl = len(tok_tiny.encode(blks[4], add_special_tokens=False))
                            tl = len(tok_tiny.encode(nt.text, add_special_tokens=False))
                            assert pl >= 713, f"P1-01 S3 prefix {pl} < 713 on {law.law_id} d={d}"
                            assert fl >= 163, f"P1-01 S3 footer {fl} < 163 on {law.law_id} d={d}"
                            assert 1100 <= tl <= 2350, f"P1-01 S3 total {tl} out of [1100,2350] on {law.law_id} d={d}"
                assert len(set(ctx_upairs)) == len(ctx_upairs)
                assert len(set(q_upairs)) == len(q_upairs)
                assert set(ctx_upairs).isdisjoint(q_upairs)
            else:
                # P1-01, P1-02, P2-04: ALL 36 discrete draws, BOTH cohorts, EVERY note-present patient!
                ctx_kcurr, q_kcurr, ctx_vcur, q_vcur = [], [], [], []
                for hs, k_out, v_out in ((st.histories_ctx, ctx_kcurr, ctx_vcur), (st.histories_q, q_kcurr, q_vcur)):
                    for h in hs:
                        if not h.notes:
                            continue
                        sn = sorted(h.notes, key=lambda x: x.day)
                        assert 6 <= len(sn) <= 13
                        days = [nt.day for nt in sn]
                        assert len(set(days)) == len(days) and days == sorted(days) and days[-1] <= -1.0
                        cur_nt = pg._extract_current_visit_note(h)
                        assert cur_nt is not None
                        assert -18.0 <= cur_nt.day <= -10.0, f"P2-04 cur_day={cur_nt.day} out of [-18,-10]"
                        prior_ds = [nt.day for nt in sn if nt.day < cur_nt.day]
                        trail_ds = [nt.day for nt in sn if nt.day > cur_nt.day]
                        assert all(-175.0 <= x <= cur_nt.day - 8.0 for x in prior_ds)
                        assert 1 <= len(trail_ds) <= 6 and all(cur_nt.day + 1.0 <= x <= -1.0 for x in trail_ds)
                        blks = cur_nt.text.split("\n\n")
                        pl = len(tok_tiny.encode(f"{blks[0]}\n\n{blks[1]}\n\n{blks[2]}", add_special_tokens=False))
                        fl = len(tok_tiny.encode(blks[4], add_special_tokens=False))
                        tl = len(tok_tiny.encode(cur_nt.text, add_special_tokens=False))
                        assert pl >= 688, f"P1-01 discrete prefix {pl} < 688 on {law.law_id} d={d}"
                        assert fl >= 163, f"P1-01 discrete footer {fl} < 163 on {law.law_id} d={d}"
                        assert 1100 <= tl <= 2350, f"P1-01 discrete total {tl} out of [1100,2350] on {law.law_id} d={d}"
                        k_out.append(blks[3])
                        v_out.append(cur_nt.text)
                assert len(set(ctx_kcurr)) == len(ctx_kcurr)
                assert len(set(q_kcurr)) == len(q_kcurr)
                assert set(ctx_kcurr).isdisjoint(q_kcurr)
                assert len(set(ctx_vcur)) == len(ctx_vcur) and len(set(q_vcur)) == len(q_vcur) and set(ctx_vcur).isdisjoint(q_vcur)
                # P1-03 inter-block seam check on assembled Current Visit notes of reference draw
                if d == 0:
                    for v_txt in q_vcur[:64]:
                        assert not (_fourgrams(v_txt) & prior_fg), f"P1-03 inter-block seam 4-gram on {law.law_id}"


def test_exact_census_oracles_ric_zero_marginal_s4_orthogonal_shift_and_small_manual_tv():
    for law in (DEV_BY_FAM["prose_ric_confounded_null_bin"], SEALED_BY_FAM["prose_ric_confounded_null_bin"]):
        ref = pg._reference(law)
        t = pg._census_population(law)
        assert ref.ate == 0.0 and ref.cate_sd == 0.0
        assert abs(ref.naive_bias) / math.sqrt(ref.eif_variance / law.n_ctx) >= 12.0
        for j in range(t.x.shape[1]):
            xj = t.x[:, j].astype(float)
            mx = float(t.mass @ xj)
            assert abs(float(t.mass @ ((xj - mx) * (t.prop - float(t.mass @ t.prop))))) < 1e-14
            assert abs(float(t.mass @ ((xj - mx) * (t.a0.mu - float(t.mass @ t.a0.mu))))) < 1e-14

    for law in (DEV_BY_FAM["prose_powered_cate_cont"], SEALED_BY_FAM["prose_powered_cate_cont"]):
        ref = pg._reference(law)
        t = pg._census_population(law)
        assert ref.z >= 8.0
        for b1 in (-1, 1):
            for b2 in (-1, 1):
                for b3 in (-1, 1):
                    m = float(t.mass[(t.x[:, 1] == b1) & (t.x[:, 2] == b2) & (t.x[:, 3] == b3)].sum())
                    assert abs(m - 0.125) < 1e-12

    for law in (DEV_BY_FAM["prose_whole_mod_missing_rmst"], SEALED_BY_FAM["prose_whole_mod_missing_rmst"]):
        t = pg._census_population(law)
        ref = pg._reference(law)
        cfg = pg._SURV_CFG[law.split]
        H = float(cfg["horizon"])
        assess = np.array(cfg["assess"], dtype=np.float64)
        censor = np.array(cfg["censor"], dtype=np.float64)
        assert float(min(t.a0.follow[:, -1].min(), t.a1.follow[:, -1].min())) >= 0.35
        diff_early = t.a1.hazard[:, 0] - t.a0.hazard[:, 0]
        diff_late = t.a1.hazard[:, 3] - t.a0.hazard[:, 3]
        assert np.any((diff_early > 0.02) & (diff_late < -0.02))

        ev_times = np.append(assess, H)
        c_times = np.append(censor, H)
        el_arms, eh_arms = [], []
        for arm in (t.a0, t.a1):
            h_a, g_a = arm.hazard, arm.follow
            assert h_a is not None and g_a is not None
            s_a = np.column_stack((
                np.ones(len(h_a)),
                1.0 - h_a[:, 0],
                (1.0 - h_a[:, 0]) * (1.0 - h_a[:, 1]),
                (1.0 - h_a[:, 0]) * (1.0 - h_a[:, 1]) * (1.0 - h_a[:, 2]),
                np.prod(1.0 - h_a, axis=1),
            ))
            pf = np.column_stack((s_a[:, 0] * h_a[:, 0], s_a[:, 1] * h_a[:, 1], s_a[:, 2] * h_a[:, 2], s_a[:, 3] * h_a[:, 3], s_a[:, 4]))
            pc = np.column_stack((1.0 - g_a[:, 1], g_a[:, 1] - g_a[:, 2], g_a[:, 2] - g_a[:, 3], g_a[:, 3]))
            mu_cp = pf @ ev_times
            var_cp = np.sum(pf * ((ev_times[None, :] - mu_cp[:, None]) ** 2), axis=1)
            assert float(np.max(np.abs(mu_cp - arm.mu))) <= 1e-12
            assert float(np.max(np.abs(var_cp - arm.variance))) <= 1e-10
            el_a, eh_a, eif_sq, eif_first = np.zeros(len(h_a)), np.zeros(len(h_a)), np.zeros(len(h_a)), np.zeros(len(h_a))
            rem_after = np.zeros((len(h_a), 4))
            for k in range(4):
                rem_after[:, k] = (pf[:, k + 1 :] @ ev_times[k + 1 :]) / np.maximum(s_a[:, k + 1], 1e-15)
            for jf, tf in enumerate(ev_times):
                for jc, tc in enumerate(c_times):
                    w_fc = pf[:, jf] * pc[:, jc]
                    obs_t = min(float(tf), float(tc))
                    cens_early = (float(tc) < float(tf)) and (float(tc) < H)
                    el_a += w_fc * obs_t
                    eh_a += w_fc * (H if cens_early else obs_t)
                    psi_m = np.zeros(len(h_a))
                    for k in range(4):
                        if float(assess[k]) <= obs_t and float(tf) >= float(assess[k]):
                            d_n = 1.0 if jf == k else 0.0
                            psi_m += (float(assess[k]) - rem_after[:, k]) * (d_n - h_a[:, k]) / np.maximum(g_a[:, k], 1e-15)
                    eif_first += w_fc * psi_m
                    eif_sq += w_fc * (psi_m ** 2)
            assert float(np.max(np.abs(eif_first))) <= 1e-12
            assert float(np.max(np.abs(eif_sq - arm.residual))) <= 1e-10
            el_arms.append(el_a)
            eh_arms.append(eh_a)

        assert ref.unstratified_manski_bounds is not None
        m_lo_exp = float(t.mass @ (t.prop * el_arms[1])) - float(t.mass @ ((1.0 - t.prop) * eh_arms[0] + t.prop * H))
        m_hi_exp = float(t.mass @ (t.prop * eh_arms[1] + (1.0 - t.prop) * H)) - float(t.mass @ ((1.0 - t.prop) * el_arms[0]))
        assert abs(ref.unstratified_manski_bounds[0] - m_lo_exp) <= 1e-11
        assert abs(ref.unstratified_manski_bounds[1] - m_hi_exp) <= 1e-11
        assert (ref.unstratified_manski_bounds[1] - ref.unstratified_manski_bounds[0]) > H + 30.0
        assert ref.unstratified_manski_bounds[0] < ref.ate < ref.unstratified_manski_bounds[1]

        rng_mk = np.random.default_rng(20261226 + law.stream)
        n_mk = 100_000
        idx_mk = rng_mk.choice(len(t.mass), n_mk, p=t.mass)
        a_mk = (rng_mk.random(n_mk) < t.prop[idx_mk]).astype(np.int8)
        haz_mk = np.where(a_mk[:, None] == 1, t.a1.hazard[idx_mk], t.a0.hazard[idx_mk])
        fol_mk = np.where(a_mk[:, None] == 1, t.a1.follow[idx_mk], t.a0.follow[idx_mk])
        fails_mk = rng_mk.random(haz_mk.shape) < haz_mk
        first_mk = np.min(np.where(fails_mk, assess[None, :], H + 1.0), axis=1)
        u_mk = rng_mk.random(n_mk)
        end_mk = np.where(u_mk >= fol_mk[:, 1], censor[0], np.where(u_mk >= fol_mk[:, 2], censor[1], np.where(u_mk >= fol_mk[:, 3], censor[2], H)))
        y_obs_mk = np.minimum(first_mk, end_mk)
        ev_mk = (first_mk <= end_mk)
        y_lo_mk = y_obs_mk
        y_hi_mk = np.where((~ev_mk) & (y_obs_mk < H), H, y_obs_mk)
        mc_lo = float(np.mean(np.where(a_mk == 1, y_lo_mk, 0.0)) - np.mean(np.where(a_mk == 0, y_hi_mk, H)))
        mc_hi = float(np.mean(np.where(a_mk == 1, y_hi_mk, H)) - np.mean(np.where(a_mk == 0, y_lo_mk, 0.0)))
        assert abs(mc_lo - m_lo_exp) <= 4.0 * H / math.sqrt(n_mk)
        assert abs(mc_hi - m_hi_exp) <= 4.0 * H / math.sqrt(n_mk)

        st, tr = law.sample_draw(0)
        assert st.histories_ctx is not None and st.histories_q is not None
        ctx_note_miss = np.mean([len(h.notes) == 0 for h in st.histories_ctx])
        q_note_miss = np.mean([len(h.notes) == 0 for h in st.histories_q])
        assert 0.18 <= ctx_note_miss <= 0.32 and 0.15 <= q_note_miss <= 0.35
        assert all(len(h.pros) > 0 for h in st.histories_ctx)
        u_mask = tr.metadata["unseen_capture_query_mask"]
        assert u_mask is not None
        pro_empty_q = np.array([len(h.pros) == 0 for h in st.histories_q], dtype=bool)
        assert np.array_equal(u_mask, pro_empty_q)
        assert 0.15 <= float(np.mean(u_mask)) <= 0.35
        bank_s4 = pg._load_prose_bank(law.split)
        for qi, h_q in enumerate(st.histories_q):
            if not u_mask[qi]:
                continue
            obs_s = pg._read_discrete_record(law, bank_s4, st.X_manual_q[qi], h_q, is_query=True)
            assert obs_s[-1] == 0
            m_sub = np.all(t.x[:, :-1] == np.array(obs_s[:-1]), axis=1)
            w_sub = t.mass[m_sub] / t.mass[m_sub].sum()
            assert abs(float(w_sub @ t.a0.mu[m_sub]) - float(tr.mu0_q[qi])) <= 1e-12
            assert abs(float(w_sub @ t.a1.mu[m_sub]) - float(tr.mu1_q[qi])) <= 1e-12
            assert abs(float(w_sub @ t.prop[m_sub]) - float(tr.prop_q[qi])) <= 1e-12
        ctx_states = {(int(len(h.notes) > 0), int(len(h.pros) > 0)) for h in st.histories_ctx}
        q_states = {(int(len(h.notes) > 0), int(len(h.pros) > 0)) for h in st.histories_q}
        assert ctx_states == {(1, 1), (0, 1)}
        assert (1, 0) in q_states and (0, 0) in q_states

    for law in ALL_LAWS:
        if law.family_id == "prose_numeric_si_cont":
            assert law.active_manual_cols == ()
            continue
        t = pg._census_population(law)
        (_, c_grid, _) = pg._small_manual_cutoffs(law)[0]
        p1 = float(t.mass[t.x[:, 0] == 1].sum())
        p1_grid = (pg._F_HI - float(ndtr(c_grid))) / (pg._F_HI - pg._F_LO)
        assert abs(p1 - p1_grid) < 5e-7


# ---------------------------------------------------------------------------
# 3. P0-01 Mandatory Content-Free Sentence-Shape & Ordered-Word-Length Probes (Isolated + Reconstructed!)
# ---------------------------------------------------------------------------


def test_p0_01_content_free_sentence_shape_and_ordered_word_lengths_collapse():
    """Verify ALL 5 External Astra Audit #1 P0-01 content-free probes collapse strictly to chance
    on BOTH isolated K_curr kernels (18/18 bits) AND reconstructed longitudinal charts (deduped novel block):
      1. Sentence-specific surface statistics
      2. Sentence character & word counts alone
      3. Ordered word lengths WITH sentence positions
      4. Ordered word lengths WITHOUT sentence positions (bag of word-length 1..3-grams)
      5. Punctuation & word-boundary pattern
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def _check_all_5(p0c: dict[str, object], p0q: dict[str, object], yc: np.ndarray, yq: np.ndarray, tag: str, *, q_cap: float = 0.58, oof_cap: float = 0.56) -> list[float]:
        q_aucs = []
        for nm, c_val in (("sent_surf", 0.2), ("sent_cw", 0.5), ("ord_wl_pos", 0.1), ("punct", 0.5)):
            Xc, Xq = p0c[nm], p0q[nm]
            assert isinstance(Xc, np.ndarray) and isinstance(Xq, np.ndarray)
            ss = StandardScaler()
            aq = float(roc_auc_score(yq, LogisticRegression(C=c_val, max_iter=1000).fit(ss.fit_transform(Xc), yc).predict_proba(ss.transform(Xq))[:, 1]))
            oof = np.zeros(len(yc))
            for tr_i, va_i in skf.split(Xc, yc):
                s2 = StandardScaler()
                oof[va_i] = LogisticRegression(C=c_val, max_iter=1000).fit(s2.fit_transform(Xc[tr_i]), yc[tr_i]).predict_proba(s2.transform(Xc[va_i]))[:, 1]
            ao = float(roc_auc_score(yc, oof))
            assert (1.0 - oof_cap) <= ao <= oof_cap, f"P0-01 {nm} OOF={ao:.4f} out of [{1-oof_cap:.2f},{oof_cap:.2f}] on {tag}"
            assert (1.0 - q_cap) <= aq <= q_cap, f"P0-01 {nm} ctx->q={aq:.4f} out of [{1-q_cap:.2f},{q_cap:.2f}] on {tag}"
            q_aucs.append(aq)
        dc, dq = p0c["ord_wl_nopos_docs"], p0q["ord_wl_nopos_docs"]
        assert isinstance(dc, list) and isinstance(dq, list)
        v = TfidfVectorizer(ngram_range=(1, 3), max_features=8000, token_pattern=r"(?u)\b\w+\b")
        aq = float(roc_auc_score(yq, LogisticRegression(C=1.0, max_iter=1000).fit(v.fit_transform(dc), yc).predict_proba(v.transform(dq))[:, 1]))
        oof = np.zeros(len(yc))
        for tr_i, va_i in skf.split(np.zeros(len(yc)), yc):
            vf = TfidfVectorizer(ngram_range=(1, 3), max_features=8000, token_pattern=r"(?u)\b\w+\b")
            oof[va_i] = LogisticRegression(C=1.0, max_iter=1000).fit(vf.fit_transform([dc[i] for i in tr_i]), yc[tr_i]).predict_proba(vf.transform([dc[i] for i in va_i]))[:, 1]
        ao = float(roc_auc_score(yc, oof))
        assert (1.0 - oof_cap) <= ao <= oof_cap, f"P0-01 ord_wl_nopos OOF={ao:.4f} on {tag}"
        assert (1.0 - q_cap) <= aq <= q_cap, f"P0-01 ord_wl_nopos ctx->q={aq:.4f} on {tag}"
        q_aucs.append(aq)
        return q_aucs

    # (A) Isolated K_curr kernels across all 18 single bits (90 OOF + 90 ctx->q probes!)
    iso_q_all: list[float] = []
    for split in ("dev", "sealed_eval"):
        bank = pg._load_prose_bank(split)
        for sc in ("s1", "s2", "s4"):
            ctx_txts, ctx_bits, q_txts, q_bits = [], [], [], []
            for c in range(8):
                b1, b2, b3 = (c >> 2) & 1, (c >> 1) & 1, c & 1
                for tx in bank.discrete[(sc, "ctx")][c]:
                    ctx_txts.append(tx); ctx_bits.append((b1, b2, b3))
                for tx in bank.discrete[(sc, "q")][c]:
                    q_txts.append(tx); q_bits.append((b1, b2, b3))
            yc_all, yq_all = np.asarray(ctx_bits, dtype=np.int64), np.asarray(q_bits, dtype=np.int64)
            p0c = _extract_p0_content_free_features(ctx_txts, structured_sections=True)
            p0q = _extract_p0_content_free_features(q_txts, structured_sections=True)
            for bi in range(3):
                iso_q_all.extend(_check_all_5(p0c, p0q, yc_all[:, bi], yq_all[:, bi], f"iso/{split}/{sc}/b{bi+1}", q_cap=0.585, oof_cap=0.56))
    assert 0.47 <= float(np.mean(iso_q_all)) <= 0.53, f"Mean isolated P0-01 ctx->q={np.mean(iso_q_all):.4f}"

    # (B) Reconstructed longitudinal charts (domain-general cross-visit deduped novel block, pooled draws[:4]!)
    rec_q_all: list[float] = []
    for law in ALL_LAWS:
        if law.family_id == "prose_numeric_si_cont":
            continue
        bank = pg._load_prose_bank(law.split)
        sc = "s1" if law.family_id == "prose_ric_confounded_null_bin" else ("s2" if law.family_id == "prose_powered_cate_cont" else "s4")

        def _dedup_novel(hs: tuple[pg.PatientHistory, ...], pl: str) -> tuple[list[str], np.ndarray]:
            novs, ys = [], []
            for h in hs:
                if not h.notes:
                    continue
                sn = sorted(h.notes, key=lambda x: x.day)
                cur_nt = pg._extract_current_visit_note(h)
                assert cur_nt is not None
                seen_prev: set[str] = set()
                nov_lines: list[str] = []
                for nt in sn:
                    lns = nt.text.splitlines()
                    if nt is cur_nt:
                        nov_lines = [ln for ln in lns if ln not in seen_prev]
                    seen_prev.update(lns)
                cell = bank.text_to_cell[(sc, pl)][cur_nt.text.split("\n\n")[3]]
                novs.append("\n".join(nov_lines))
                ys.append(((cell >> 2) & 1, (cell >> 1) & 1, cell & 1))
            return novs, np.asarray(ys, dtype=np.int64)

        st0, _ = law.sample_draw(0)
        assert st0.histories_ctx is not None
        q_pool = tuple(h for di in law.draws[:4] for h in law.sample_draw(di)[0].histories_q)  # type: ignore[misc]
        nc_txts, yc_r = _dedup_novel(st0.histories_ctx, "ctx")
        nq_txts, yq_r = _dedup_novel(q_pool, "q")
        p0c = _extract_p0_content_free_features(nc_txts, structured_sections=False)
        p0q = _extract_p0_content_free_features(nq_txts, structured_sections=False)
        for bi in range(3):
            rec_q_all.extend(_check_all_5(p0c, p0q, yc_r[:, bi], yq_r[:, bi], f"recon/{law.law_id}/b{bi+1}", q_cap=0.60, oof_cap=0.58))
    assert 0.47 <= float(np.mean(rec_q_all)) <= 0.53, f"Mean reconstructed P0-01 ctx->q={np.mean(rec_q_all):.4f}"


# ---------------------------------------------------------------------------
# 4. Surface, Pinned 50 Tokenizers (P2-01), Synchronized Masked Word+Char + Parities (P1-05), & TinyOncBERT
# ---------------------------------------------------------------------------


def test_independent_non_llm_surface_all_local_tokenizers_masked_bow_and_tinyoncbert_headroom():
    all_toks = _discover_all_local_tokenizers()
    assert len(all_toks) == 50

    def surf_mat(txts: list[str]) -> np.ndarray:
        rows = []
        for t in txts:
            secs = _parse_sections(t)
            f = []
            for ch in [t] + [secs[h] for h in SECTION_HEADERS]:
                ws = ch.split()
                nw = max(len(ws), 1)
                f.extend([
                    len(ws), len(ch), len([s for s in re.split(r"[.!?]+", ch) if s.strip()]),
                    ch.count(","), ch.count(";"), ch.count("-"), sum(c.isupper() for c in ch),
                    sum(len(w) for w in ws) / nw, max((len(w) for w in ws), default=0),
                ])
            rows.append(f)
        return np.asarray(rows, dtype=np.float64)

    def tok_mat(txts: list[str]) -> np.ndarray:
        n = len(txts)
        mat = np.empty((n, len(all_toks) * 5), dtype=np.float64)
        parsed = [_parse_sections(t) for t in txts]
        for ti, entry in enumerate(all_toks):
            base = ti * 5
            for i, (t, secs) in enumerate(zip(txts, parsed)):
                mat[i, base] = _count_toks(entry, t)
                for si, h in enumerate(SECTION_HEADERS):
                    mat[i, base + 1 + si] = _count_toks(entry, secs[h])
        return mat

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    all_mask_q: list[float] = []
    parity_surf_q, parity_mw_q, parity_mc_q = [], [], []

    for split in ("dev", "sealed_eval"):
        bank = pg._load_prose_bank(split)
        for sc in ("s1", "s2", "s4"):
            ctx_txts, ctx_bits, q_txts, q_bits = [], [], [], []
            for c in range(8):
                b1, b2, b3 = (c >> 2) & 1, (c >> 1) & 1, c & 1
                for tx in bank.discrete[(sc, "ctx")][c]:
                    ctx_txts.append(tx); ctx_bits.append((b1, b2, b3))
                for tx in bank.discrete[(sc, "q")][c]:
                    q_txts.append(tx); q_bits.append((b1, b2, b3))
            yc_all = np.asarray(ctx_bits, dtype=np.int64)
            yq_all = np.asarray(q_bits, dtype=np.int64)

            Xs_c, Xs_q = surf_mat(ctx_txts), surf_mat(q_txts)
            Xt_c, Xt_q = tok_mat(ctx_txts), tok_mat(q_txts)

            mre = re.compile(_MASK_REGEXES[(split, sc)], re.IGNORECASE)
            mc = [" ".join(s for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip() and not mre.search(s)) for t in ctx_txts]
            mq = [" ".join(s for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip() and not mre.search(s)) for t in q_txts]

            vec_b = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            Xb_c, Xb_q = vec_b.fit_transform(ctx_txts), vec_b.transform(q_txts)
            Eb_c, Eb_q = _embed_tinyoncbert(ctx_txts, para_pool=True), _embed_tinyoncbert(q_txts, para_pool=True)

            for bi in range(3):
                yc, yq = yc_all[:, bi], yq_all[:, bi]
                ss = StandardScaler()
                s_q = roc_auc_score(yq, LogisticRegression(C=0.5, max_iter=1000).fit(ss.fit_transform(Xs_c), yc).predict_proba(ss.transform(Xs_q))[:, 1])
                oof_s = np.zeros(len(yc))
                for tr_i, va_i in skf.split(Xs_c, yc):
                    s2 = StandardScaler()
                    oof_s[va_i] = LogisticRegression(C=0.5, max_iter=1000).fit(s2.fit_transform(Xs_c[tr_i]), yc[tr_i]).predict_proba(s2.transform(Xs_c[va_i]))[:, 1]
                s_oof = roc_auc_score(yc, oof_s)
                assert 0.42 <= s_q <= 0.56, f"Surface ctx->q AUROC={s_q:.4f} on {split}/{sc}/b{bi+1}"
                assert 0.45 <= s_oof <= 0.55, f"Surface OOF AUROC={s_oof:.4f} on {split}/{sc}/b{bi+1}"

                tq_vals = []
                for ti in range(len(all_toks)):
                    sl = slice(ti * 5, (ti + 1) * 5)
                    ts = StandardScaler()
                    tq = roc_auc_score(yq, LogisticRegression(C=0.5, max_iter=500).fit(ts.fit_transform(Xt_c[:, sl]), yc).predict_proba(ts.transform(Xt_q[:, sl]))[:, 1])
                    tq_vals.append(tq)
                    assert 0.38 <= tq <= 0.595, f"Tok[{ti}] ctx->q AUROC={tq:.4f} on {split}/{sc}/b{bi+1}"
                    oof_t = np.zeros(len(yc))
                    for tr_i, va_i in skf.split(Xt_c, yc):
                        ts2 = StandardScaler()
                        oof_t[va_i] = LogisticRegression(C=0.5, max_iter=500).fit(ts2.fit_transform(Xt_c[tr_i, sl]), yc[tr_i]).predict_proba(ts2.transform(Xt_c[va_i, sl]))[:, 1]
                    to = roc_auc_score(yc, oof_t)
                    assert 0.45 <= to <= 0.55, f"Tok[{ti}] OOF AUROC={to:.4f} on {split}/{sc}/b{bi+1}"
                assert 0.45 <= float(np.mean(tq_vals)) <= 0.55, f"Mean 50-tok ctx->q={np.mean(tq_vals):.4f} on {split}/{sc}/b{bi+1}"

                # P1-05 synchronized single-bit masked-span word (1,2) & char_wb (3,5): OOF in [0.45, 0.55], ctx->q <= 0.575!
                for an, ng in (("word", (1, 2)), ("char_wb", (3, 5))):
                    vm = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=8000)
                    Xmc, Xmq = vm.fit_transform(mc), vm.transform(mq)
                    mq_auc = float(roc_auc_score(yq, LogisticRegression(C=1.0, max_iter=1000).fit(Xmc, yc).predict_proba(Xmq)[:, 1]))
                    all_mask_q.append(mq_auc)
                    assert 0.40 <= mq_auc <= 0.575, f"Masked {an} ctx->q AUROC={mq_auc:.4f} on {split}/{sc}/b{bi+1}"
                    oof_m = np.zeros(len(yc))
                    for tr_i, va_i in skf.split(Xmc, yc):
                        vf = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=8000)
                        oof_m[va_i] = LogisticRegression(C=1.0, max_iter=1000).fit(vf.fit_transform([mc[i] for i in tr_i]), yc[tr_i]).predict_proba(vf.transform([mc[i] for i in va_i]))[:, 1]
                    mo_auc = roc_auc_score(yc, oof_m)
                    assert 0.44 <= mo_auc <= 0.55, f"Masked {an} OOF AUROC={mo_auc:.4f} on {split}/{sc}/b{bi+1}"

                # Scoped word-BoW-hard suppression (<= 0.62) & Frozen paragraph-pooled TinyOncBERT headroom (>= 0.74, >= +0.15)
                bow_q = roc_auc_score(yq, LogisticRegression(C=1.0, max_iter=1000).fit(Xb_c, yc).predict_proba(Xb_q)[:, 1])
                bert_q = roc_auc_score(yq, LogisticRegression(C=5.0, max_iter=1000).fit(Eb_c, yc).predict_proba(Eb_q)[:, 1])
                assert bow_q <= 0.62, f"Word-BoW ctx->q AUROC={bow_q:.4f} > 0.62 on {split}/{sc}/b{bi+1}"
                assert bert_q >= 0.74, f"TinyOncBERT ctx->q AUROC={bert_q:.4f} < 0.74 on {split}/{sc}/b{bi+1}"
                assert (bert_q - bow_q) >= 0.15, f"Headroom={bert_q - bow_q:.4f} < 0.15 on {split}/{sc}/b{bi+1}"

            # P1-05: All 4 parities (b1^b2, b1^b3, b2^b3, b1^b2^b3) on surface, masked word (1,2), AND masked char_wb (3,5)!
            vm_pw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=8000)
            Xmc_pw, Xmq_pw = vm_pw.fit_transform(mc), vm_pw.transform(mq)
            vm_pc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000)
            Xmc_pc, Xmq_pc = vm_pc.fit_transform(mc), vm_pc.transform(mq)
            for pname, pc_y, pq_y in (
                ("b1^b2", yc_all[:, 0] ^ yc_all[:, 1], yq_all[:, 0] ^ yq_all[:, 1]),
                ("b1^b3", yc_all[:, 0] ^ yc_all[:, 2], yq_all[:, 0] ^ yq_all[:, 2]),
                ("b2^b3", yc_all[:, 1] ^ yc_all[:, 2], yq_all[:, 1] ^ yq_all[:, 2]),
                ("b1^b2^b3", yc_all[:, 0] ^ yc_all[:, 1] ^ yc_all[:, 2], yq_all[:, 0] ^ yq_all[:, 1] ^ yq_all[:, 2]),
            ):
                ss_p = StandardScaler()
                p_surf = float(roc_auc_score(pq_y, LogisticRegression(C=0.5, max_iter=500).fit(ss_p.fit_transform(Xs_c), pc_y).predict_proba(ss_p.transform(Xs_q))[:, 1]))
                p_mw = float(roc_auc_score(pq_y, LogisticRegression(C=1.0, max_iter=500).fit(Xmc_pw, pc_y).predict_proba(Xmq_pw)[:, 1]))
                p_mc = float(roc_auc_score(pq_y, LogisticRegression(C=1.0, max_iter=500).fit(Xmc_pc, pc_y).predict_proba(Xmq_pc)[:, 1]))
                parity_surf_q.append(p_surf); parity_mw_q.append(p_mw); parity_mc_q.append(p_mc)
                assert 0.41 <= p_surf <= 0.59, f"Parity surface leak {pname}={p_surf:.4f} on {split}/{sc}"
                assert 0.41 <= p_mw <= 0.59, f"Parity masked-word leak {pname}={p_mw:.4f} on {split}/{sc}"
                assert 0.41 <= p_mc <= 0.59, f"P1-05 parity masked-char leak {pname}={p_mc:.4f} on {split}/{sc}"

    assert 0.48 <= float(np.mean(all_mask_q)) <= 0.52, f"P1-05 pooled 36-check masked mean={np.mean(all_mask_q):.4f}"
    assert 0.47 <= float(np.mean(parity_surf_q)) <= 0.53
    assert 0.47 <= float(np.mean(parity_mw_q)) <= 0.53
    assert 0.47 <= float(np.mean(parity_mc_q)) <= 0.53


# ---------------------------------------------------------------------------
# 5. Rev 4 Multi-Note Copy-Forward Collapse + P1-02 Fixed Interior-Block Probes (notes[-1..-4])
# ---------------------------------------------------------------------------


def test_rev4_long_copy_forward_truncation_last128_stale_offset_and_fixed_position_probes():
    """Verify Rev 4 multi-note copy-forward collapse (6-13 discrete notes, 6-8 S3 notes) including P1-02
    chunked single-note interior-block frozen-encoder probes for notes[-1], notes[-2], notes[-3], notes[-4]!"""
    from transformers import AutoTokenizer

    tok_tiny = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)

    def _interior_block_single_note(txt: str) -> str:
        blks = txt.split("\n\n")
        if len(blks) == 5:
            return blks[3]
        if len(blks) == 4:
            return blks[3]
        return txt

    for law in ALL_LAWS:
        st, tr = law.sample_draw(0)
        assert st.histories_ctx is not None and st.histories_q is not None
        if law.family_id == "prose_numeric_si_cont":
            offsets_q, trail_q, chart_feats_q = [], [], []
            for h in st.histories_q:
                sn = sorted(h.notes, key=lambda x: x.day)
                assert not re.search(r"\d", sn[-1].text)
                me, mr = pg._extract_s3_measurement_notes(h)
                for nt in (me, mr):
                    blks = nt.text.split("\n\n")
                    pref_ids = tok_tiny.encode(f"{blks[0]}\n\n{blks[1]}\n\n{blks[2]}", add_special_tokens=False)
                    kern_ids = tok_tiny.encode(blks[3], add_special_tokens=False)
                    foot_ids = tok_tiny.encode(blks[4], add_special_tokens=False)
                    all_ids = tok_tiny.encode(nt.text, add_special_tokens=False)
                    assert len(pref_ids) >= 713 and len(foot_ids) >= 163 and 1100 <= len(all_ids) <= 2350
                    assert not re.search(r"\d", tok_tiny.decode(all_ids[:512], skip_special_tokens=True))
                    assert not re.search(r"\d", tok_tiny.decode(all_ids[-128:], skip_special_tokens=True))
                    offsets_q.append((len(pref_ids) + 0.5 * len(kern_ids)) / len(all_ids))
                    trail_q.append(len(foot_ids))
                days = [nt.day for nt in sn]
                chart_feats_q.append([len(sn), days[0], days[-1], days[-1] - days[0], float(np.mean(np.diff(days)))])
            assert float(np.std(trail_q)) >= 50.0
            assert 0.50 <= float(np.min(offsets_q)) and float(np.max(offsets_q)) <= 0.90
            chart_feats_c = []
            for h in st.histories_ctx:
                sn = sorted(h.notes, key=lambda x: x.day)
                days = [nt.day for nt in sn]
                chart_feats_c.append([len(sn), days[0], days[-1], days[-1] - days[0], float(np.mean(np.diff(days)))])
            sc_o = StandardScaler()
            assert r2_score(tr.prop_q, Ridge(10.0).fit(sc_o.fit_transform(chart_feats_c), tr.metadata["true_prop_ctx"]).predict(sc_o.transform(chart_feats_q))) <= 0.03
            continue

        bank = pg._load_prose_bank(law.split)
        sc = "s1" if law.family_id == "prose_ric_confounded_null_bin" else ("s2" if law.family_id == "prose_powered_cate_cont" else "s4")

        def collect_present(hs: tuple[pg.PatientHistory, ...], pl: str):
            ks_l, vcur_l, nov_l = [], [], []
            pos_int = {k: [] for k in (-1, -2, -3, -4)}
            y_bits, st_bits, offs, full_lens, pref_lens, foot_lens = [], [], [], [], [], []
            for h in hs:
                if not h.notes:
                    continue
                sn = sorted(h.notes, key=lambda x: x.day)
                cur_nt = pg._extract_current_visit_note(h)
                assert cur_nt is not None
                b_cur = cur_nt.text.split("\n\n")
                assert sn[0].text.split("\n\n")[:3] == b_cur[:3]
                cell = bank.text_to_cell[(sc, pl)][b_cur[3]]
                scell = bank.stale_text_to_cell[(sc, pl)][b_cur[1]]
                y_bits.append(((cell >> 2) & 1, (cell >> 1) & 1, cell & 1))
                st_bits.append(((scell >> 2) & 1, (scell >> 1) & 1, scell & 1))
                ks_l.append(b_cur[1])
                vcur_l.append(cur_nt.text)
                for off_k in (-1, -2, -3, -4):
                    pos_int[off_k].append(_interior_block_single_note(sn[off_k].text))
                seen_prev: set[str] = set()
                nov_cur_lines: list[str] = []
                for nt in sn:
                    lns = nt.text.splitlines()
                    if nt is cur_nt:
                        nov_cur_lines = [ln for ln in lns if ln not in seen_prev]
                    seen_prev.update(lns)
                nov_txt = "\n".join(nov_cur_lines)
                nov_l.append(nov_txt)
                p_l = len(tok_tiny.encode(f"{b_cur[0]}\n\n{b_cur[1]}\n\n{b_cur[2]}", add_special_tokens=False))
                k_l = len(tok_tiny.encode(b_cur[3], add_special_tokens=False))
                f_l = len(tok_tiny.encode(b_cur[4], add_special_tokens=False))
                t_l = len(tok_tiny.encode(cur_nt.text, add_special_tokens=False))
                nov_tok_l = len(tok_tiny.encode(nov_txt, add_special_tokens=False))
                days = [nt.day for nt in sn]
                pref_lens.append(p_l); foot_lens.append(f_l); full_lens.append(t_l)
                offs.append([
                    (p_l + 0.5 * k_l) / t_l, p_l / t_l, f_l / t_l, t_l,
                    len(sn), days[0], days[-1], days[-1] - days[0], float(np.mean(np.diff(days))),
                    nov_tok_l, sum(len(nt.text) for nt in sn),
                ])
            return (
                ks_l, vcur_l, pos_int, nov_l,
                np.asarray(y_bits, dtype=np.int64), np.asarray(st_bits, dtype=np.int64),
                np.asarray(offs, dtype=np.float64), np.asarray(full_lens), np.asarray(pref_lens), np.asarray(foot_lens),
            )

        q_hist_pool = tuple(h for d_i in law.draws[:4] for h in law.sample_draw(d_i)[0].histories_q)  # type: ignore[misc]
        ks_c, v2_c, pos_c, nov_c, yc, stc, off_c, fl_c, pl_c, ft_c = collect_present(st.histories_ctx, "ctx")
        ks_q, v2_q, pos_q, nov_q, yq, stq, off_q, fl_q, pl_q, ft_q = collect_present(q_hist_pool, "q")

        assert int(fl_q.min()) >= 1100 and int(fl_q.max()) <= 2350
        assert int(pl_q.min()) >= 688 and int(ft_q.min()) >= 163
        assert float(ft_q.std()) >= 50.0
        assert 0.50 <= float(off_q[:, 0].min()) and float(off_q[:, 0].max()) <= 0.90
        for bi in range(3):
            agree = float(np.mean(stc[:, bi] == yc[:, bi]))
            assert 0.40 <= agree <= 0.60

        e_first512_c, e_first512_q = _embed_tinyoncbert(v2_c), _embed_tinyoncbert(v2_q)
        e_last128_c, e_last128_q = _embed_tinyoncbert(v2_c, tail_tokens=128), _embed_tinyoncbert(v2_q, tail_tokens=128)
        e_kstale_c, e_kstale_q = _embed_tinyoncbert(ks_c), _embed_tinyoncbert(ks_q)
        e_nov_c, e_nov_q = _embed_tinyoncbert(nov_c, window_chunks=(128, 3)), _embed_tinyoncbert(nov_q, window_chunks=(128, 3))
        # P1-02: Explicit chunked single-note interior-block frozen-encoder probes for notes[-1], notes[-2], notes[-3], notes[-4]!
        e_pos_c = {k: _embed_tinyoncbert(pos_c[k], window_chunks=(128, 2)) for k in (-1, -2, -3, -4)}
        e_pos_q = {k: _embed_tinyoncbert(pos_q[k], window_chunks=(128, 2)) for k in (-1, -2, -3, -4)}

        vb_full = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xbf_c, Xbf_q = vb_full.fit_transform(v2_c), vb_full.transform(v2_q)
        vb_ln = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xbln_c, Xbln_q = vb_ln.fit_transform(pos_c[-1]), vb_ln.transform(pos_q[-1])
        f512_c = [tok_tiny.decode(tok_tiny.encode(t, add_special_tokens=False)[:512], skip_special_tokens=True) for t in v2_c]
        f512_q = [tok_tiny.decode(tok_tiny.encode(t, add_special_tokens=False)[:512], skip_special_tokens=True) for t in v2_q]
        l128_c = [tok_tiny.decode(tok_tiny.encode(t, add_special_tokens=False)[-128:], skip_special_tokens=True) for t in v2_c]
        l128_q = [tok_tiny.decode(tok_tiny.encode(t, add_special_tokens=False)[-128:], skip_special_tokens=True) for t in v2_q]
        vb_512 = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xb512_c, Xb512_q = vb_512.fit_transform(f512_c), vb_512.transform(f512_q)
        vb_128 = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xb128_c, Xb128_q = vb_128.fit_transform(l128_c), vb_128.transform(l128_q)

        skf_cf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        targets = [
            ("b1", yc[:, 0], yq[:, 0]),
            ("b2", yc[:, 1], yq[:, 1]),
            ("b3", yc[:, 2], yq[:, 2]),
            ("b1_xor_b2", yc[:, 0] ^ yc[:, 1], yq[:, 0] ^ yq[:, 1]),
        ]
        null_aucs_q = []
        law_dedups, law_advs = [], []
        for tname, y_tr, y_te in targets:
            for pname, Xtr, Xte in (
                ("first512_bert", e_first512_c, e_first512_q),
                ("last128_bert", e_last128_c, e_last128_q),
                ("last_note_only_bert", e_pos_c[-1], e_pos_q[-1]),
                ("last_note_only_bow", Xbln_c, Xbln_q),
                ("kstale_full_bert", e_kstale_c, e_kstale_q),
                ("first512_bow", Xb512_c, Xb512_q),
                ("last128_bow", Xb128_c, Xb128_q),
            ):
                auc = roc_auc_score(y_te, LogisticRegression(C=0.5, max_iter=1000).fit(Xtr, y_tr).predict_proba(Xte)[:, 1])
                null_aucs_q.append(auc)
                assert 0.42 <= auc <= 0.58, f"Rev 4 shortcut leak ({pname} q) AUROC={auc:.4f} on {law.law_id}/{tname}"
                oof_p = np.zeros(len(y_tr))
                for tr_i, va_i in skf_cf.split(np.zeros(len(y_tr)), y_tr):
                    oof_p[va_i] = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr[tr_i], y_tr[tr_i]).predict_proba(Xtr[va_i])[:, 1]
                assert roc_auc_score(y_tr, oof_p) <= 0.57
            sso = StandardScaler()
            auc_off = roc_auc_score(y_te, LogisticRegression(C=0.5, max_iter=500).fit(sso.fit_transform(off_c), y_tr).predict_proba(sso.transform(off_q))[:, 1])
            null_aucs_q.append(auc_off)
            assert 0.42 <= auc_off <= 0.58

            if tname in ("b1", "b2", "b3"):
                bow_full = roc_auc_score(y_te, LogisticRegression(C=1.0, max_iter=1000).fit(Xbf_c, y_tr).predict_proba(Xbf_q)[:, 1])
                bert_dedup = float(roc_auc_score(y_te, LogisticRegression(C=5.0, max_iter=1000).fit(e_nov_c, y_tr).predict_proba(e_nov_q)[:, 1]))
                law_dedups.append(bert_dedup)
                assert bow_full <= 0.62, f"Full-note word-BoW AUROC={bow_full:.4f} > 0.62 on {law.law_id}/{tname}"
                assert bert_dedup >= 0.63, f"Deduped fixed-window TinyOncBERT AUROC={bert_dedup:.4f} < 0.63 on {law.law_id}/{tname}"
                assert (bert_dedup - bow_full) >= 0.15, f"Dedup headroom={bert_dedup - bow_full:.4f} < 0.15 on {law.law_id}/{tname}"
                # P1-02: Every fixed interior offset notes[-2], notes[-3], notes[-4] hits Current Visit ONLY 1/6 of the time
                #        (exact Bayes partial-access ceiling 0.5 + 1/6 - 1/72 = 0.6528) and stays strictly below deduped encoder!
                for off_k in (-2, -3, -4):
                    auc_pos = float(roc_auc_score(y_te, LogisticRegression(C=5.0, max_iter=1000).fit(e_pos_c[off_k], y_tr).predict_proba(e_pos_q[off_k])[:, 1]))
                    law_advs.append(bert_dedup - auc_pos)
                    assert auc_pos <= 0.660, f"P1-02 fixed-offset notes[{off_k}] interior encoder={auc_pos:.4f} > 0.660 on {law.law_id}/{tname}"
                    assert (bert_dedup - auc_pos) >= 0.10, f"P1-02 dedup advantage over notes[{off_k}]={bert_dedup - auc_pos:.4f} < 0.10 on {law.law_id}/{tname}"
        assert float(np.mean(law_dedups)) >= 0.80, f"Mean deduped TinyOncBERT={np.mean(law_dedups):.4f} < 0.80 on {law.law_id}"
        assert float(np.mean(law_advs)) >= 0.25, f"Mean P1-02 dedup advantage={np.mean(law_advs):.4f} < 0.25 on {law.law_id}"
        assert 0.47 <= float(np.mean(null_aucs_q)) <= 0.53


# ---------------------------------------------------------------------------
# 6. S3 Display-Rounding Tie Regression (P1-06), 58-Family Battery, All-12-Draw Chronology (P1-04) & Paired Randomization (P1-06)
# ---------------------------------------------------------------------------


def test_s3_display_rounding_tie_regression():
    """P1-06 explicit display-rounding tie regression fixture: verifies tie-averaged midranks handle
    heavy ties cleanly (exact mean 0.50, symmetry, zero NaN/drift) AND scalar == vector rounding 0.0 ULP!"""
    tied_pool = np.sort(np.array([40.0, 40.0, 40.0, 45.5, 45.5, 50.0, 50.0, 50.0, 58.0, 58.0]))
    mid = 0.5 * (np.searchsorted(tied_pool, tied_pool, side="left") + np.searchsorted(tied_pool, tied_pool, side="right")) / float(len(tied_pool))
    assert abs(float(np.mean(mid)) - 0.5) <= 1e-12
    assert mid[0] == mid[1] == mid[2] == 0.15
    assert mid[3] == mid[4] == 0.40
    assert mid[5] == mid[6] == mid[7] == 0.65
    assert mid[8] == mid[9] == 0.90

    # Verify boundary display-rounding ties (half-to-even & clipping edges) match 0.0 ULP between scalar & vector!
    for split in ("dev", "sealed_eval"):
        for j, (lo_b, hi_b, dec) in enumerate(pg._S3_DISP_BOUNDS[split]):
            eps = 0.5 * (10.0 ** (-dec))
            edge_vals = np.array([lo_b - eps, lo_b, lo_b + eps, lo_b + 3 * eps, 0.5 * (lo_b + hi_b), hi_b - eps, hi_b, hi_b + eps], dtype=np.float64)
            raw6 = np.column_stack([edge_vals] * 6)
            for u_bit in (0, 1):
                uf6 = np.full((len(edge_vals), 6), u_bit, dtype=np.int64)
                vec_c = pg._canonicalize_s3_batch(split, raw6, uf6)[:, 2 * j]
                sca_c = np.array([pg._format_s3_si_value(split, 2 * j, float(v), u_bit)[1] for v in edge_vals], dtype=np.float64)
                assert float(np.max(np.abs(vec_c - sca_c))) == 0.0, f"Display-rounding tie ULP mismatch on {split} j={j} u={u_bit}"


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
        p_d_ctx = float(ld_priors[digit])
        de_ind = (np.round(ldeq) == digit).astype(float) - p_d_ctx
        dr_ind = (np.round(ldrq) == digit).astype(float) - p_d_ctx
        add_feats[f"tf_single_ld_{digit}"] = srq * dr_ind - seq * de_ind
    out = {**add_feats, **ss_feats}
    assert len(add_feats) == 36 and len(ss_feats) == 22 and len(out) == 58
    return out


def _round_display_s3_batch(split: str, raw_disp: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw_disp, dtype=np.float64)
    for j, (lo_b, hi_b, dec) in enumerate(pg._S3_DISP_BOUNDS[split]):
        for col in (2 * j, 2 * j + 1):
            out[:, col] = np.clip(np.round(raw_disp[:, col], dec), lo_b, hi_b)
    return out


def _eval_template_free_58_for_prose_s3_law(law: pg.R9ProseLaw) -> dict[str, list[float]]:
    tf_pat = re.compile(r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b")
    family_r2_vals: dict[str, list[float]] = {}
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        note_freq_c: dict[tuple[str, str], int] = {}
        n_notes_ctx = 2 * len(st_d.histories_ctx)
        for h in st_d.histories_ctx:
            mnotes = [nt for nt in sorted(h.notes, key=lambda n: n.day) if tf_pat.search(nt.text)]
            assert len(mnotes) == 2
            for nt in mnotes:
                for tok_pair in set(tf_pat.findall(nt.text)):
                    note_freq_c[tok_pair] = note_freq_c.get(tok_pair, 0) + 1
        const_mentions_c = {k for k, cnt in note_freq_c.items() if cnt >= max(6, int(0.03 * n_notes_ctx))}

        def _parse_split_tf(hs: tuple[pg.PatientHistory, ...]):
            e_list, r_list = [], []
            uc: dict[str, int] = {}
            co: dict[tuple[str, str], int] = {}
            for h in hs:
                mnotes = [nt for nt in sorted(h.notes, key=lambda n: n.day) if tf_pat.search(nt.text)]
                assert len(mnotes) == 2
                em: dict[str, list[str]] = {}
                rm: dict[str, list[str]] = {}
                for mp, nt in ((em, mnotes[0]), (rm, mnotes[1])):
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
                e_list.append(em); r_list.append(rm)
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
                    discovered_pairs.append((u1, u2)); used_u.update((u1, u2)); break
        assert len(discovered_pairs) == 3

        def _extract_pair_arrays(e_list, r_list, u1: str, u2: str):
            s_e, s_r, ld_e, ld_r, ds_e, ds_r, rv_e, rv_r, fl_e, fl_r, wd_e, wd_r = ([] for _ in range(12))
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
                        for arr_x in (ldl, dsl, rvl, fll, wdl):
                            arr_x.append(float("nan"))
            return tuple(np.array(x, dtype=np.float64) for x in (s_e, s_r, ld_e, ld_r, ds_e, ds_r, rv_e, rv_r, fl_e, fl_r, wd_e, wd_r))

        for u1, u2 in discovered_pairs:
            _, _, ldec, ldrc, dsec, dsrc, rvec, rvrc, flec, flrc, wdec, wdrc = _extract_pair_arrays(ec_list, rc_list, u1, u2)
            seq, srq, ldeq, ldrq, dseq, dsrq, rveq, rvrq, fleq, flrq, wdeq, wdrq = _extract_pair_arrays(eq_list, rq_list, u1, u2)
            pool_ld_c = np.concatenate([ldec[np.isfinite(ldec)], ldrc[np.isfinite(ldrc)]])
            pool_ds_c = np.concatenate([dsec[np.isfinite(dsec)], dsrc[np.isfinite(dsrc)]])
            pool_rv_c = np.sort(np.concatenate([rvec[np.isfinite(rvec)], rvrc[np.isfinite(rvrc)]]))
            pool_fl_c = np.concatenate([flec[np.isfinite(flec)], flrc[np.isfinite(flrc)]])
            pool_wd_c = np.concatenate([wdec[np.isfinite(wdec)], wdrc[np.isfinite(wdrc)]])
            ld_priors = {dig: float(np.mean(np.round(pool_ld_c) == dig)) for dig in range(1, 10)}

            valid = np.isfinite(rveq) & np.isfinite(rvrq) & (seq != 0.0) & (srq != 0.0)
            feats_58 = _build_58_numeric_family_features(
                seq[valid], srq[valid], ldeq[valid], ldrq[valid], dseq[valid], dsrq[valid],
                rveq[valid], rvrq[valid], fleq[valid], flrq[valid], wdeq[valid], wdrq[valid],
                m_ld=float(pool_ld_c.mean()), m_ds=float(pool_ds_c.mean()), m_rv=float(pool_rv_c.mean()),
                m_fl=float(pool_fl_c.mean()), m_wd=float(pool_wd_c.mean()),
                pool_rv_sorted=pool_rv_c, ld_priors=ld_priors,
            )
            for aname, feat in feats_58.items():
                for tname, y_q in (("prop", tr_d.prop_q), ("mu0", tr_d.mu0_q), ("cate", tr_d.cate_q)):
                    yv = y_q[valid]
                    r2_atk = 0.0 if (len(feat) < 3 or np.std(feat) < 1e-12 or np.std(yv) < 1e-12) else float(np.corrcoef(feat, yv)[0, 1] ** 2)
                    family_r2_vals.setdefault(aname, []).append(r2_atk)
                    assert r2_atk <= 0.075, f"M1j 58-fam {aname} ({u1},{u2})->{tname} R^2={r2_atk:.5f} > 0.075 on {law.law_id} d={d}"
    assert len(family_r2_vals) == 58
    return family_r2_vals


def test_s3_pooled_12draw_58family_battery():
    dev_vals = _eval_template_free_58_for_prose_s3_law(DEV_BY_FAM["prose_numeric_si_cont"])
    sealed_vals = _eval_template_free_58_for_prose_s3_law(SEALED_BY_FAM["prose_numeric_si_cont"])
    assert set(dev_vals.keys()) == set(sealed_vals.keys()) and len(dev_vals) == 58
    for fam in sorted(dev_vals.keys()):
        dv, sv = dev_vals[fam], sealed_vals[fam]
        assert len(dv) == 36 and len(sv) == 72
        assert float(np.mean(dv + sv)) <= 0.015
        assert float(np.mean(dv)) <= 0.015
        assert float(np.mean(sv)) <= 0.015


@pytest.mark.parametrize("law", [DEV_BY_FAM["prose_numeric_si_cont"], SEALED_BY_FAM["prose_numeric_si_cont"]], ids=lambda l: l.law_id)
def test_s3_all_draws_chronology_real_target_dummy_true_2cohort_paired_rand_and_controls(law):
    """P1-04 & P1-06 all-draw S3 certification across EVERY draw (4 dev + 8 sealed):
      - Tier-1 250k shared display-rounded 58-family MC check (<= 0.001) & 0.0 ULP scalar/vector parity
      - ALL draws: 8/8 neural_numeric parsing, W===3, equal unit char lengths, magnitude-only <= 0.58
      - ALL draws (P1-04): within-cohort skeleton-identity lookup collapse (<= 0.56 OOF), true per-patient
        randomized-order chronology (full notes + isolated block-3, word + char + TinyOncBERT), & skeleton-grouped CV!
      - ALL draws (P1-06): real-target dummy substitution (full-chart + block-3, word + char + TinyOncBERT),
        exact order-symmetrization, order-blind GBDT drop >= 0.25, unit-blind GBDT & spline <= 0.05,
        value-blind GBDT <= 0.05, AND TRUE 2-COHORT PAIRED RANDOMIZATION (ctx AND q BOTH independently
        randomized per protocol_r9.md §3 / R:122, GBDT + Spline <= 0.05 across prop/mu0/cate)!
    """
    from transformers import AutoTokenizer

    num_pat = (
        re.compile(r"(\d+\.\d+)\s+(kg|lb|cm|mm|mL|dL)\b")
        if law.split == "dev"
        else re.compile(r"(\d+\.\d+)\s+(IU/mL|kat/L|umol/L|mmol/L|ug/L|mg/L)\b")
    )
    u1_set = {"kg", "cm", "dL"} if law.split == "dev" else {"kat/L", "mmol/L", "mg/L"}
    fam_order = ("mass", "length", "volume") if law.split == "dev" else ("activity_per_vol", "molar_conc", "mass_conc")
    dists = pg._S3_DISTRACTORS[law.split]
    dummy_by_fam = {fam_order[0]: dists[0], fam_order[1]: dists[2], fam_order[2]: dists[4]}
    tok = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)

    # 1. Exhaustive 0.0 ULP scalar == vector parity & Tier-1 250k shared display-rounded 58-family MC check
    bounds = pg._S3_DISP_BOUNDS[law.split]
    for j, (lo_b, hi_b, dec) in enumerate(bounds):
        sc_dec = 10**dec
        grid = np.arange(int(round(lo_b * sc_dec)), int(round(hi_b * sc_dec)) + 1, dtype=np.float64) / float(sc_dec)
        raw6 = np.column_stack([grid] * 6)
        for u_bit in (0, 1):
            uf6 = np.full((len(grid), 6), u_bit, dtype=np.int64)
            vec_c = pg._canonicalize_s3_batch(law.split, raw6, uf6)[:, 2 * j]
            sca_c = np.array([pg._format_s3_si_value(law.split, 2 * j, float(v), u_bit)[1] for v in grid], dtype=np.float64)
            assert float(np.max(np.abs(vec_c - sca_c))) == 0.0

    rng_pop = np.random.default_rng(20260908 + law.stream)
    rng_pop_ref = np.random.default_rng(20260999 + law.stream)
    raw_ref = _round_display_s3_batch(law.split, pg._draw_s3_numeric_values(law.split, 250_000, rng_pop_ref)[0])
    raw_pop_u, uf_pop = pg._draw_s3_numeric_values(law.split, 250_000, rng_pop)
    raw_pop = _round_display_s3_batch(law.split, raw_pop_u)
    canon_pop = pg._canonicalize_s3_batch(law.split, raw_pop, uf_pop)
    np.testing.assert_array_equal(canon_pop, pg._canonicalize_s3_batch(law.split, raw_pop_u, uf_pop))
    e_pop, a0_pop, a1_pop = pg._eval_s3_numeric_law(law, canon_pop)
    tgts_pop = (("prop", e_pop), ("mu0", a0_pop.mu), ("cate", a1_pop.mu - a0_pop.mu))
    for j, (_, _, dec) in enumerate(bounds):
        sc_j = float(10**dec)
        rv_ref_pool = np.concatenate([raw_ref[:, 2 * j], raw_ref[:, 2 * j + 1]])
        dint_ref = np.rint(rv_ref_pool * sc_j)
        ld_ref = np.floor(dint_ref / 100.0)
        rv_ref_sorted = np.sort(rv_ref_pool)
        ld_priors_pop = {dig: float(np.mean(ld_ref == dig)) for dig in range(1, 10)}
        de_p, dr_p = raw_pop[:, 2 * j], raw_pop[:, 2 * j + 1]
        se_p, sr_p = np.where(uf_pop[:, 2 * j] == 1, 1.0, -1.0), np.where(uf_pop[:, 2 * j + 1] == 1, 1.0, -1.0)
        dint_ep, dint_rp = np.rint(de_p * sc_j), np.rint(dr_p * sc_j)
        pop_feats = _build_58_numeric_family_features(
            se_p, sr_p, np.floor(dint_ep / 100.0), np.floor(dint_rp / 100.0),
            np.log(dint_ep), np.log(dint_rp), de_p, dr_p,
            np.log10(de_p) - np.floor(np.log10(de_p)), np.log10(dr_p) - np.floor(np.log10(dr_p)),
            np.full_like(de_p, 3.0), np.full_like(dr_p, 3.0),
            m_ld=float(ld_ref.mean()), m_ds=float(np.log(dint_ref).mean()), m_rv=float(rv_ref_pool.mean()),
            m_fl=float((np.log10(rv_ref_pool) - np.floor(np.log10(rv_ref_pool))).mean()), m_wd=3.0,
            pool_rv_sorted=rv_ref_sorted, ld_priors=ld_priors_pop,
        )
        for pfn, pfv in pop_feats.items():
            for tn, tv in tgts_pop:
                r2_p = 0.0 if np.std(pfv) < 1e-12 else float(np.corrcoef(pfv, tv)[0, 1] ** 2)
                assert r2_p <= 0.001, f"M1j Tier-1 250k MC {pfn}->{tn} r^2={r2_p:.5f} > 0.001"

    def _sub_dummy_text(txt: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            _, _, ff = nn.extract_masked_clause_mentions_with_units(f"v {m.group(1)} {m.group(2)}")
            return dummy_by_fam[ff[0]]
        return num_pat.sub(_repl, txt)

    def _randomize_s3_split_sec3(hs: tuple[pg.PatientHistory, ...], d_idx: int, split_bit: int) -> tuple[pg.PatientHistory, ...]:
        rng_s = np.random.default_rng(np.random.SeedSequence([20260909, int(law.stream), int(d_idx), int(split_bit)]))
        slots: list[dict[tuple[int, int], tuple[int, int, int, str, str]]] = []
        pools: dict[tuple[int, int, str], list[int]] = {}
        for pi, h in enumerate(hs):
            me, mr = pg._extract_s3_measurement_notes(h)
            n_idx_e, n_idx_r = h.notes.index(me), h.notes.index(mr)
            row_sl: dict[tuple[int, int], tuple[int, int, int, str, str]] = {}
            for vt, n_idx, nt in ((0, n_idx_e, me), (1, n_idx_r, mr)):
                txt = nt.text
                m_hpi = re.search(r"HPI:(.*?)Interval History:", txt, re.S)
                m_lab = re.search(r"Labs/Imaging:(.*?)A&P:", txt, re.S)
                assert m_hpi and m_lab
                mh0 = next(num_pat.finditer(txt, m_hpi.start(1), m_hpi.end(1)))
                row_sl[(vt, 0)] = (n_idx, mh0.start(1), mh0.end(1), mh0.group(1), mh0.group(2))
                pools.setdefault((vt, 0, mh0.group(2)), []).append(pi)
                got1 = got2 = False
                for ml in num_pat.finditer(txt, m_lab.start(1), m_lab.end(1)):
                    _, _, ff = nn.extract_masked_clause_mentions_with_units(f"v {ml.group(1)} {ml.group(2)}")
                    if ff[0] == fam_order[1] and not got1:
                        row_sl[(vt, 1)] = (n_idx, ml.start(1), ml.end(1), ml.group(1), ml.group(2))
                        pools.setdefault((vt, 1, ml.group(2)), []).append(pi); got1 = True
                    elif ff[0] == fam_order[2] and not got2:
                        row_sl[(vt, 2)] = (n_idx, ml.start(1), ml.end(1), ml.group(1), ml.group(2))
                        pools.setdefault((vt, 2, ml.group(2)), []).append(pi); got2 = True
                assert got1 and got2
            slots.append(row_sl)
        rep_val: dict[tuple[int, int, int], str] = {}
        for key in sorted(pools.keys()):
            vt, ri, _ = key
            p_idxs = sorted(pools[key])
            perm = rng_s.permutation(len(p_idxs))
            for k_i, p_dst in enumerate(p_idxs):
                p_src = p_idxs[int(perm[k_i])]
                rep_val[(p_dst, vt, ri)] = slots[p_src][(vt, ri)][3]
        out_hs = []
        for pi, h in enumerate(hs):
            by_n: dict[int, list[tuple[int, int, str]]] = {}
            for (vt, ri), (n_idx, st_p, en_p, _, _) in slots[pi].items():
                by_n.setdefault(n_idx, []).append((st_p, en_p, rep_val[(pi, vt, ri)]))
            nns = []
            for ni, nt in enumerate(h.notes):
                if ni not in by_n:
                    nns.append(nt)
                else:
                    tx = nt.text
                    for st_p, en_p, rv in sorted(by_n[ni], key=lambda x: x[0], reverse=True):
                        tx = tx[:st_p] + rv + tx[en_p:]
                    nns.append(pg.PatientNote(nt.day, nt.note_type, tx))
            out_hs.append(pg.PatientHistory(notes=tuple(nns), labs=h.labs, vitals=h.vitals, pros=h.pros, encounters=h.encounters))
        return tuple(out_hs)

    def _extract_6(hs: tuple[pg.PatientHistory, ...]):
        raw_a, u_a, w_a, ulen_a, ld_a, ds_a = [], [], [], [], [], []
        for h in hs:
            me, mr = pg._extract_s3_measurement_notes(h)
            pairs = []
            for nt in (me, mr):
                k_txt = nt.text.split("\n\n")[3]
                m_hpi = re.search(r"HPI:(.*?)Interval History:", k_txt, re.S)
                m_lab = re.search(r"Labs/Imaging:(.*?)A&P:", k_txt, re.S)
                assert m_hpi and m_lab
                p1 = num_pat.findall(m_hpi.group(1))[0]
                p2 = p3 = None
                for vs, us in num_pat.findall(m_lab.group(1)):
                    _, _, ff = nn.extract_masked_clause_mentions_with_units(f"v {vs} {us}")
                    if ff[0] == fam_order[1] and p2 is None:
                        p2 = (vs, us)
                    elif ff[0] == fam_order[2] and p3 is None:
                        p3 = (vs, us)
                assert p2 and p3
                pairs.append((p1, p2, p3))
            ordered = [pairs[0][0], pairs[1][0], pairs[0][1], pairs[1][1], pairs[0][2], pairs[1][2]]
            raw_a.append([float(x[0]) for x in ordered])
            u_a.append([1 if x[1] in u1_set else 0 for x in ordered])
            w_a.append([len(x[0].replace(".", "")) for x in ordered])
            ulen_a.append([len(x[1]) for x in ordered])
            ld_a.append([int(next(c for c in x[0] if c in "123456789")) for x in ordered])
            ds_a.append([float(x[0].replace(".", "")) for x in ordered])
        return (np.asarray(raw_a), np.asarray(u_a, dtype=float), np.asarray(w_a), np.asarray(ulen_a), np.asarray(ld_a, dtype=float), np.asarray(ds_a))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    gkf = GroupKFold(n_splits=5)

    # 2. ALL-DRAW S3 CERTIFICATION LOOP (4 dev draws / 8 sealed draws!)
    for d in law.draws:
        st_d, tr_d = law.sample_draw(d)
        assert st_d.histories_ctx is not None and st_d.histories_q is not None
        assert tr_d.active_manual_cols == ()

        # 2a. 8/8 neural_numeric parsing across ALL draws!
        for h in st_d.histories_ctx + st_d.histories_q:
            assert len(nn.parse_patient_numeric_mentions(h)) == 8

        # 2b. P1-06 Real-target dummy substitution (full-chart AND block-3, word + char on ALL draws; TinyOncBERT on d=0!)
        blk_c = [_sub_dummy_text(pg._extract_s3_measurement_notes(h)[0].text.split("\n\n")[3]) + "\n" + _sub_dummy_text(pg._extract_s3_measurement_notes(h)[1].text.split("\n\n")[3]) for h in st_d.histories_ctx]
        blk_q = [_sub_dummy_text(pg._extract_s3_measurement_notes(h)[0].text.split("\n\n")[3]) + "\n" + _sub_dummy_text(pg._extract_s3_measurement_notes(h)[1].text.split("\n\n")[3]) for h in st_d.histories_q]
        full_c = [" ".join(_sub_dummy_text(nt.text) for nt in h.notes) for h in st_d.histories_ctx]
        full_q = [" ".join(_sub_dummy_text(nt.text) for nt in h.notes) for h in st_d.histories_q]
        real_tgts = (("prop", tr_d.metadata["true_prop_ctx"], tr_d.prop_q), ("mu0", tr_d.metadata["true_y0_ctx"], tr_d.mu0_q), ("cate", tr_d.metadata["true_ite_ctx"], tr_d.cate_q))
        for rep_nm, dc_x, dq_x in (("blk", blk_c, blk_q), ("full", full_c, full_q)):
            for an, ng in (("word", (1, 2)), ("char_wb", (3, 5))):
                vd = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=8000)
                Xc_d, Xq_d = vd.fit_transform(dc_x), vd.transform(dq_x)
                for tnm, yc_t, yq_t in real_tgts:
                    assert r2_score(yq_t, Ridge(alpha=10.0).fit(Xc_d, yc_t).predict(Xq_d)) <= 0.03, f"S3 dummy {rep_nm}/{an} leaked {tnm} on {law.law_id} d={d}"
        if d == 0:
            ec_d, eq_d = _embed_tinyoncbert(blk_c), _embed_tinyoncbert(blk_q)
            for tnm, yc_t, yq_t in real_tgts:
                assert r2_score(yq_t, Ridge(alpha=10.0).fit(ec_d, yc_t).predict(eq_d)) <= 0.02

        # 2c. P1-04 ALL-DRAW Date-Free Chronology:
        #     (i) Within-cohort skeleton-identity lookup OOF collapses (~0.50, <= 0.56)!
        #     (ii) Skeleton-grouped CV collapses!
        #     (iii) True per-patient randomized ordering test (full notes AND isolated block-3)!
        k_ec = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[0].text.split("\n\n")[3]) for h in st_d.histories_ctx]
        k_rc = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[1].text.split("\n\n")[3]) for h in st_d.histories_ctx]
        k_eq = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[0].text.split("\n\n")[3]) for h in st_d.histories_q]
        k_rq = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[1].text.split("\n\n")[3]) for h in st_d.histories_q]
        n_ec = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[0].text) for h in st_d.histories_ctx]
        n_rc = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[1].text) for h in st_d.histories_ctx]
        n_eq = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[0].text) for h in st_d.histories_q]
        n_rq = [num_pat.sub("[NUM]", pg._extract_s3_measurement_notes(h)[1].text) for h in st_d.histories_q]

        # (i) Within-cohort skeleton-identity lookup OOF (WAS 0.999 in Rev 3 -> collapses to ~0.50 in Rev 4!)
        id_docs = k_ec + k_rc
        id_y = np.array([0] * len(k_ec) + [1] * len(k_rc))
        oof_id = np.zeros(len(id_y))
        for tr_i, va_i in skf.split(np.zeros(len(id_y)), id_y):
            vid = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            oof_id[va_i] = LogisticRegression(C=1.0, max_iter=1000).fit(vid.fit_transform([id_docs[i] for i in tr_i]), id_y[tr_i]).predict_proba(vid.transform([id_docs[i] for i in va_i]))[:, 1]
        assert roc_auc_score(id_y, oof_id) <= 0.56, f"P1-04 S3 skeleton-identity OOF={roc_auc_score(id_y, oof_id):.4f} > 0.56 on {law.law_id} d={d}"

        # (ii) Skeleton-grouped 5-fold CV (hold out entire skeleton IDs!)
        groups_id = np.array([hash(s) % 1_000_000 for s in id_docs])
        oof_gk = np.zeros(len(id_y))
        for tr_i, va_i in gkf.split(np.zeros(len(id_y)), id_y, groups_id):
            vgk = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            oof_gk[va_i] = LogisticRegression(C=1.0, max_iter=1000).fit(vgk.fit_transform([id_docs[i] for i in tr_i]), id_y[tr_i]).predict_proba(vgk.transform([id_docs[i] for i in va_i]))[:, 1]
        assert 0.42 <= roc_auc_score(id_y, oof_gk) <= 0.58, f"P1-04 skeleton-grouped CV={roc_auc_score(id_y, oof_gk):.4f} on {law.law_id} d={d}"

        # (iii) True per-patient randomized ordering test on BOTH block-3 AND full notes!
        rng_ord = np.random.default_rng(20261227 + law.stream * 31 + d)
        flips_q = rng_ord.integers(0, 2, size=len(k_eq))  # 1 => (early, recent) order; 0 => (recent, early) swapped!
        for rep_nm, ec_l, rc_l, eq_l, rq_l in (("blk3", k_ec, k_rc, k_eq, k_rq), ("full", n_ec, n_rc, n_eq, n_rq)):
            v_ch = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            clf_ch = LogisticRegression(C=1.0, max_iter=1000).fit(v_ch.fit_transform(ec_l + rc_l), id_y)
            sc_a = clf_ch.predict_proba(v_ch.transform([eq_l[i] if flips_q[i] == 1 else rq_l[i] for i in range(len(eq_l))]))[:, 1]
            sc_b = clf_ch.predict_proba(v_ch.transform([rq_l[i] if flips_q[i] == 1 else eq_l[i] for i in range(len(eq_l))]))[:, 1]
            # Predict flip==1 iff score(second) > score(first) -> exact 50% randomized-order accuracy!
            acc_ord = float(np.mean((sc_b > sc_a).astype(int) == flips_q))
            assert 0.38 <= acc_ord <= 0.62, f"P1-04 randomized-order {rep_nm} acc={acc_ord:.4f} on {law.law_id} d={d}"
        if d == 0:
            ech_c = _embed_tinyoncbert(k_ec + k_rc)
            clf_eb = LogisticRegression(C=1.0, max_iter=1000).fit(ech_c, id_y)
            eb_a = clf_eb.predict_proba(_embed_tinyoncbert([k_eq[i] if flips_q[i] == 1 else k_rq[i] for i in range(len(k_eq))]))[:, 1]
            eb_b = clf_eb.predict_proba(_embed_tinyoncbert([k_rq[i] if flips_q[i] == 1 else k_eq[i] for i in range(len(k_eq))]))[:, 1]
            assert 0.38 <= float(np.mean((eb_b > eb_a).astype(int) == flips_q)) <= 0.62

        # 2d. Width W===3, equal unit char len, magnitude-only <= 0.58, unit-blind (GBDT + Spline) & value-blind <= 0.05 on ALL draws!
        r_c, u_c, w_c, ul_c, ld_c, ds_c = _extract_6(st_d.histories_ctx)
        r_q, u_q, w_q, ul_q, ld_q, ds_q = _extract_6(st_d.histories_q)
        assert np.all(w_c == 3) and np.all(w_q == 3)
        for j in range(6):
            assert len(np.unique(ul_c[:, j])) == 1 and len(np.unique(ul_q[:, j])) == 1
            bins = np.quantile(r_c[:, j], np.linspace(0, 1, 11)); bins[0] -= 1.0; bins[-1] += 1.0
            idx_b = np.digitize(r_c[:, j], bins)
            acc_m = sum(int((idx_b == b).sum() * max(u_c[idx_b == b, j].mean(), 1.0 - u_c[idx_b == b, j].mean())) for b in np.unique(idx_b)) / len(r_c)
            assert acc_m <= 0.58

        frac_c, frac_q = np.log10(r_c) - np.floor(np.log10(r_c)), np.log10(r_q) - np.floor(np.log10(r_q))
        ub_c = np.column_stack((np.log(r_c), frac_c, np.log(r_c[:, 1] / r_c[:, 0]), np.log(r_c[:, 3] / r_c[:, 2]), np.log(r_c[:, 5] / r_c[:, 4])))
        ub_q = np.column_stack((np.log(r_q), frac_q, np.log(r_q[:, 1] / r_q[:, 0]), np.log(r_q[:, 3] / r_q[:, 2]), np.log(r_q[:, 5] / r_q[:, 4])))
        for _, yc_t, yq_t in real_tgts:
            assert r2_score(yq_t, HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=0).fit(ub_c, yc_t).predict(ub_q)) <= 0.05
            assert r2_score(yq_t, make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2), Ridge(alpha=10.0)).fit(ub_c, yc_t).predict(ub_q)) <= 0.05
            assert r2_score(yq_t, HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=0).fit(u_c, yc_t).predict(u_q)) <= 0.05

        if d == 0:
            docs_c = [" ".join(nt.text for nt in h.notes) for h in st_d.histories_ctx]
            docs_q = [" ".join(nt.text for nt in h.notes) for h in st_d.histories_q]
            vb = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            assert r2_score(tr_d.prop_q, Ridge(1.0).fit(vb.fit_transform(docs_c), tr_d.metadata["true_prop_ctx"]).predict(vb.transform(docs_q))) <= 0.08
            vdb = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
            assert r2_score(tr_d.prop_q, Ridge(1.0).fit(vdb.fit_transform([re.sub(r"\d", "0", x) for x in docs_c]), tr_d.metadata["true_prop_ctx"]).predict(vdb.transform([re.sub(r"\d", "0", x) for x in docs_q]))) <= 0.05
            assert r2_score(tr_d.prop_q, Ridge(1.0).fit(ld_c, tr_d.metadata["true_prop_ctx"]).predict(ld_q)) <= 0.05
            assert r2_score(tr_d.prop_q, Ridge(1.0).fit(np.log(ds_c), tr_d.metadata["true_prop_ctx"]).predict(np.log(ds_q))) <= 0.05
            tl_c = np.array([[len(tok.encode(nt.text, add_special_tokens=False)) for nt in pg._extract_s3_measurement_notes(h)] for h in st_d.histories_ctx], dtype=float)
            tl_q = np.array([[len(tok.encode(nt.text, add_special_tokens=False)) for nt in pg._extract_s3_measurement_notes(h)] for h in st_d.histories_q], dtype=float)
            assert r2_score(tr_d.prop_q, Ridge(1.0).fit(tl_c, tr_d.metadata["true_prop_ctx"]).predict(tl_q)) <= 0.05

        # 2e. Exact order-symmetrization, ALL-DRAW order-blind GBDT drop >= 0.25, AND TRUE 2-COHORT PAIRED RANDOMIZATION (P1-06 / R:122)!
        canon_d = np.array([pg._read_s3_numeric_note(law, h) for h in st_d.histories_q])
        c_sw = canon_d.copy()
        c_sw[:, [0, 1]] = c_sw[:, [1, 0]]; c_sw[:, [2, 3]] = c_sw[:, [3, 2]]; c_sw[:, [4, 5]] = c_sw[:, [5, 4]]
        e_sw, a0_sw, a1_sw = pg._eval_s3_numeric_law(law, c_sw)
        for y_q, y_sw in ((tr_d.prop_q, e_sw), (tr_d.mu0_q, a0_sw.mu), (tr_d.cate_q, a1_sw.mu - a0_sw.mu)):
            avg = 0.5 * (y_q + y_sw)
            assert (0.0 if np.std(avg) < 1e-12 else float(np.corrcoef(avg, y_q)[0, 1] ** 2)) <= 0.02

        pc_d = np.array([pg._read_s3_numeric_note(law, h) for h in st_d.histories_ctx])
        # P1-06 TRUE 2-COHORT PAIRED RANDOMIZATION: randomize BOTH ctx (split_bit=0) AND q (split_bit=1) independently!
        hc_rand = _randomize_s3_split_sec3(st_d.histories_ctx, d, 0)
        hq_rand = _randomize_s3_split_sec3(st_d.histories_q, d, 1)
        pc_r = np.array([pg._read_s3_numeric_note(law, h) for h in hc_rand])
        pq_r = np.array([pg._read_s3_numeric_note(law, h) for h in hq_rand])

        def _s3_feats(arr: np.ndarray) -> np.ndarray:
            return np.column_stack((np.log(arr), np.log(arr[:, 1] / arr[:, 0]), np.log(arr[:, 3] / arr[:, 2]), np.log(arr[:, 5] / arr[:, 4])))

        fc_d, fq_t = _s3_feats(pc_d), _s3_feats(canon_d)
        fc_r, fq_r = _s3_feats(pc_r), _s3_feats(pq_r)
        fc_sym = np.column_stack((
            np.minimum(np.log(pc_d[:, 0]), np.log(pc_d[:, 1])), np.maximum(np.log(pc_d[:, 0]), np.log(pc_d[:, 1])),
            np.minimum(np.log(pc_d[:, 2]), np.log(pc_d[:, 3])), np.maximum(np.log(pc_d[:, 2]), np.log(pc_d[:, 3])),
            np.minimum(np.log(pc_d[:, 4]), np.log(pc_d[:, 5])), np.maximum(np.log(pc_d[:, 4]), np.log(pc_d[:, 5])),
        ))
        fq_sym = np.column_stack((
            np.minimum(np.log(canon_d[:, 0]), np.log(canon_d[:, 1])), np.maximum(np.log(canon_d[:, 0]), np.log(canon_d[:, 1])),
            np.minimum(np.log(canon_d[:, 2]), np.log(canon_d[:, 3])), np.maximum(np.log(canon_d[:, 2]), np.log(canon_d[:, 3])),
            np.minimum(np.log(canon_d[:, 4]), np.log(canon_d[:, 5])), np.maximum(np.log(canon_d[:, 4]), np.log(canon_d[:, 5])),
        ))
        for tnm, y_c_t, y_q_t in real_tgts:
            r2_full = r2_score(y_q_t, HistGradientBoostingRegressor(max_depth=5, max_iter=200, random_state=0).fit(fc_d, y_c_t).predict(fq_t))
            r2_ord_blind = r2_score(y_q_t, HistGradientBoostingRegressor(max_depth=5, max_iter=200, random_state=0).fit(fc_sym, y_c_t).predict(fq_sym))
            # Fit & evaluate on independently randomized ctx -> randomized q (BOTH GBDT and Spline!)
            r2_pr_gbdt = r2_score(y_q_t, HistGradientBoostingRegressor(max_depth=5, max_iter=200, random_state=0).fit(fc_r, y_c_t).predict(fq_r))
            r2_pr_spline = r2_score(y_q_t, make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2), Ridge(alpha=10.0)).fit(fc_r, y_c_t).predict(fq_r))
            assert r2_full >= 0.72, f"Canonical SI GBDT {tnm} R^2={r2_full:.4f} < 0.72 on {law.law_id} d={d}"
            assert (r2_full - r2_ord_blind) >= 0.25, f"Order-blind drop={r2_full - r2_ord_blind:.4f} < 0.25 on {law.law_id} d={d} {tnm}"
            assert r2_pr_gbdt <= 0.05, f"P1-06 2-cohort paired-rand GBDT {tnm} R^2={r2_pr_gbdt:.4f} > 0.05 on {law.law_id} d={d}"
            assert r2_pr_spline <= 0.05, f"P1-06 2-cohort paired-rand Spline {tnm} R^2={r2_pr_spline:.4f} > 0.05 on {law.law_id} d={d}"


# ---------------------------------------------------------------------------
# 7. Strict Sealed-Split Secrecy Firewall on Public Manifest & Plan Docs (PG-3 / PG-8)
# ---------------------------------------------------------------------------


def test_sealed_split_secrecy_firewall_on_prose_manifest_doc():
    for doc_path in (MANIFEST_DOC, PLAN_DOC):
        assert doc_path.is_file(), f"Missing public doc: {doc_path}"
        doc_low = doc_path.read_text(encoding="utf-8").lower()
        forbidden_exact = [
            *[l.law_id for l in SEALED_LAWS],
            *pg._PROSE_ENCOUNTER_SETTINGS["sealed_eval"],
            *pg._PROSE_ROUTINE_CODES["sealed_eval"]["icd"],
            *pg._PROSE_ROUTINE_CODES["sealed_eval"]["cpt"],
            *pg._PROSE_NOTE_TYPES[("sealed_eval", False)],
            *pg._PROSE_NOTE_TYPES[("sealed_eval", True)],
            pg._PROSE_CHANNELS["sealed_eval"]["lab_primary"],
            *pg._PROSE_CHANNELS["sealed_eval"]["lab_bg"],
            pg._PROSE_CHANNELS["sealed_eval"]["vital_primary"],
            *pg._PROSE_CHANNELS["sealed_eval"]["vital_bg"],
            pg._PROSE_CHANNELS["sealed_eval"]["pro_primary"],
            *pg._PROSE_CHANNELS["sealed_eval"]["pro_bg"],
            *{d.split()[-1] for d in pg._S3_DISTRACTORS["sealed_eval"]},
            "urothelial", "myeloma", "ovarian", "melanoma",
            "hematuria", "colitis", "hydronephrosis",
            "orthostatic", "lucency", "shingles", "zoster",
            "satiety", "alopecia", "ascites",
        ]
        for tok in forbidden_exact:
            assert tok.lower() not in doc_low, f"SECRECY FIREWALL VIOLATION: sealed token found in {doc_path.name}!"
