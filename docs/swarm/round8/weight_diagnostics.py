"""Descriptive context balance from frozen predictions. No fitting or gates.

Execute from the locked source export after the official score commit. The two
diagnostic reweightings of the context are not alternative effect estimators.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.swarm.round8_factual import require


def features(history):
    """Patient-level observed timing, latest coded content and word sets."""
    feed = history.encounters
    visits = feed or ()
    n = len(visits)
    items = {}
    for v in visits:
        for kind, values in (
            ("setting", () if v.setting is None else (v.setting,)),
            ("dx", v.icd10cm or ()),
            ("procedure", v.cpt or ()),
        ):
            for value in values:
                key = kind, value.casefold()
                items[key] = max(items.get(key, 0.0), 1.0 / (1.0 + (-v.day) / 30.0))
    scale = math.sqrt(max(1, len(items)))
    recent = {k: v / scale for k, v in items.items()}
    terms = {
        w for note in history.notes for w in re.findall(r"\w+", note.text.casefold())
    }
    words = {w: 1.0 / math.sqrt(len(terms)) for w in terms}
    capture = [
        float(feed is None),
        float(feed == ()),
        math.log1p(n),
        math.log1p(-max((v.day for v in visits), default=0)),
        sum(v.setting is None for v in visits) / max(1, n),
    ]
    for key in ("icd10cm", "cpt"):
        values = [getattr(v, key) for v in visits]
        capture.extend((values.count(None) / max(1, n), values.count(()) / max(1, n)))
    return np.asarray(capture, dtype=float), recent, words


def center(k):
    col = k.mean(axis=0)
    return k - col[None, :] - col[:, None] + col.mean()


def content(rows):
    keys = {}
    indices = []
    values = []
    edges = [0]
    for row in rows:
        for k, v in sorted(row.items()):
            indices.append(keys.setdefault(k, len(keys)))
            values.append(v)
        edges.append(len(indices))
    x = csr_matrix((values, indices, edges), shape=(len(rows), len(keys)))
    # Subtracting nearly equal Gram entries can manufacture negative squared
    # distances. Center common features *before* taking inner products. For
    # all other columns, Cauchy-Schwarz guarantees at least half the second
    # moment survives centering. Keep that part sparse for large vocabularies.
    common = x.getnnz(axis=0) > len(rows) // 2
    rare = x[:, ~common]
    result = center((rare @ rare.T).toarray())
    if common.any():
        freq = x[:, common].tocsc()
        for i in range(0, freq.shape[1], 256):
            block = freq[:, i : i + 256].toarray()
            block -= block[:1].copy()
            block -= block.mean(axis=0)
            result += block @ block.T
    return result


def kernels(histories):
    if not histories:
        return {}
    obs, dx, note = zip(*(features(r) for r in histories), strict=True)
    z = np.stack(obs)
    z = z[:, np.ptp(z, axis=0) > 0]
    if z.shape[1]:
        z = (z - z.min(axis=0)) / np.ptp(z, axis=0)
        z = (z - z.mean(axis=0)) / z.std(axis=0)
    capture = z @ z.T
    x = content(dx)
    t = content(note)
    # Tensor of two centered feature maps, then center the products too.
    parts = {"capture": capture, "recent": x, "words": t}
    for name, main in (("capture_words", capture), ("recent_words", x)):
        raw = main * t
        k = center(raw)
        # A nearly constant product can be ill-conditioned even with both
        # operands varying. Do not amplify cancellation in its Gram matrix.
        if np.trace(k) > 1e-5 * np.trace(raw):
            parts[name] = k
    return {
        name: k / avg
        for name, k in parts.items()
        if (avg := float(np.trace(k) / len(k))) > 1e-12
    }


def measures(h, kernels):
    n = len(h)
    require(
        np.all(np.isfinite(h)) and np.all(h >= 0) and h.sum() > 0,
        "No positive observed mass",
    )
    d = h / h.sum() - 1 / n
    norm = {}
    for name, k in kernels.items():
        sq = float(d @ k @ d)
        require(sq >= -1.0e-10, "Negative squared imbalance")
        norm[name] = math.sqrt(max(0.0, sq))
    return {
        "mass": float(h.mean()),
        "ess": float(h.sum() ** 2 / (h @ h)),
        "distances": norm,
    }


def matches(stored, arm, stat):
    mass = stored[f"riesz_balance_residual_arm{arm}"] + 1
    ess = stored[f"riesz_ess_arm{arm}"]
    return math.isclose(
        stat["mass"], mass, abs_tol=1e-9, rel_tol=1e-10
    ) and math.isclose(stat["ess"], ess, abs_tol=1e-8, rel_tol=1e-10)


def diagnostic(s, t, p, ks):
    r = p.extra
    status = (
        "withheld"
        if r["point_estimate_withheld"]
        else "advisory"
        if r["abstained"]
        else "released"
    )
    if status == "withheld" or not t.metadata["identifiable"]:
        return {"status": status}
    arrays = r.get("_oof_audit_arrays")
    if not arrays:
        return {"status": status, "missing": "No out-of-fold weights"}
    scale = float(t.outcome_scale)
    maximum = min(50.0, 1 / max(float(r["eta_clip"]), 1e-4))
    a = np.asarray(s.A_ctx)
    prob = np.asarray(arrays["e_oof"])
    result = {"status": status, "arms": []}
    projected = 0.0
    noise = 0.0
    for arm in (0, 1):
        mask = (a == arm).astype(float)
        ip = 1 / np.clip(prob if arm else 1.0 - prob, 1e-4, 1.0)
        alpha = np.asarray(arrays[f"alpha{arm}_oof"])
        direct = mask * np.clip(alpha, 1.0, maximum)
        chosen = measures(direct, ks)
        source = "recorded"
        if not matches(r, arm, chosen):
            # A fit may fall back to ordinary inverse propensities. Require
            # both the mass and the effective sample size of the actual update.
            direct = mask * ip
            chosen = measures(direct, ks)
            source = "inverse fallback"
            if not matches(r, arm, chosen):
                return {"status": status, "missing": "Cannot verify fitted weights"}
        q = np.asarray(arrays[f"mu{arm}_oof"])
        mu = np.asarray(t.metadata[f"true_y{arm}_ctx"], dtype=float)
        signal = float((direct / direct.sum() - 1.0 / len(a)) @ (mu - q)) / scale
        projected += (2 * arm - 1) * signal
        if s.outcome_type != "rmst":
            noise += (
                (2 * arm - 1) * float(direct @ (s.Y_ctx - mu) / direct.sum()) / scale
            )
        result["arms"].append(
            {
                "arm": arm,
                "source": source,
                "target": chosen,
                "unweighted": measures(mask, ks),
                "inverse": measures(mask * np.clip(ip, 1.0, maximum), ks),
                "residual_imbalance": signal,
            }
        )
    ctx = np.asarray(t.metadata["true_y1_ctx"], dtype=float) - np.asarray(
        t.metadata["true_y0_ctx"], dtype=float
    )
    composition = (float(ctx.mean()) - t.ate_pop) / scale
    observed = (float(p.ate) - float(t.ate_pop)) / scale
    result.update(
        standardized_error=observed,
        composition=composition,
        residual_imbalance=projected,
    )
    if s.outcome_type != "rmst":
        gap = observed - composition - projected - noise
        result.update(weighted_noise=noise, nonlinear_remainder=gap)
        if s.outcome_type == "continuous":
            require(abs(gap) <= 1e-8, "Continuous target identity failed")
    return result


def assess(pairs):
    data = []
    for info, s, t, methods in pairs:
        ks = kernels(s.histories_ctx)
        for name, p in methods.items():
            data.append(
                {
                    "law": info["law"],
                    "group": info["group"],
                    "draw": info["draw"],
                    "method": name,
                    "outcome": s.outcome_type,
                    **diagnostic(s, t, p, ks),
                }
            )
    return data


def main():
    from scripts.swarm.round8_evidence import DOC, EVIDENCE, inventory
    from scripts.swarm.round8_trial import verified_pairs, verify_score_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("prediction_commit")
    parser.add_argument("score_commit")
    args = parser.parse_args()
    repo = args.repository.resolve()
    verify_score_commit(
        repo,
        args.prediction_commit,
        args.score_commit,
        inventory(repo / DOC / "results"),
    )
    _, pairs = verified_pairs(repo, args.prediction_commit, repo / EVIDENCE)
    print(json.dumps(assess(pairs), sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
