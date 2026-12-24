"""Public finite tables and an isolated pair-screen experiment for the theory memo.

These are algebra checks and a standalone comparison of variable screens. Neither
the pipeline nor any benchmark is run. The output is deterministic with the
single-thread settings given in theory.md.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np

from oci.swarm_pipeline import unified_v3 as u


GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def summarize_gate(
    a: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    delta: np.ndarray,
    *,
    outcome: str,
    center_at_p: bool,
) -> dict:
    """Evaluate a fixed direction on a known finite distribution with flat ATE zero."""
    psi = 0.5 if outcome == "binary" else 0.0
    d = delta - np.mean(delta)
    deployed = {}
    for alpha in GRID:
        contrast = alpha * d
        midpoint = np.full(len(a), psi)
        if center_at_p:
            midpoint += (0.5 - e) * contrast
        v0, v1, _, _ = u._reconstruct_deployed_arms_fold(
            midpoint, midpoint, midpoint[:2],
            contrast, contrast, contrast[:2], a, y, e, psi, psi,
            outcome_type=outcome,
            force_constant_contrast=alpha == 0.0,
            skip_binary_recal=True, midpoint_preserving_proj=True,
        )
        assert abs(np.mean(v0) - psi) < 1e-10
        assert abs(np.mean(v1) - psi) < 1e-10
        deployed[alpha] = v0, v1
    alpha, diag = u._select_deployed_rule_oof(
        GRID, deployed, a, y,
        outcome_type=outcome,
        z_margin=u.UnifiedCausalPipelineV35(
            use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
        )._oof_gate_margin(len(a)),
        require_candidate_accepted=True, e_oof=e, require_orthogonal_rloss=True,
        unweighted_orth_rloss=True, orth_rloss_z_ratio=0.5, arms_ok_z=1.0,
    )
    s = diag["alpha_scores"]["1.0"]
    return {
        "alpha": float(alpha),
        "full_factual_difference": round(float(s["mean_diff"]), 8),
        "full_r_difference": round(float(s["orth_rloss_mean_diff"]), 8),
    }


def allocation_table() -> list[dict]:
    """Two equally abundant modifier levels, each with exact arm proportions."""
    rows = []
    for outcome in ("continuous", "binary"):
        for p in (0.05, 0.10, 0.20, 0.35, 0.50, 0.90):
            blocks = []
            for x, av in itertools.product((-1, 1), (0, 1)):
                m = round(2000 * (p if av else 1 - p))
                d = (0.2 if outcome == "binary" else 1.0) * x
                if outcome == "binary":
                    successes = round((0.5 + (av - p) * d) * m)
                    y = np.r_[np.ones(successes), np.zeros(m - successes)]
                else:
                    y = (av - p) * d + np.tile([0.15, -0.15], m // 2)
                blocks.append(np.c_[np.full(m, av), y, np.full(m, d)])
            a, y, delta = np.vstack(blocks).T
            e = np.full(len(a), p)
            out = {"outcome": outcome, "p": p, "n": len(a)}
            for name, shift in (("fixed", False), ("centered", True)):
                row = summarize_gate(a, y, e, delta, outcome=outcome, center_at_p=shift)
                if outcome == "continuous":
                    v = p * (1 - p)
                    expected = -v if shift else 0.25 - 2 * v
                    assert abs(row["full_factual_difference"] - expected) < 1e-7
                    assert abs(row["full_r_difference"] + v) < 1e-7
                out[name] = row
            rows.append(out)
    return rows


def confounded_null() -> dict:
    """Closed-form confounded null. Both treatment arms have the same outcome law."""
    checks = {}
    for vary in (False, True):
        blocks = []
        for u0, u1, x, av in itertools.product((-1, 1), (-1, 1), (-1, 1), (0, 1)):
            g = u0 * u1
            p = 0.5 + 0.25 * g
            mu = 0.5 + 0.25 * g * (x if vary else 1)
            m = round(400 * (p if av else 1 - p))
            successes = round(mu * m)
            y = np.r_[np.ones(successes), np.zeros(m - successes)]
            blocks.append(np.c_[np.full(m, av), y, np.full(m, x), np.full(m, p), np.full(m, mu)])
        a, y, x, p, mu = np.vstack(blocks).T
        table = {}
        for e_oracle, m_oracle in itertools.product((False, True), repeat=2):
            e = p if e_oracle else np.full(len(a), 0.5)
            contrasts = []
            for av in (0, 1):
                ind = (a == av).astype(float)
                e_arm = e if av else 1.0 - e
                fitted = mu if m_oracle else np.full(len(a), np.mean(y[a == av]))
                contrasts.append(u._tmle_arm_exact(y, ind, fitted, e_arm, outcome_type="binary")[0])
            est = contrasts[1] - contrasts[0]
            expected = 0.25 if not (vary or e_oracle or m_oracle) else 0.0
            assert abs(est - expected) < 1e-10
            table[f"e{int(e_oracle)}_m{int(m_oracle)}"] = round(float(est), 8)
        if vary:
            for e_name, e in (("omitted", np.full(len(a), 0.5)), ("correct", p)):
                table[e_name] = {
                    name: summarize_gate(a, y, e, 0.25 * x, outcome="binary", center_at_p=shift)
                    for name, shift in (("fixed", False), ("centered", True))
                }
        checks["varying_drift" if vary else "constant_drift"] = table
    return checks


def pair_scores(x: np.ndarray, u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact centered self-normalized score and normalized sample correlation times sqrt(n)."""
    n, p = x.shape
    z = x - np.mean(x, axis=0)
    g = u_vec - np.mean(u_vec)
    z2, g2 = z * z, g * g
    cross = z.T @ z
    num = z.T @ (g[:, None] * z)
    den_cor = (z2.T @ z2 - cross**2 / n) * (np.sum(g2) / n)
    den_self = z2.T @ (g2[:, None] * z2) - 2 * (cross / n) * (z.T @ (g2[:, None] * z))
    den_self += (cross / n)**2 * np.sum(g2)
    indices = np.triu_indices(p, 1)
    return tuple(np.abs(num[indices]) / np.sqrt(np.maximum(den[indices], 1e-12))
                 for den in (den_self, den_cor))


def pair_screen(draws: int = 128, n: int = 240, p: int = 160) -> list[dict]:
    """An isolated score comparison. Only the first two columns contain any effect."""
    i, j = np.triu_indices(p, 1)
    threshold = math.sqrt(2.0 * math.log(len(i)))
    rows = []
    for law_idx, law in enumerate(("sign", "normal")):
        for strength in (0.0, 0.5, 1.0):
            counts = {
                "old_screen_contains_pair": 0, "old_threshold_contains_pair": 0,
                "direct_self_correct": 0, "direct_correlation_correct": 0,
                "direct_self_any": 0, "direct_correlation_any": 0,
            }
            for draw in range(draws):
                rng = np.random.default_rng([71231, draw, law_idx])
                x = rng.choice([-1.0, 1.0], size=(n, p)) if law == "sign" else rng.normal(size=(n, p))
                w = rng.choice([-0.5, 0.5], size=n)
                r = w * strength * x[:, 0] * x[:, 1] + rng.normal(size=n)
                g = w * (r - w * (w @ r) / (w @ w))
                relevance = u._cate_rao_scores(x, w, r)
                scan, hits = u._scan_2way_pairs(
                    x, relevance, g, max_scan=32, thr_mult=1.6, min_thr=2.0
                )
                counts["old_screen_contains_pair"] += int(0 in scan and 1 in scan)
                counts["old_threshold_contains_pair"] += int(
                    any(scan[ia] == 0 and scan[ib] == 1 for _, _, _, ia, ib in hits)
                )
                score_self, score_cor = pair_scores(x, g)
                if draw == 0:
                    prod = (x[:, 0] - x[:, 0].mean()) * (x[:, 1] - x[:, 1].mean())
                    residual = (prod - prod.mean()) * (g - g.mean())
                    assert abs(score_self[0] - abs(residual.sum()) / np.linalg.norm(residual)) < 1e-10
                    assert abs(score_cor[0] - math.sqrt(n) * abs(np.corrcoef(prod, g)[0, 1])) < 1e-10
                for label, scores in (("self", score_self), ("correlation", score_cor)):
                    idx = int(scores.argmax())
                    admitted = scores[idx] > threshold
                    counts[f"direct_{label}_any"] += int(admitted)
                    counts[f"direct_{label}_correct"] += int(admitted and idx == 0)
            rows.append({
                "features": law, "strength": strength, "n": n, "p": p, "draws": draws,
                "direct_screen_threshold": threshold, **counts,
            })
    return rows


def query_probe() -> list[dict]:
    reference = np.full(20, 0.5)
    q0, q1 = np.array([0.4, 0.5]), np.array([0.6, 0.5])
    records = []
    for bounded in (False, True):
        for size in (1, 2):
            _, _, tau = u.project_midpoint_preserving_arms(
                reference, reference, q0[:size], q1[:size], 0.5, 0.5, is_bounded=bounded,
            )
            records.append({"bounded": bounded, "batch_size": size, "first_contrast": round(float(tau[0]), 8)})
    return records


if __name__ == "__main__":
    report = {
        "gate": allocation_table(),
        "null": confounded_null(),
        "screen": pair_screen(),
        "query": query_probe(),
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
