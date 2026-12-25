"""Invented frequency table for the direct weight learner and continuous targeting step."""

from functools import partial
from itertools import product

import numpy as np

from oci.swarm_pipeline.encounter_splits import NestedEncounters
from oci.swarm_pipeline.round3_components import (
    SentenceSetSplit,
    build_mkl_tensor_feature_dicts,
    fit_calibrated_riesz_sl_arm,
)
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory
from oci.swarm_pipeline.unified_v3 import (
    _canonical_col_keys,
    _honest_tmle_ate_and_ci,
    _marginal_relevance_scores,
    _solve_simplex_slsqp,
)


def history(sign):
    # Same dates, counts, mean positions and adjacent overlaps. Only latest C differs.
    settings = "DDCDCDD" if sign > 0 else "DCDDDCD"
    visits = tuple(
        PatientEncounter(day, setting)
        for day, setting in zip(
            (-70, -45, -35, -29, -20, -5, -1), settings, strict=True
        )
    )
    return PatientHistory(encounters=visits)


def run():
    outer, inner, x, t, draw = np.array(
        list(product(range(5), range(3), (-1, 1), (-1, 1), range(4)))
    ).T
    s = x * t
    a = (draw < 2 + s).astype(float)
    blank = np.zeros(len(s))
    histories = tuple(history(v) for v in x)
    views = {mode: NestedEncounters(histories, mode) for mode in ("bag", "sequence")}
    sentences = SentenceSetSplit(
        np.eye(2), tuple((int(v > 0),) for v in t), ((),) * len(s), len(s), 2, True
    )
    noise = np.random.default_rng(4501).standard_normal((len(s), 32))

    def design(rows, hold, mode, copy_text, distract, tensor):
        source, target = views[mode].pair(rows, hold)
        train, test = source.values, target.values
        if mode == "sequence":
            assert len(source.names) == 1 and "__age_setting" in source.names[0]
            np.testing.assert_allclose(train[:, 0], x[rows])
            np.testing.assert_allclose(test[:, 0], x[hold])
        else:
            assert not source.names
        left, right = [train], [test]
        if copy_text:
            left.append(t[rows, None])
            right.append(t[hold, None])
        if distract:
            mains = np.column_stack((x[rows], t[rows]))
            assert np.max(_marginal_relevance_scores(mains, a[rows])) < 1e-9
            scores = _marginal_relevance_scores(noise[rows], a[rows])
            assert np.count_nonzero(scores > 1e-6) >= 24
            left.append(noise[rows])
            right.append(noise[hold])
        if tensor:
            # Isolated counterfactual. V3.5 builds this block for other candidates.
            tr, [ev], _, _ = build_mkl_tensor_feature_dicts(
                {"encounter": train},
                [{"encounter": test}],
                sentences.slice_rows(rows),
                [sentences.slice_rows(hold)],
            )
            left.append(tr["mkl_encounter_x_tall"])
            right.append(ev["mkl_encounter_x_tall"])
        return np.hstack(left), np.hstack(right)

    def check(
        name,
        *,
        mode="sequence",
        copy_text=True,
        distract=False,
        tensor=False,
        oracle=False,
    ):
        e = 0.5 + (0.25 * s if oracle else blank)
        pair = partial(
            design, mode=mode, copy_text=copy_text, distract=distract, tensor=tensor
        )
        alpha = np.full((2, len(a)), np.nan)
        for k in np.unique(outer):
            tr, va = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
            train, test = pair(tr, va)
            for arm, p in enumerate((1 - e, e)):
                alpha[arm, va], *_ = fit_calibrated_riesz_sl_arm(
                    train,
                    test,
                    p[tr],
                    p[va],
                    (a[tr] == arm).astype(float),
                    inner[tr],
                    eta_clip=0.015,
                    solve_simplex_fn=_solve_simplex_slsqp,
                    marg_scores_fn=_marginal_relevance_scores,
                    canonical_keys_fn=partial(
                        _canonical_col_keys, sign_canonicalize=True
                    ),
                    sent_tr=sentences.slice_rows(tr),
                    sent_va=sentences.slice_rows(va),
                    feature_pair=lambda rows, hold, tr=tr: pair(tr[rows], tr[hold]),
                )
        assert np.isfinite(alpha).all()
        res = _honest_tmle_ate_and_ci(
            a,
            s,
            e,
            blank,
            blank,
            outer,
            outcome_type="continuous",
            eta_clip=0.015,
            alpha0_oof=alpha[0],
            alpha1_oof=alpha[1],
            relative_continuous=True,
            v35_enhanced=True,
        )
        h = alpha * np.stack((1 - a, a))
        w = h / h.sum(axis=1, keepdims=True)
        gaps = (w - 1 / len(a)) @ np.column_stack((x, t, s))
        mass = np.max(np.abs(h.mean(axis=1) - 1))
        mains = np.max(np.abs(gaps[:, :2]))
        point = gaps[1, 2] - gaps[0, 2]
        sd = np.linalg.norm(w)
        np.testing.assert_allclose(res["ate"], point, atol=1e-12)
        if mode == "bag" or not (copy_text or tensor):
            np.testing.assert_allclose(
                [mass, mains, point, sd], [0, 0, 1, 2 / np.sqrt(len(a))], atol=1e-9
            )
        print(f"{name:30} {mass:9.5f} {mains:9.5f} {point:9.5f} {sd:9.5f}")

    print(f"{'Design':30} {'Mass':>9} {'Main':>9} {'Gap':>9} {'Noise SD':>9}")
    check("Bag + compact text", mode="bag")
    check("Age + sentence set only", copy_text=False)
    check("Age + sentence set + tensor", copy_text=False, tensor=True)
    check("Age + compact text")
    check("Age + compact text + noise", distract=True)
    check("Noisy + tensor", distract=True, tensor=True)
    check("Noisy + exact anchor", distract=True, oracle=True)


if __name__ == "__main__":
    run()
