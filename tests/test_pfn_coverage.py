"""Coverage assertions on the joint distribution and independent development controls."""

import numpy as np
import pytest

from causal_programs.unified import UnifiedPrior, draw_mechanism, render
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.program_prior import load_library
from oci.tabular_pfn.unified_audit import profile, realized_coverage
from oci.tabular_pfn.unified_challenge import clinical_studies
from oci.tabular_pfn.unified_prior import sample_unified_study
from scripts.pfn_mechanism_diagnostics import exact_study

PRIOR = PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"])
LIB = load_library(PRIOR.library_path)


def configured(**options):
    raw = dict(LIB.raw, coverage={**LIB.raw["coverage"], **options})
    return UnifiedPrior.parse(raw, LIB.path, "test")


@pytest.mark.parametrize(
    "bad",
    [
        {"separate_main": 0.8},
        {"quantile_crossing": -1},
        {"shared_adjustment": True},
        {"extra": 0.1},
        {"independent_columns": 1.2},
    ],
)
def test_invalid_coverage(bad):
    with pytest.raises(ValueError, match="coverage"):
        configured(**bad)


def test_archived_replay_unchanged_with_all_controls_off():
    old = load_library(LIB.path.with_name("unified_v4.json"))
    assert (
        old.sha256 == "7e92f60dc9a16fb6d01f52747776706ade075f70b8e5358b8d565988587cf086"
    )
    assert LIB.name == "unified_v5"
    raw = dict(old.raw, coverage={k: 0.0 for k in LIB.raw["coverage"]})
    off = UnifiedPrior.parse(raw, LIB.path, "off")
    for seed in range(30):
        a, b = [
            sample_unified_study(seed, 200, n_ctx=140, prior=PRIOR, library=lib)
            for lib in [old, off]
        ]
        for k in ("X", "M", "t", "y", "true_propensity", "true_y0", "true_y1", "roles"):
            np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("count", [1, 2, 3])
def test_clean_separate_support_and_matched_controls(count):
    lib = configured(
        separate_main=int(count == 1),
        separate_pair=int(count == 2),
        separate_triple=int(count == 3),
        shared_adjustment=1,
        quantile_crossing=1,
    )
    rng = np.random.default_rng(735)
    x = rng.integers(0, 2, (1024, 4)).astype(float)
    found = 0
    for seed in range(24):
        null = draw_mechanism(lib, seed, x, effect="zero", n_ctx=896)
        if not null.meta["shared_adjustment"]:
            continue
        found += 1
        for law in ("reversal", "varying", "constant"):
            m = draw_mechanism(lib, seed, x, effect=law, n_ctx=896)
            t, y, h = (set(m.meta["support"][k]) for k in ("t", "y", "tau"))
            assert t == y and t and not (t & h)
            assert not m.meta["unmeasured"] and not m.meta["collider_parents"]
            assert len(h) == (0 if law == "constant" else count)
            if len(h) > 1:
                assert m.meta["operators"]["tau"][0] in ("epistasis", "product")
            for ot in ("binary", "continuous", "rmst"):
                a = render(null, ot, censor_score=x[:, 0])
                b = render(m, ot, censor_score=x[:, 0])
                for k in ("true_y0", "true_propensity", "t"):
                    np.testing.assert_array_equal(a[k], b[k])
                assert not a["true_ite"].any()
                if law == "reversal" and ot != "rmst":
                    assert b["true_ite"].min() < 0 < b["true_ite"].max()
    assert found > 8


def test_realized_coverage_in_default_mixture():
    # Fixed study seeds. Guard the joint exposure, not just marginal operator counts.
    counts = []
    for i in range(400):
        ep = sample_unified_study(
            8400000 + 2 * i, 640, prior=PRIOR, library=LIB, n_ctx=512, num_features=32
        )
        m = ep["meta"]
        r = realized_coverage(ep)
        if m["shared_adjustment"]:
            assert not m["extraction"] and not ep["M"].any()
        if r["separate_pair"]:
            assert set(m["support"]["tau"]).isdisjoint(
                m["support"]["t"] + m["support"]["y"]
            )
        counts.append(r)
    assert sum(c["separate_pair"] for c in counts) >= 10
    assert sum(c["separate_triple"] for c in counts) >= 3
    assert sum(c["separate_pair_complete"] for c in counts) >= 3
    assert sum(c["measured_confounding_null"] for c in counts) >= 3
    assert sum(c["two_sided"] for c in counts) >= 20
    check = profile(
        PRIOR, studies=12, patients=160, queries=16, seed=931038, single_draws=0
    )
    assert "separate_pair_two_sided" in check["cells"]["all"]["realized_coverage"]


def test_clinical_challenge_has_matched_decoys_and_shares_noise():
    forms = set()
    for seed in range(25):
        studies = list(clinical_studies(seed, 256, 64, widths=(8, 32)))
        forms.add(studies[0]["modifier_form"])
        for s in studies[:2]:
            x = s["X"]
            binary = np.all((x == 0) | (x == 1) | np.isnan(x), axis=0)
            assert binary.sum() >= 3
        for ot in ("binary", "continuous", "rmst"):
            cells = [s for s in studies if s["endpoint"] == ot and s["width"] == 8]
            for s in cells[1:]:
                for k in ("X", "t", "true_y0"):
                    np.testing.assert_array_equal(s[k], cells[0][k])
                if ot == "continuous":
                    np.testing.assert_allclose(
                        s["y"] - s["t"] * s["true_ite"], cells[0]["y"], atol=1e-6
                    )
    assert forms == {"pair", "threshold", "smooth", "main"}


def test_clinical_challenge_link_is_feasible_and_uses_population_parameter():
    from scipy.special import logit

    links = set()
    for seed in range(25):
        for sign in (-1, 1):
            for study in clinical_studies(seed, 256, 64, sign=sign, widths=(8,)):
                if study["endpoint"] != "binary":
                    continue
                link = study["binary_link"]
                links.add(link)
                p0 = study["true_y0"]
                p1 = p0 + study["true_ite"]
                assert np.all((0 < p1) & (p1 < 1))
                if study["law"] == "constant":
                    change = {
                        "rd": p1 - p0,
                        "rr": p1 / p0 - 1,
                        "odds": logit(p1) - logit(p0),
                    }[link]
                    np.testing.assert_allclose(change, sign * study["contrast_unit"])
    assert links == {"rd", "rr", "odds"}


@pytest.mark.parametrize("effect", ["0", "0.125", "-0.125", "varying"])
def test_diagnostic_has_no_outcome_noise_within_cells(effect):
    for direction in (-1, 0, 1):
        x, t, y, cells = exact_study(1280, direction, effect)
        for cell in cells:
            rows = (x == cell).all(axis=1)
            gap = y[rows & (t == 1)].mean() - y[rows & (t == 0)].mean()
            target = (2 * cell[1] - 1) * 0.125 if effect == "varying" else float(effect)
            assert gap == target
