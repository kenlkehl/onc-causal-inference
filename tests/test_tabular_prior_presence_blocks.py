"""Modality blocks of the ``informative_presence_ehr`` prior family.

With ``PriorConfig.presence_modality_blocks`` the sampled block set decides which
clinical, presence, and SES/access columns exist, and presence/count and absent-block
columns stay observed. The default (``False``) keeps the family's original draws, and
the other seven families never read the setting.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from itertools import pairwise

import numpy as np
import pytest

from oci.tabular_pfn.prior import (
    DGP_FAMILIES,
    ROLE_TO_ID,
    PriorConfig,
    _inject_missingness_and_3state,
    sample_tabular_study,
)

FAMILY = "informative_presence_ehr"
BLOCKS = {"notes", "labs", "vitals", "encounters", "pros"}
ON = PriorConfig(presence_modality_blocks=True, design_split="train")


def _block_of(label: str) -> str | None:
    return label.split(":", 1)[1] if ":" in label else None


def _studies(n: int, *, seed0: int = 41_000, n_total: int = 160):
    for s in range(n):
        p = (30, 80, 240)[s % 3]
        yield sample_tabular_study(seed0 + s, n_total, num_features=p, prior=ON, family=FAMILY)


def test_the_sampled_block_set_decides_which_columns_exist():
    seen_blocks: set[int] = set()
    pro_only = 0
    core_by_blocks: dict[int, list[int]] = {}
    for ep in _studies(150):
        X, M, roles, meta = ep["X"], ep["M"], ep["roles"], ep["meta"]
        present = set(meta["modality_blocks"])
        groups = np.asarray(meta["column_groups"])
        assert present <= BLOCKS and len(present) == meta["n_blocks"] >= 1
        assert X.shape[1] == M.shape[1] == len(roles) == len(groups) == meta["p"]
        seen_blocks.add(len(present))
        for label in groups:
            kind, block = label.split(":", 1)[0], _block_of(label)
            if kind in ("clinical", "access") or (kind == "presence" and block != "cross_modal"):
                assert block in present, (label, present)
            elif kind == "absent":
                assert block not in present, (label, present)
            elif kind == "presence":
                assert len(present) >= 2  # cross-modal bursts need two modalities
            else:
                assert label == "padding"
            if kind == "access":
                assert block in ("notes", "encounters")
        # Every present block holds at least one column; clinical columns always exist
        for block in present:
            assert any(_block_of(g) == block and not g.startswith("absent:") for g in groups)
        assert np.char.startswith(groups, "clinical:").sum() >= 3
        if present == {"pros"}:
            pro_only += 1
            assert set(groups) <= {"clinical:pros", "presence:pros", "padding"} | {
                f"absent:{b}" for b in BLOCKS - {"pros"}
            }
            assert "acute_burst" not in meta["presence_kinds"]
        core = ~np.isin(groups, ["padding"]) & ~np.char.startswith(groups, "absent:")
        core_by_blocks.setdefault(len(present), []).append(int(core.sum()))

        # Causal roles sit only on present-block columns, or on 3-state indicators that copy the
        # missingness of a present-block column (never on absent-block or block-less padding)
        block_cols = np.where(core)[0]
        for j in np.where(roles >= ROLE_TO_ID["instrument"])[0]:
            if core[j]:
                continue
            assert groups[j] == "padding", groups[j]
            assert any(np.array_equal(X[:, j], M[:, k]) for k in block_cols), "role on a block-less column"
    assert seen_blocks == {1, 2, 3, 4, 5}
    assert pro_only >= 1
    means = [np.mean(core_by_blocks[k]) for k in sorted(core_by_blocks)]
    assert all(a < b for a, b in pairwise(means)), means


def test_presence_and_absent_block_columns_are_never_masked():
    clinical_nan = 0
    absent_seen = 0
    for ep in _studies(120, seed0=52_000):
        X, M, roles = ep["X"], ep["M"], ep["roles"]
        groups = np.asarray(ep["meta"]["column_groups"])
        assert np.array_equal(M.astype(bool), np.isnan(X))
        protected = np.char.startswith(groups, "presence:") | np.char.startswith(groups, "absent:")
        assert not np.isnan(X[:, protected]).any()
        absent = np.char.startswith(groups, "absent:")
        if absent.any():
            absent_seen += 1
            assert (X[:, absent] == 0.0).all() and (M[:, absent] == 0.0).all()
            assert (roles[absent] == ROLE_TO_ID["noise"]).all()
        clinical_nan += int(np.isnan(X[:, np.char.startswith(groups, "clinical:")]).any())
    assert absent_seen >= 10
    assert clinical_nan >= 60  # clinical and padding columns keep their missingness


def test_injection_leaves_protected_columns_observed_and_unreplaced():
    rng = np.random.default_rng(3)
    n, p = 200, 40
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.1] = np.nan
    X[:, :8] = rng.poisson(1.0, size=(n, 8)).astype(np.float32)  # always-observed counts
    roles = np.zeros(p, dtype=np.int64)
    roles[[0, 9, 10, 11]] = ROLE_TO_ID["confounder"]
    protected = np.zeros(p, dtype=bool)
    protected[:8] = True
    y_base = rng.standard_normal(n).astype(np.float32)
    prior = PriorConfig(missing_study_prob=1.0, mnar_prob=1.0)
    for seed in range(40):
        X_obs, M, _, _ = _inject_missingness_and_3state(
            X, y_base, roles, prior, np.random.default_rng(seed), protected=protected
        )
        assert np.array_equal(X_obs[:, :8], X[:, :8]) and not M[:, :8].any()
        assert np.array_equal(M.astype(bool), np.isnan(X_obs))
    # No protection keeps the original draws
    a = _inject_missingness_and_3state(X, y_base, roles, prior, np.random.default_rng(7))
    b = _inject_missingness_and_3state(X, y_base, roles, prior, np.random.default_rng(7), protected=None)
    for u, v in zip(a[:3], b[:3]):
        assert np.array_equal(u, v, equal_nan=True)
    with pytest.raises(ValueError, match="fully observed"):
        bad = protected.copy()
        bad[20] = True
        X_bad = X.copy()
        X_bad[0, 20] = np.nan
        _inject_missingness_and_3state(X_bad, y_base, roles, prior, np.random.default_rng(0), protected=bad)


@pytest.mark.parametrize("family", [f for f in DGP_FAMILIES if f != FAMILY])
def test_other_families_ignore_the_setting(family):
    for seed in (11, 12, 13):
        a = sample_tabular_study(seed, 150, num_features=70, prior=PriorConfig(), family=family)
        b = sample_tabular_study(seed, 150, num_features=70, prior=ON, family=family)
        for key in ("X", "M", "t", "y", "true_ite", "roles"):
            assert np.array_equal(a[key], b[key], equal_nan=True), (family, key)
        assert a["meta"] == b["meta"]


def _digest(ep: dict) -> str:
    """Discrete outputs only (roles, missingness, treatment, outcome, metadata)."""
    h = hashlib.sha256()
    for key in ("roles", "M", "t", "y"):
        h.update(np.ascontiguousarray(ep[key]).tobytes())
    # The separate role vector for a zero treatment coefficient did not
    # exist when these hashes were recorded. Keep every original field.
    meta = dict(ep["meta"])
    baseline = np.asarray(meta.pop("baseline_roles"))
    assert baseline.shape == ep["roles"].shape
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


#: Draws of the family with ``presence_modality_blocks=False``, recorded from the family's code
#: before the setting existed (keyed by seed and number of features).
LEGACY_DIGESTS = {
    (9100, 60): "ed4311535a6f8039",
    (9101, 300): "7366905123b62af2",
    (9102, 30): "256667a0379ef63c",
}


def test_default_keeps_the_original_family_draws():
    got = {
        key: _digest(sample_tabular_study(key[0], 140, num_features=key[1], prior=PriorConfig(), family=FAMILY))
        for key in LEGACY_DIGESTS
    }
    assert got == LEGACY_DIGESTS


def test_presets_and_train_flag(monkeypatch, tmp_path):
    from oci.tabular_pfn import cli
    from oci.tabular_pfn.presets import get_preset
    from oci.tabular_pfn.training import saved_prior_config

    assert get_preset("SparseTabularCausalPFN_2026-12-09")["prior"]["presence_modality_blocks"] is True
    for name in ("SparseTabularCausalPFN_2026-12-08", "SparseTabularCausalPFN_2026-11-29"):
        assert get_preset(name)["prior"]["presence_modality_blocks"] is False

    calls: list[dict] = []
    monkeypatch.setattr(cli, "run_tabular_training", lambda run_dir, steps, device, **kw: calls.append(kw))
    cli.main(["train", "--run-dir", str(tmp_path / "a"), "--preset", "SparseTabularCausalPFN_2026-12-09",
              "--device", "cpu"])
    cli.main(["train", "--run-dir", str(tmp_path / "b"), "--preset", "SparseTabularCausalPFN_2026-12-09",
              "--device", "cpu", "--no-presence-modality-blocks"])
    cli.main(["train", "--run-dir", str(tmp_path / "c"), "--steps", "5", "--device", "cpu"])
    assert [c["prior"].presence_modality_blocks for c in calls] == [True, False, False]
    record = json.loads((tmp_path / "b" / "train_args.json").read_text())
    assert set(record["differences_from_preset"]) == {"prior.presence_modality_blocks"}

    # A checkpoint saved before the setting existed resumes with the original family
    old = asdict(PriorConfig())
    old.pop("presence_modality_blocks")
    assert PriorConfig(**old).presence_modality_blocks is False
    assert saved_prior_config({"prior": old}).presence_modality_blocks is False
