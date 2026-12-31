"""Round 11 Track C (R11-03 & Astra Priority 5): Trusted model interchange & persistence hardening tests.

Covers:
1. R11-03: Exact biconditional boundary-only validation of ``logit_moment``
   ``c0_override``/``c1_override`` in ``{0.0, 1.0}`` with ``lam0``/``lam1 == 0.0``.
2. Coordinated inferential substitution across ALL 4 projection regimes
   (``constant_contrast_box``, ``logit_moment``, ``midpoint_preserving`` [bounded & unbounded],
   ``joint_box``) proving Layer 3 external ``expected_digest`` / ``expected_release_manifest``
   catches 100% of coordinated shifts.
3. Release manifest creation/verification, ``load_trusted()`` / ``load_trusted_fitted_state()``,
   and ``require_expected_digest=True`` fail-closed contracts.
4. Transactional staged directory publication (fresh create, overwrite, non-dir refusal, and
   rollback on simulated mid-swap failure) + canonical digest parity vs recommended ``.zip``.
5. Static hygiene audit on ``oci/swarm_pipeline/persistence.py`` (zero pickle/copyreg/np.empty).
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.schema import FactualStudy
from oci.swarm_pipeline.persistence import (
    FORMAT_VERSION,
    RELEASE_MANIFEST_VERSION,
    _canonical_json_sha256,
    build_release_manifest,
    compute_saved_state_digest,
    load_fitted_state,
    load_trusted_fitted_state,
    verify_release_manifest,
)
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV35,
)


def _make_open_hte_studies(seed: int = 101, n: int = 180, nq: int = 12, d: int = 6) -> tuple[FactualStudy, FactualStudy]:
    """Synthetic tabular binary & continuous studies with strong HTE so open-gate projections fire."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n + nq, d))
    e = expit(0.35 * X[:, 0] - 0.25 * X[:, 1])
    A = (rng.uniform(size=n + nq) < e).astype(np.int8)

    # Strong opposite-sign binary HTE so the OOF CATE gate reliably opens
    lp0 = -2.2 * X[:, 0] + 0.6 * X[:, 1]
    lp1 = +2.2 * X[:, 0] - 0.6 * X[:, 1]
    p_obs = np.where(A == 1, expit(lp1), expit(lp0))
    Yb = rng.binomial(1, p_obs).astype(np.float64)

    # Strong continuous HTE
    m0 = 1.5 + 0.8 * X[:, 0] - 0.6 * X[:, 1]
    tau = 0.4 + 2.2 * X[:, 0] - 1.4 * X[:, 1]
    Yc = m0 + A * tau + rng.normal(0.0, 0.50, size=n + nq)

    st_bin = FactualStudy(
        study_id=f"r11_p5_bin_{seed}",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A[:n],
        Y_ctx=Yb[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
    )
    st_cont = FactualStudy(
        study_id=f"r11_p5_cont_{seed}",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A[:n],
        Y_ctx=Yc[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
    )
    return st_bin, st_cont


def _read_zip_parts(zp: Path) -> tuple[dict, bytes, bytes]:
    with zipfile.ZipFile(zp, "r") as zf:
        m = json.loads(zf.read("manifest.json").decode("utf-8"))
        npz_b = zf.read("arrays.npz")
        lgb_b = zf.read("lgb_models.json")
    return m, npz_b, lgb_b


def _repack(
    tmp_path: Path,
    m_obj: dict,
    npz_b: bytes,
    lgb_b: bytes,
    *,
    name: str,
    as_dir: bool = False,
) -> Path:
    mc = json.loads(json.dumps(m_obj))
    mc["arrays_sha256"] = hashlib.sha256(npz_b).hexdigest()
    mc["lgb_models_sha256"] = hashlib.sha256(lgb_b).hexdigest()
    mc["state_sha256"] = _canonical_json_sha256(mc["state"])
    m_bytes = json.dumps(mc, sort_keys=True, allow_nan=False).encode("utf-8")
    out_p = tmp_path / name
    if as_dir:
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "manifest.json").write_bytes(m_bytes)
        (out_p / "arrays.npz").write_bytes(npz_b)
        (out_p / "lgb_models.json").write_bytes(lgb_b)
    else:
        with zipfile.ZipFile(out_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", m_bytes)
            zf.writestr("arrays.npz", npz_b)
            zf.writestr("lgb_models.json", lgb_b)
    return out_p


def _assert_rejected_everywhere(path_p: Path, cls_t: type, match_pat: str) -> None:
    with pytest.raises(ValueError, match=match_pat):
        load_fitted_state(path_p)
    with pytest.raises(ValueError, match=match_pat):
        cls_t.load(path_p)
    with pytest.raises(ValueError, match=match_pat):
        compute_saved_state_digest(path_p)


# ---------------------------------------------------------------------------
# 1. R11-03: Strict Boundary-Only logit_moment Override Validation
# ---------------------------------------------------------------------------


def test_r11_03_logit_moment_override_boundary_invariants(tmp_path: Path) -> None:
    """R11-03: logit_moment restricts c0_override/c1_override strictly to {0.0, 1.0} with lam == 0.0."""
    st_bin, _ = _make_open_hte_studies(seed=211, n=180, nq=10, d=6)
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=5)
    zp = tmp_path / "lm_valid.zip"
    est.save(zp)
    m_base, npz_b, lgb_b = _read_zip_parts(zp)
    s4 = m_base["state"]["stage4_projection"]
    assert s4["mode"] == "logit_moment"
    psi0 = float(s4["psi0"])
    psi1 = float(s4["psi1"])
    assert 0.05 < psi0 < 0.95 and 0.05 < psi1 < 0.95
    assert s4["c0_override"] is None and s4["c1_override"] is None

    # 1. Interior psi0 with exact c0_override == psi0 (previously accepted!) -> REJECTED in zip & dir!
    m1 = json.loads(json.dumps(m_base))
    m1["state"]["stage4_projection"]["c0_override"] = psi0
    _assert_rejected_everywhere(
        _repack(tmp_path, m1, npz_b, lgb_b, name="lm_int_c0_eq.zip"),
        UnifiedCausalPipelineV35,
        "c0_override.*forbidden for interior",
    )
    _assert_rejected_everywhere(
        _repack(tmp_path, m1, npz_b, lgb_b, name="lm_int_c0_eq_dir", as_dir=True),
        UnifiedCausalPipelineV35,
        "c0_override.*forbidden for interior",
    )

    # 2. Interior psi1 with c1_override == psi1 AND lam1 == 0.0 -> STILL REJECTED!
    m2 = json.loads(json.dumps(m_base))
    m2["state"]["stage4_projection"]["c1_override"] = psi1
    m2["state"]["stage4_projection"]["lam1"] = 0.0
    _assert_rejected_everywhere(
        _repack(tmp_path, m2, npz_b, lgb_b, name="lm_int_c1_eq.zip"),
        UnifiedCausalPipelineV35,
        "c1_override.*forbidden for interior",
    )

    # 3. Interior psi0 with boundary value c0_override == 0.0 -> REJECTED!
    m3 = json.loads(json.dumps(m_base))
    m3["state"]["stage4_projection"]["c0_override"] = 0.0
    m3["state"]["stage4_projection"]["lam0"] = 0.0
    _assert_rejected_everywhere(
        _repack(tmp_path, m3, npz_b, lgb_b, name="lm_int_c0_zero.zip"),
        UnifiedCausalPipelineV35,
        "c0_override.*forbidden for interior",
    )

    # Helper to construct a boundary psi0 == 0.0 or psi1 == 1.0 state cleanly (consistent with ATE/CI)
    def _with_boundary_arm(arm: int, target_val: float, c_ov: float | None, lam_v: float) -> dict:
        mb = json.loads(json.dumps(m_base))
        st = mb["state"]
        old_p0 = float(st["psi0"])
        old_p1 = float(st["psi1"])
        new_p0 = target_val if arm == 0 else old_p0
        new_p1 = target_val if arm == 1 else old_p1
        new_ate = new_p1 - new_p0
        se_v = float(st["ate_se"])
        t_crit = float(st["base_extra_template"]["t_crit"])
        st["psi0"] = new_p0
        st["psi1"] = new_p1
        st["ate"] = new_ate
        st["ate_ci_low"] = new_ate - t_crit * se_v
        st["ate_ci_high"] = new_ate + t_crit * se_v
        p4 = st["stage4_projection"]
        p4["psi0"] = new_p0
        p4["psi1"] = new_p1
        if arm == 0:
            p4["c0_override"] = c_ov
            p4["lam0"] = lam_v
        else:
            p4["c1_override"] = c_ov
            p4["lam1"] = lam_v
        return mb

    # 4. Boundary psi0 == 0.0 with nonzero lam0 -> REJECTED!
    m4 = _with_boundary_arm(0, 0.0, 0.0, 1.25)
    _assert_rejected_everywhere(
        _repack(tmp_path, m4, npz_b, lgb_b, name="lm_bnd0_lam.zip"),
        UnifiedCausalPipelineV35,
        "requires c0_override == 0.0 and lam0 == 0.0",
    )

    # 5. Boundary psi0 == 0.0 with missing c0_override=None -> REJECTED!
    m5 = _with_boundary_arm(0, 0.0, None, 0.0)
    _assert_rejected_everywhere(
        _repack(tmp_path, m5, npz_b, lgb_b, name="lm_bnd0_none.zip"),
        UnifiedCausalPipelineV35,
        "requires c0_override == 0.0 and lam0 == 0.0",
    )

    # 6. Boundary psi1 == 1.0 with nonzero lam1 -> REJECTED!
    m6 = _with_boundary_arm(1, 1.0, 1.0, -0.75)
    _assert_rejected_everywhere(
        _repack(tmp_path, m6, npz_b, lgb_b, name="lm_bnd1_lam.zip"),
        UnifiedCausalPipelineV35,
        "requires c1_override == 1.0 and lam1 == 0.0",
    )

    # 7. Boundary psi1 == 1.0 with wrong c1_override=0.0 -> REJECTED!
    m7 = _with_boundary_arm(1, 1.0, 0.0, 0.0)
    _assert_rejected_everywhere(
        _repack(tmp_path, m7, npz_b, lgb_b, name="lm_bnd1_wrong.zip"),
        UnifiedCausalPipelineV35,
        "requires c1_override == 1.0 and lam1 == 0.0",
    )

    # 8. Legitimate exact boundary overrides (psi0=0.0 -> c0=0.0, lam0=0.0; psi1=1.0 -> c1=1.0, lam1=0.0) -> ACCEPTED!
    m8a = _with_boundary_arm(0, 0.0, 0.0, 0.0)
    zp8a = _repack(tmp_path, m8a, npz_b, lgb_b, name="lm_bnd0_ok.zip")
    st8a = load_fitted_state(zp8a)
    assert st8a.stage4_projection is not None and st8a.stage4_projection.c0_override == 0.0

    m8b = _with_boundary_arm(1, 1.0, 1.0, 0.0)
    zp8b = _repack(tmp_path, m8b, npz_b, lgb_b, name="lm_bnd1_ok.zip")
    st8b = load_fitted_state(zp8b)
    assert st8b.stage4_projection is not None and st8b.stage4_projection.c1_override == 1.0

    # 9. Also enforced on fold-level stage6_projections!
    m9 = json.loads(json.dumps(m_base))
    s6_list = m9["state"]["folds"][0]["stage6_projections"]
    lm_s6 = [entry for entry in s6_list if entry[1]["mode"] == "logit_moment"]
    assert len(lm_s6) >= 1
    lm_s6[0][1]["c0_override"] = float(lm_s6[0][1]["psi0"])
    _assert_rejected_everywhere(
        _repack(tmp_path, m9, npz_b, lgb_b, name="lm_s6_int_c0.zip"),
        UnifiedCausalPipelineV35,
        "c0_override.*forbidden for interior",
    )


# ---------------------------------------------------------------------------
# 2. Coordinated Inferential Substitution Across ALL 4 Projection Regimes
# ---------------------------------------------------------------------------


def _apply_coordinated_shift(m_obj: dict, delta: float) -> dict:
    """Apply a fully coupled inferential shift across state + stage4_projection (passes Layer 1 & 2)."""
    mc = json.loads(json.dumps(m_obj))
    st = mc["state"]
    p4 = st["stage4_projection"]
    mode = p4["mode"]
    is_b = bool(p4["is_bounded"])
    lo = float(p4["lo"])
    hi = float(p4["hi"])

    p0 = float(st["psi0"])
    p1_old = float(st["psi1"])
    # Pick a shift direction that stays strictly interior to [lo, hi] if bounded
    if is_b and (p1_old + delta >= hi - 0.02):
        delta = -abs(delta)
    p1_new = p1_old + delta
    ate_new = p1_new - p0
    se_v = float(st["ate_se"])
    t_crit = float(st["base_extra_template"]["t_crit"])

    st["psi1"] = p1_new
    st["ate"] = ate_new
    st["ate_ci_low"] = ate_new - t_crit * se_v
    st["ate_ci_high"] = ate_new + t_crit * se_v
    p4["psi1"] = p1_new

    if mode in ("constant_contrast_box", "midpoint_preserving"):
        if not is_b:
            p4["tau_c"] = ate_new
            p4["upper_const"] = hi
        else:
            tau_b = min(max(p1_new, lo), hi) - min(max(p0, lo), hi)
            p4["tau_c"] = tau_b
            p4["upper_const"] = max(lo, hi - abs(tau_b))
    elif mode == "logit_moment":
        p4["lam1"] = float(p4["lam1"]) + 0.15
    elif mode == "joint_box":
        p4["lam1"] = float(p4["lam1"]) + delta
    return mc


def test_coordinated_substitution_caught_across_all_4_projection_regimes(tmp_path: Path) -> None:
    """Astra Priority 5: Prove external expected_digest & release manifest catch coordinated shifts in ALL 4 regimes."""
    st_bin, st_cont = _make_open_hte_studies(seed=307, n=180, nq=10, d=6)

    cases = [
        (
            "constant_contrast_box",
            UnifiedCausalPipelineV35,
            UnifiedCausalPipelineV35.round10_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1, oof_select_z_margin=10.0
            ),
            st_bin,
        ),
        (
            "logit_moment",
            UnifiedCausalPipelineV35,
            UnifiedCausalPipelineV35.round10_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
            ),
            st_bin,
        ),
        (
            "midpoint_preserving_unbounded",
            UnifiedCausalPipelineV35,
            UnifiedCausalPipelineV35.round10_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
            ),
            st_cont,
        ),
        (
            "midpoint_preserving_bounded",
            UnifiedCausalPipelineV35,
            UnifiedCausalPipelineV35.round9_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
            ),
            st_bin,
        ),
        (
            "joint_box",
            NestedSmallBaseline,
            NestedSmallBaseline(n_folds=3, use_neural_text=False, oof_select_z_margin=0.0),
            st_bin,
        ),
    ]

    seen_modes: set[str] = set()
    for tag, cls_t, est, st in cases:
        est.fit(st, seed=13)
        zp = tmp_path / f"orig_{tag}.zip"
        est.save(zp)
        orig_digest = compute_saved_state_digest(zp)
        rel_path = tmp_path / f"rel_{tag}.json"
        rel_m = build_release_manifest(zp, output_path=rel_path, metadata={"regime": tag})
        assert rel_m["archive_digest"] == orig_digest
        assert verify_release_manifest(zp, rel_path) == orig_digest

        m_orig, npz_b, lgb_b = _read_zip_parts(zp)
        mode = m_orig["state"]["stage4_projection"]["mode"]
        seen_modes.add(mode)
        if tag.startswith("midpoint_preserving"):
            assert mode == "midpoint_preserving"
            assert bool(m_orig["state"]["stage4_projection"]["is_bounded"]) == (tag.endswith("_bounded"))
        else:
            assert mode == tag

        # Build a fully coordinated inferential substitution that remains Layer-1/Layer-2 self-consistent
        m_coord = _apply_coordinated_shift(m_orig, delta=0.06)
        zp_coord = _repack(tmp_path, m_coord, npz_b, lgb_b, name=f"coord_{tag}.zip")
        dp_coord = _repack(tmp_path, m_coord, npz_b, lgb_b, name=f"coord_{tag}_dir", as_dir=True)

        # Demonstrate explicitly why Layer 3 external pinning is necessary (coordinated shift passes unpinned)
        unpinned_st = load_fitted_state(zp_coord)
        assert abs(unpinned_st.ate - float(m_coord["state"]["ate"])) <= 1e-12
        assert compute_saved_state_digest(zp_coord) != orig_digest

        # Layer 3 external provenance catches 100% of coordinated substitutions across ZIP & dir!
        for bad_p in (zp_coord, dp_coord):
            with pytest.raises(ValueError, match="archive digest mismatch"):
                cls_t.load_trusted(bad_p, expected_digest=orig_digest)
            with pytest.raises(ValueError, match="archive digest mismatch"):
                cls_t.load_trusted(bad_p, expected_release_manifest=rel_path)
            with pytest.raises(ValueError, match="archive digest mismatch"):
                load_trusted_fitted_state(bad_p, expected_digest=orig_digest)
            with pytest.raises(ValueError, match="archive digest mismatch"):
                verify_release_manifest(bad_p, rel_m)

    assert seen_modes == {"constant_contrast_box", "logit_moment", "midpoint_preserving", "joint_box"}


# ---------------------------------------------------------------------------
# 3. Release Manifest, Trusted Loading & Transactional Directory Publication
# ---------------------------------------------------------------------------


def test_trusted_loading_release_manifest_and_transactional_dir_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Priority 5: fail-closed trusted loaders, release manifest tamper checks, & atomic dir publication."""
    st_bin, _ = _make_open_hte_studies(seed=409, n=140, nq=8, d=5)
    est1 = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=1)
    pred1 = est1.predict(st_bin.X_manual_q)

    zp = tmp_path / "model.zip"
    dp = tmp_path / "model_dir"
    est1.save(zp)
    est1.save(dp, as_directory=True)

    # Zero leftover staging/backup sibling directories after fresh directory publish
    siblings = {p.name for p in tmp_path.iterdir()}
    assert siblings == {"model.zip", "model_dir"}
    assert {p.name for p in dp.iterdir()} == {"manifest.json", "arrays.npz", "lgb_models.json"}

    dig_zip = compute_saved_state_digest(zp)
    dig_dir = compute_saved_state_digest(dp)
    assert dig_zip == dig_dir

    # Release manifest positive tests (zero raw training rows, RFC-8259 JSON, bit-exact load_trusted)
    rel_p = tmp_path / "release_manifest.json"
    rel_d = build_release_manifest(zp, output_path=rel_p, metadata={"release": "r11-test", "n_checks": 4})
    assert rel_d["release_manifest_version"] == RELEASE_MANIFEST_VERSION
    assert rel_d["format_version"] == FORMAT_VERSION
    assert rel_d["archive_digest"] == dig_zip
    assert rel_d["estimator_class"] == "UnifiedCausalPipelineV35"
    assert rel_d["outcome_type"] == "binary"
    assert rel_d["rmst_horizon"] is None
    assert "Y_ctx" not in json.dumps(rel_d) and "A_ctx" not in json.dumps(rel_d)

    # load_trusted() & load_trusted_fitted_state() succeed with digest OR manifest (dict or file)
    for src_p in (zp, dp):
        ld_dig = UnifiedCausalPipelineV35.load_trusted(src_p, expected_digest=dig_zip)
        ld_man = UnifiedCausalPipelineV35.load_trusted(src_p, expected_release_manifest=rel_p)
        ld_both = UnifiedCausalPipelineV35.load_trusted(
            src_p, expected_digest=dig_zip, expected_release_manifest=rel_d
        )
        for ld in (ld_dig, ld_man, ld_both):
            pr = ld.predict(st_bin.X_manual_q)
            assert np.array_equal(pr.mu0, pred1.mu0)
            assert np.array_equal(pr.mu1, pred1.mu1)
            assert np.array_equal(pr.cate, pred1.cate)
        assert load_trusted_fitted_state(src_p, expected_release_manifest=rel_p).ate == est1._fitted_state.ate  # type: ignore[union-attr]

    # Fail-closed refusal when external anchor is omitted or mismatched
    with pytest.raises(ValueError, match="requires an external expected_digest"):
        UnifiedCausalPipelineV35.load_trusted(zp)
    with pytest.raises(ValueError, match="requires an external expected_digest"):
        load_trusted_fitted_state(zp)
    with pytest.raises(ValueError, match="requires an external expected_digest"):
        UnifiedCausalPipelineV35.load(zp, require_expected_digest=True)
    with pytest.raises(ValueError, match="disagrees with expected_release_manifest"):
        UnifiedCausalPipelineV35.load_trusted(zp, expected_digest="0" * 64, expected_release_manifest=rel_d)

    # Tampering any bound field in release manifest -> REJECTED!
    for key, bad_val, pat in (
        ("archive_digest", "f" * 64, "archive digest mismatch"),
        ("estimator_config_sha256", "a" * 64, "estimator_config_sha256 mismatch"),
        ("estimator_class", "NestedSmallBaseline", "estimator_class mismatch"),
        ("method_name", "tampered_method", "method_name mismatch"),
        ("outcome_type", "continuous", "outcome_type mismatch"),
        ("modality", "multimodal_all", "modality mismatch"),
        ("abstained", True, "abstained mismatch"),
    ):
        bad_m = json.loads(json.dumps(rel_d))
        bad_m[key] = bad_val
        with pytest.raises(ValueError, match=pat):
            verify_release_manifest(zp, bad_m)
        with pytest.raises(ValueError, match=pat):
            UnifiedCausalPipelineV35.load_trusted(zp, expected_release_manifest=bad_m)

    bad_extra = json.loads(json.dumps(rel_d))
    bad_extra["extra_key"] = 1
    with pytest.raises(ValueError, match="Unexpected key"):
        verify_release_manifest(zp, bad_extra)

    # Refusing to overwrite a regular file with as_directory=True
    reg_file = tmp_path / "not_a_dir.txt"
    reg_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        est1.save(reg_file, as_directory=True)

    # Transactional directory overwrite (second model replaces first cleanly, zero leftover temp dirs)
    est2 = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=2)
    est2.save(dp, as_directory=True)
    dig2 = compute_saved_state_digest(dp)
    assert dig2 != dig_dir
    leftover = [p.name for p in tmp_path.iterdir() if p.name.startswith(".model_dir.")]
    assert leftover == []
    pred2 = est2.predict(st_bin.X_manual_q)
    pred2_ld = UnifiedCausalPipelineV35.load_trusted(dp, expected_digest=dig2).predict(st_bin.X_manual_q)
    assert np.array_equal(pred2.mu0, pred2_ld.mu0)

    # Simulated mid-swap failure rolls back directory intact to est2 (verified by dig2!)
    real_rename = os.rename
    rename_calls = {"n": 0}

    def _fail_second_rename(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        rename_calls["n"] += 1
        if rename_calls["n"] == 2:
            raise OSError("simulated disk failure during directory swap")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", _fail_second_rename)
    with pytest.raises(OSError, match="simulated disk failure"):
        est1.save(dp, as_directory=True)
    monkeypatch.undo()

    # Original est2 directory MUST be 100% intact and pass digest pinning!
    assert compute_saved_state_digest(dp) == dig2
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".model_dir.")] == []


# ---------------------------------------------------------------------------
# 4. Round 11 pre_bin_recal_arm1 Round-Trip & Strict Validation / Tamper Guards
# ---------------------------------------------------------------------------


def test_r11_pre_bin_recal_arm1_roundtrip_and_strict_tamper_guards(tmp_path: Path) -> None:
    """Verify optional stage4_projection.pre_bin_recal_arm1 round-trips bit-exact and fails closed elsewhere."""
    from oci.swarm_pipeline.fitted_predict import CalibratorSpec

    st_bin, st_cont = _make_open_hte_studies(seed=509, n=180, nq=10, d=6)

    # 1. Round 10 archive omits pre_bin_recal_arm1 and rejects injected pre_bin_recal_arm1!
    est_r10 = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=7)
    zp_r10 = tmp_path / "r10_bin.zip"
    est_r10.save(zp_r10)
    m_r10, npz_r10, lgb_r10 = _read_zip_parts(zp_r10)
    assert "pre_bin_recal_arm1" not in m_r10["state"]["stage4_projection"]
    cal_dummy = {
        "kind": "logit_platt",
        "a": 0.0,
        "b": 0.85,
        "b2": 1.0,
        "z_center": 0.0,
        "loc": 0.0,
        "scale": 1.0,
        "clip_lo": 1e-6,
        "clip_hi": 1.0 - 1e-6,
        "logit_eps": 1e-4,
        "logit_cap": 25.0,
        "x_thresholds": None,
        "y_thresholds": None,
        "logodds_terms": [],
    }
    m_r10_inj = json.loads(json.dumps(m_r10))
    if m_r10_inj["state"]["stage4_projection"]["pre_bin_recal"] is None:
        m_r10_inj["state"]["stage4_projection"]["pre_bin_recal"] = dict(cal_dummy)
    m_r10_inj["state"]["stage4_projection"]["pre_bin_recal_arm1"] = dict(cal_dummy)
    _assert_rejected_everywhere(
        _repack(tmp_path, m_r10_inj, npz_r10, lgb_r10, name="r10_inj_arm1.zip"),
        UnifiedCausalPipelineV35,
        "Unexpected key",
    )

    # 2. Round 11 S3 binary archive supports pre_bin_recal_arm1 bit-exact across .zip & dir!
    est_r11 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=7)
    fs = est_r11._fitted_state
    assert fs is not None and fs.stage4_projection is not None
    assert fs.selected_alpha > 0.0
    if fs.stage4_projection.pre_bin_recal is None:
        fs.stage4_projection.pre_bin_recal = CalibratorSpec(
            kind="logit_platt", a=0.0, b=1.12, z_center=0.0, logit_eps=1e-4, logit_cap=25.0, clip_lo=1e-6, clip_hi=1.0 - 1e-6
        )
    if fs.stage4_projection.pre_bin_recal_arm1 is None:
        fs.stage4_projection.pre_bin_recal_arm1 = CalibratorSpec(
            kind="logit_platt", a=0.0, b=0.78, z_center=0.0, logit_eps=1e-4, logit_cap=25.0, clip_lo=1e-6, clip_hi=1.0 - 1e-6
        )
    pred_orig = est_r11.predict(st_bin.X_manual_q)
    zp_r11 = tmp_path / "r11_arm1.zip"
    dp_r11 = tmp_path / "r11_arm1_dir"
    est_r11.save(zp_r11)
    est_r11.save(dp_r11, as_directory=True)
    dig_r11 = compute_saved_state_digest(zp_r11)
    assert compute_saved_state_digest(dp_r11) == dig_r11
    rel_r11 = build_release_manifest(zp_r11)
    for src_p in (zp_r11, dp_r11):
        ld = UnifiedCausalPipelineV35.load_trusted(src_p, expected_digest=dig_r11, expected_release_manifest=rel_r11)
        pr = ld.predict(st_bin.X_manual_q)
        assert np.array_equal(pr.mu0, pred_orig.mu0)
        assert np.array_equal(pr.mu1, pred_orig.mu1)
        assert np.array_equal(pr.cate, pred_orig.cate)

    # 3. pre_bin_recal_arm1 with pre_bin_recal=None -> REJECTED everywhere!
    m_r11, npz_r11, lgb_r11 = _read_zip_parts(zp_r11)
    assert m_r11["state"]["stage4_projection"]["pre_bin_recal_arm1"] is not None
    m_no_arm0 = json.loads(json.dumps(m_r11))
    m_no_arm0["state"]["stage4_projection"]["pre_bin_recal"] = None
    _assert_rejected_everywhere(
        _repack(tmp_path, m_no_arm0, npz_r11, lgb_r11, name="r11_no_arm0.zip"),
        UnifiedCausalPipelineV35,
        "requires non-null pre_bin_recal",
    )

    # 3b. AUD11-M2-P2-01: explicit null pre_bin_recal_arm1 & non-logit_platt kind -> REJECTED!
    m_null_arm1 = json.loads(json.dumps(m_r11))
    m_null_arm1["state"]["stage4_projection"]["pre_bin_recal_arm1"] = None
    _assert_rejected_everywhere(
        _repack(tmp_path, m_null_arm1, npz_r11, lgb_r11, name="r11_null_arm1.zip"),
        UnifiedCausalPipelineV35,
        "must be a JSON object when present",
    )
    _assert_rejected_everywhere(
        _repack(tmp_path, m_null_arm1, npz_r11, lgb_r11, name="r11_null_arm1_dir", as_dir=True),
        UnifiedCausalPipelineV35,
        "must be a JSON object when present",
    )
    m_bad_kind = json.loads(json.dumps(m_r11))
    m_bad_kind["state"]["stage4_projection"]["pre_bin_recal_arm1"]["kind"] = "affine"
    _assert_rejected_everywhere(
        _repack(tmp_path, m_bad_kind, npz_r11, lgb_r11, name="r11_bad_kind_arm1.zip"),
        UnifiedCausalPipelineV35,
        "requires kind='logit_platt'",
    )

    # 4. Coordinated slope tamper on pre_bin_recal_arm1 -> CAUGHT by external digest & release manifest!
    m_tamper = json.loads(json.dumps(m_r11))
    m_tamper["state"]["stage4_projection"]["pre_bin_recal_arm1"]["b"] = (
        float(m_tamper["state"]["stage4_projection"]["pre_bin_recal_arm1"]["b"]) + 0.25
    )
    zp_tamper = _repack(tmp_path, m_tamper, npz_r11, lgb_r11, name="r11_tamper_arm1.zip")
    with pytest.raises(ValueError, match="archive digest mismatch"):
        UnifiedCausalPipelineV35.load_trusted(zp_tamper, expected_digest=dig_r11)
    with pytest.raises(ValueError, match="archive digest mismatch"):
        UnifiedCausalPipelineV35.load_trusted(zp_tamper, expected_release_manifest=rel_r11)

    # 5. Round 11 S2 binary (selected_alpha == 0.0) & continuous archives REJECT pre_bin_recal_arm1!
    est_s2 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1, oof_select_z_margin=10.0
    ).fit(st_bin, seed=7)
    zp_s2 = tmp_path / "r11_s2.zip"
    est_s2.save(zp_s2)
    m_s2, npz_s2, lgb_s2 = _read_zip_parts(zp_s2)
    assert float(m_s2["state"]["selected_alpha"]) == 0.0
    m_s2["state"]["stage4_projection"]["pre_bin_recal"] = dict(cal_dummy)
    m_s2["state"]["stage4_projection"]["pre_bin_recal_arm1"] = dict(cal_dummy)
    _assert_rejected_everywhere(
        _repack(tmp_path, m_s2, npz_s2, lgb_s2, name="r11_s2_inj_arm1.zip"),
        UnifiedCausalPipelineV35,
        "Unexpected key",
    )

    est_cont = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_cont, seed=7)
    zp_cont = tmp_path / "r11_cont.zip"
    est_cont.save(zp_cont)
    m_c, npz_c, lgb_c = _read_zip_parts(zp_cont)
    m_c["state"]["stage4_projection"]["pre_bin_recal"] = dict(cal_dummy)
    m_c["state"]["stage4_projection"]["pre_bin_recal_arm1"] = dict(cal_dummy)
    _assert_rejected_everywhere(
        _repack(tmp_path, m_c, npz_c, lgb_c, name="r11_cont_inj_arm1.zip"),
        UnifiedCausalPipelineV35,
        "Unexpected key",
    )


def test_aud11_m2_p1_01_num_km_spec_strict_schema_and_cross_config_guards(tmp_path: Path) -> None:
    """AUD11-M2-P1-01: _dec_num_km enforces exact allowlist, strict bool, and cross-config use_r11_hier_numkm."""
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    rng = np.random.default_rng(613)
    n, nq, d = 96, 8, 4
    X = rng.normal(0.0, 1.0, size=(n + nq, d))
    A = rng.binomial(1, 0.5, size=n + nq).astype(np.int8)
    crp = np.exp(rng.normal(2.0, 0.5, size=n + nq))
    Y = rng.binomial(1, expit(0.6 * X[:, 0] + 0.3 * np.log(crp) + 0.4 * A)).astype(np.float64)
    hists_all = [
        PatientHistory(notes=(PatientNote(-5.0, "progress", f"Lab summary: CRP {float(crp[i]):.1f} mg/L today."),))
        for i in range(n + nq)
    ]
    st_mm = FactualStudy(
        study_id="r11_p1_01_num_km",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A[:n],
        Y_ctx=Y[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
        histories_ctx=hists_all[:n],
        histories_q=hists_all[n:],
    )

    est_r10 = UnifiedCausalPipelineV35.round10_unified(
        n_folds=2, cf_trees=15, use_neural_text=False, use_neural_numeric=True, n_fold_jobs=1
    ).fit(st_mm, seed=3)
    zp_r10 = tmp_path / "numkm_r10.zip"
    est_r10.save(zp_r10)
    m_r10, npz_r10, lgb_r10 = _read_zip_parts(zp_r10)
    assert isinstance(m_r10["state"]["folds"][0]["num_km_spec"], dict)
    assert "r11_hier_dual_stats" not in m_r10["state"]["folds"][0]["num_km_spec"]

    # P5C2: injecting r11_hier_dual_stats=True into round10_unified archive -> REJECTED in zip & dir!
    m_p5c2 = json.loads(json.dumps(m_r10))
    m_p5c2["state"]["folds"][0]["num_km_spec"]["r11_hier_dual_stats"] = True
    for as_dir, nm in ((False, "p5c2.zip"), (True, "p5c2_dir")):
        _assert_rejected_everywhere(
            _repack(tmp_path, m_p5c2, npz_r10, lgb_r10, name=nm, as_dir=as_dir),
            UnifiedCausalPipelineV35,
            "Unexpected key",
        )

    # P5C3: injecting arbitrary extra key into num_km_spec -> REJECTED in zip & dir!
    m_p5c3 = json.loads(json.dumps(m_r10))
    m_p5c3["state"]["folds"][0]["num_km_spec"]["evil_injected_key"] = 123
    for as_dir, nm in ((False, "p5c3.zip"), (True, "p5c3_dir")):
        _assert_rejected_everywhere(
            _repack(tmp_path, m_p5c3, npz_r10, lgb_r10, name=nm, as_dir=as_dir),
            UnifiedCausalPipelineV35,
            "Unexpected key",
        )

    # Round 11 archive with use_r11_hier_numkm=True: valid round-trip passes; string/False/extra rejected!
    est_r11 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=2, cf_trees=15, use_neural_text=False, use_neural_numeric=True, n_fold_jobs=1
    ).fit(st_mm, seed=3)
    zp_r11 = tmp_path / "numkm_r11.zip"
    est_r11.save(zp_r11)
    dig_r11 = compute_saved_state_digest(zp_r11)
    pr_r11 = est_r11.predict(st_mm.X_manual_q, histories=st_mm.histories_q)
    pr_ld = UnifiedCausalPipelineV35.load_trusted(zp_r11, expected_digest=dig_r11).predict(
        st_mm.X_manual_q, histories=st_mm.histories_q
    )
    assert np.array_equal(pr_r11.mu0, pr_ld.mu0) and np.array_equal(pr_r11.mu1, pr_ld.mu1)

    m_r11, npz_r11, lgb_r11 = _read_zip_parts(zp_r11)
    # P5C1: non-bool string "yes" for r11_hier_dual_stats -> REJECTED in zip & dir!
    m_p5c1 = json.loads(json.dumps(m_r11))
    m_p5c1["state"]["folds"][0]["num_km_spec"]["r11_hier_dual_stats"] = "yes"
    for as_dir, nm in ((False, "p5c1.zip"), (True, "p5c1_dir")):
        _assert_rejected_everywhere(
            _repack(tmp_path, m_p5c1, npz_r11, lgb_r11, name=nm, as_dir=as_dir),
            UnifiedCausalPipelineV35,
            "must be a boolean",
        )

    # Explicit r11_hier_dual_stats=False (must be omitted when False) -> REJECTED!
    m_false = json.loads(json.dumps(m_r11))
    m_false["state"]["folds"][0]["num_km_spec"]["r11_hier_dual_stats"] = False
    _assert_rejected_everywhere(
        _repack(tmp_path, m_false, npz_r11, lgb_r11, name="p5c1_false.zip"),
        UnifiedCausalPipelineV35,
        "must be True when present",
    )

    # P5C3 on round11 archive too!
    m_r11_extra = json.loads(json.dumps(m_r11))
    m_r11_extra["state"]["folds"][0]["num_km_spec"]["evil_injected_key"] = 123
    _assert_rejected_everywhere(
        _repack(tmp_path, m_r11_extra, npz_r11, lgb_r11, name="p5c3_r11.zip"),
        UnifiedCausalPipelineV35,
        "Unexpected key",
    )


def test_astra11_m2_p1_01_rmst_low_horizon_risk_set_roundtrip_and_contradiction_guards(
    tmp_path: Path,
) -> None:
    """ASTRA11-M2-P1-01: RMST archives with low horizon risk set (<10) but >=5 events round-trip cleanly across all presets."""
    import runpy

    mk = runpy.run_path(str(Path(__file__).resolve().parent / "test_r11_track_c_calibration.py"))[
        "_make_three_endpoint_studies"
    ]
    st_rmst = mk(seed=941, n=108, nq=9, d=5)[2]

    presets = {
        "round11": lambda: UnifiedCausalPipelineV35.round11_unified(
            n_folds=3, n_fold_jobs=1, cf_trees=20, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
        ),
        "round10": lambda: UnifiedCausalPipelineV35.round10_unified(
            n_folds=3, n_fold_jobs=1, cf_trees=20, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
        ),
        "default": lambda: UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, cf_trees=20, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
        ),
        "round9": lambda: UnifiedCausalPipelineV35.round9_unified(
            n_folds=3, n_fold_jobs=1, cf_trees=20, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
        ),
        "v35_base": lambda: UnifiedCausalPipelineV35.v35_base(
            n_folds=3, n_fold_jobs=1, cf_trees=20, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
        ),
    }
    zp_r11_ref: Path | None = None
    for pname, ctor in presets.items():
        model = ctor().fit(st_rmst, seed=11)
        p_orig = model.predict(st_rmst.X_manual_q)
        if pname != "v35_base":
            ate_w = p_orig.extra["feasibility"]["ate_warnings"]
            assert "low_horizon_risk_set_warning" in ate_w
            assert "sparse_outcome_warning" not in ate_w
            assert p_orig.extra["sparse_outcome_warning"] is False
        for as_dir, ext in ((False, ".zip"), (True, "_dir")):
            ap = tmp_path / f"p1_01_{pname}{ext}"
            model.save(ap, as_directory=as_dir)
            if pname == "round11" and not as_dir:
                zp_r11_ref = ap
            dig = compute_saved_state_digest(ap)
            man = build_release_manifest(ap)
            verify_release_manifest(ap, man)
            m_ld = UnifiedCausalPipelineV35.load_trusted(ap, expected_digest=dig)
            p_ld = m_ld.predict(st_rmst.X_manual_q)
            assert np.array_equal(p_orig.mu0, p_ld.mu0)
            assert np.array_equal(p_orig.mu1, p_ld.mu1)

    # Genuine archive contradictions MUST still be rejected fail-closed in both .zip and directory formats!
    assert zp_r11_ref is not None
    m_base, npz_b, lgb_b = _read_zip_parts(zp_r11_ref)

    # 1. Injecting sparse_outcome_warning into feasibility.ate_warnings while base_extra_template is False -> REJECTED
    m_c1 = json.loads(json.dumps(m_base))
    m_c1["state"]["base_extra_template"]["feasibility"]["ate_warnings"].append("sparse_outcome_warning")
    for as_dir, nm in ((False, "p1_01_c1.zip"), (True, "p1_01_c1_dir")):
        _assert_rejected_everywhere(
            _repack(tmp_path, m_c1, npz_b, lgb_b, name=nm, as_dir=as_dir),
            UnifiedCausalPipelineV35,
            "contradicts",
        )

    # 2. Removing low_horizon_risk_set_warning from feasibility.ate_warnings while warnings retains it -> REJECTED
    m_c2 = json.loads(json.dumps(m_base))
    m_c2["state"]["base_extra_template"]["feasibility"]["ate_warnings"] = []
    for as_dir, nm in ((False, "p1_01_c2.zip"), (True, "p1_01_c2_dir")):
        _assert_rejected_everywhere(
            _repack(tmp_path, m_c2, npz_b, lgb_b, name=nm, as_dir=as_dir),
            UnifiedCausalPipelineV35,
            "low_horizon_risk_set_warning",
        )

    # 3. Sparse-event RMST (<5 pre-horizon events, >=5 resolved): both warnings present & round-trip passes,
    #    and stripping sparse_rmst_events_warning or injecting RMST warning into binary archive is REJECTED!
    rng_sp = np.random.default_rng(771)
    n_sp, nq_sp, d_sp = 100, 8, 4
    X_sp = rng_sp.normal(size=(n_sp + nq_sp, d_sp))
    A_sp = (np.arange(n_sp + nq_sp) % 2).astype(np.int8)
    T_sp = np.full(n_sp, 10.0, dtype=np.float64)
    Ev_sp = np.zeros(n_sp, dtype=np.int8)
    T_sp[[0, 2, 4, 1, 3, 5]] = [2.0, 4.0, 6.0, 3.0, 5.0, 7.0]
    Ev_sp[[0, 2, 4, 1, 3, 5]] = 1
    st_sp = FactualStudy(
        study_id="p1_01_sparse_rmst",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_sp[:n_sp],
        Y_ctx=T_sp,
        event_time_ctx=T_sp,
        event_indicator_ctx=Ev_sp,
        rmst_horizon=10.0,
        n_q=nq_sp,
        X_manual_ctx=X_sp[:n_sp],
        X_manual_q=X_sp[n_sp:],
    )
    m_sp = presets["round11"]().fit(st_sp, seed=11)
    zp_sp = tmp_path / "p1_01_sparse.zip"
    m_sp.save(zp_sp)
    dig_sp = compute_saved_state_digest(zp_sp)
    p_sp = UnifiedCausalPipelineV35.load_trusted(zp_sp, expected_digest=dig_sp).predict(st_sp.X_manual_q)
    assert p_sp.extra["sparse_outcome_warning"] is True
    assert "sparse_outcome_warning" in p_sp.extra["feasibility"]["ate_warnings"]
    assert "sparse_rmst_events_warning" in p_sp.extra["feasibility"]["ate_warnings"]

    m_sp_d, npz_sp, lgb_sp = _read_zip_parts(zp_sp)
    m_sp_bad = json.loads(json.dumps(m_sp_d))
    m_sp_bad["state"]["base_extra_template"]["feasibility"]["ate_warnings"] = ["sparse_outcome_warning"]
    _assert_rejected_everywhere(
        _repack(tmp_path, m_sp_bad, npz_sp, lgb_sp, name="p1_01_sp_bad.zip"),
        UnifiedCausalPipelineV35,
        "sparse_rmst_events_warning",
    )

    # 4. Injecting sparse_rmst_events_warning while base_extra_template.sparse_outcome_warning=False -> REJECTED
    m_c4 = json.loads(json.dumps(m_base))
    m_c4["state"]["base_extra_template"]["feasibility"]["ate_warnings"].append("sparse_rmst_events_warning")
    m_c4["state"]["base_extra_template"]["warnings"].append("sparse_rmst_events_warning")
    _assert_rejected_everywhere(
        _repack(tmp_path, m_c4, npz_b, lgb_b, name="p1_01_c4.zip"),
        UnifiedCausalPipelineV35,
        "sparse_rmst_events_warning=True contradicts",
    )


def test_astra11_m2_p1_02_and_p1_03_directory_rollback_backup_and_dangling_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M2-P1-02 & P1-03: Dual rename failure retains recoverable backup; dangling target symlinks rejected."""
    st_bin, _ = _make_open_hte_studies(seed=523, n=120, nq=8, d=4)
    est1 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=2, cf_trees=15, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=1)
    est2 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=2, cf_trees=15, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_bin, seed=2)

    # P1-03: Dangling symlink target MUST be rejected before resolution in both dir and zip modes!
    absent_dest = tmp_path / "absent_symlink_dest"
    dangling_link = tmp_path / "dangling_target"
    dangling_link.symlink_to(absent_dest, target_is_directory=True)
    for as_dir in (True, False):
        with pytest.raises(ValueError, match="symlink"):
            est1.save(dangling_link, as_directory=as_dir)
    assert dangling_link.is_symlink()
    assert not absent_dest.exists()

    # Non-dangling symlink to existing directory MUST also be rejected!
    real_dir = tmp_path / "existing_real_dir"
    real_dir.mkdir()
    live_link = tmp_path / "live_dir_link"
    live_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        est1.save(live_link, as_directory=True)
    assert not (real_dir / "manifest.json").exists()

    # P1-02: Dual os.rename failure (calls 2 & 3 both fail) preserves backup intact and reports its path!
    dp = tmp_path / "atomic_dir"
    est2.save(dp, as_directory=True)
    dig2 = compute_saved_state_digest(dp)
    pred2 = est2.predict(st_bin.X_manual_q)

    real_rename = os.rename
    calls = {"n": 0}

    def _fail_rename_2_and_3(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        calls["n"] += 1
        if calls["n"] in (2, 3):
            raise OSError(f"simulated dual rename failure #{calls['n']}")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", _fail_rename_2_and_3)
    with pytest.raises(OSError, match="previous valid archive preserved at") as exc_info:
        est1.save(dp, as_directory=True)
    monkeypatch.undo()

    msg = str(exc_info.value)
    backup_dir = Path(msg.split("previous valid archive preserved at ")[1].strip())
    assert backup_dir.is_dir()
    assert compute_saved_state_digest(backup_dir) == dig2
    pred_rec = UnifiedCausalPipelineV35.load_trusted(backup_dir, expected_digest=dig2).predict(st_bin.X_manual_q)
    assert np.array_equal(pred2.mu0, pred_rec.mu0)
    assert np.array_equal(pred2.mu1, pred_rec.mu1)


def test_astra11_m2_p1_04_strict_num_km_and_adjacent_decoder_coercions(tmp_path: Path) -> None:
    """ASTRA11-M2-P1-04: Reject quoted nonfinite floats, bools, and out-of-domain values in NumKM & fold decoders."""
    from oci.swarm_pipeline.fitted_predict import FittedNumKMSpec, FoldScalerSpec
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    # Direct FittedNumKMSpec defense-in-depth guard
    dummy_sc = FoldScalerSpec(
        n_in=0,
        clip_value=6.0,
        medians=np.zeros(0),
        loc1=np.zeros(0),
        scale1=np.ones(0),
        loc2=np.zeros(0),
        scale2=np.ones(0),
        keep_mask=np.zeros(0, dtype=bool),
    )
    for bad_thr in (float("nan"), float("inf"), -1.5, 1.5, True, "NaN"):  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eff_sim_threshold"):
            FittedNumKMSpec(
                active=False,
                center_mu=None,
                embs=np.zeros((0, 1)),
                unit_families=[],
                slog_meds=np.zeros(0),
                slog_iqrs=np.ones(0),
                is_tight=[],
                priors=None,
                eff_sim_threshold=bad_thr,  # type: ignore[arg-type]
                use_vmf_bipartite=False,
                use_copy_forward_dedup=False,
                use_wide_unit_scale=False,
                use_r10_tight_scale=False,
                cand_clusters=[],
                kept_multi=[],
                kept_bounds=[],
                kept_pos_log_bounds=[],
                val_scaler=dummy_sc,
                cad_scaler=dummy_sc,
            )

    rng = np.random.default_rng(613)
    n, nq, d = 96, 8, 4
    X = rng.normal(0.0, 1.0, size=(n + nq, d))
    A = rng.binomial(1, 0.5, size=n + nq).astype(np.int8)
    crp = np.exp(rng.normal(2.0, 0.5, size=n + nq))
    Y = rng.binomial(1, expit(0.6 * X[:, 0] + 0.3 * np.log(crp) + 0.4 * A)).astype(np.float64)
    hists = [
        PatientHistory(notes=(PatientNote(-5.0, "progress", f"Lab summary: CRP {float(crp[i]):.1f} mg/L today."),))
        for i in range(n + nq)
    ]
    st_mm = FactualStudy(
        study_id="r11_p1_04_numkm",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A[:n],
        Y_ctx=Y[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
        histories_ctx=hists[:n],
        histories_q=hists[n:],
    )
    est = UnifiedCausalPipelineV35.round11_unified(
        n_folds=2, cf_trees=15, use_neural_text=False, use_neural_numeric=True, n_fold_jobs=1
    ).fit(st_mm, seed=3)
    zp = tmp_path / "p1_04_valid.zip"
    est.save(zp)
    m_base, npz_b, lgb_b = _read_zip_parts(zp)

    # Quoted nonfinite, bool, and out-of-domain eff_sim_threshold -> REJECTED across zip & dir!
    for idx_v, bad_val in enumerate(("NaN", "1e999", "-Infinity", True, 1.5, -1.5)):
        mb = json.loads(json.dumps(m_base))
        mb["state"]["folds"][0]["num_km_spec"]["eff_sim_threshold"] = bad_val
        for as_dir, nm in ((False, f"p1_04_thr_{idx_v}.zip"), (True, f"p1_04_thr_{idx_v}_dir")):
            _assert_rejected_everywhere(
                _repack(tmp_path, mb, npz_b, lgb_b, name=nm, as_dir=as_dir),
                UnifiedCausalPipelineV35,
                "eff_sim_threshold",
            )

    # Adjacent elementwise coercions in num_km_spec & fold decoder -> REJECTED!
    nk0 = m_base["state"]["folds"][0]["num_km_spec"]
    if nk0["is_tight"]:
        mb_b = json.loads(json.dumps(m_base))
        mb_b["state"]["folds"][0]["num_km_spec"]["is_tight"][0] = "yes"
        _assert_rejected_everywhere(
            _repack(tmp_path, mb_b, npz_b, lgb_b, name="p1_04_tight_str.zip"),
            UnifiedCausalPipelineV35,
            "must be a boolean",
        )
    if nk0["kept_bounds"]:
        mb_kb = json.loads(json.dumps(m_base))
        mb_kb["state"]["folds"][0]["num_km_spec"]["kept_bounds"][0][0] = "NaN"
        _assert_rejected_everywhere(
            _repack(tmp_path, mb_kb, npz_b, lgb_b, name="p1_04_kb_nan.zip"),
            UnifiedCausalPipelineV35,
            "must be a finite number",
        )
    for field_nm, bad_fv, pat in (
        ("eta_clip_k", "1e999", "eta_clip_k"),
        ("y_loc_k", "NaN", "y_loc_k"),
        ("is_binary", "true", "must be a boolean"),
    ):
        mb_f = json.loads(json.dumps(m_base))
        mb_f["state"]["folds"][0][field_nm] = bad_fv
        _assert_rejected_everywhere(
            _repack(tmp_path, mb_f, npz_b, lgb_b, name=f"p1_04_fold_{field_nm}.zip"),
            UnifiedCausalPipelineV35,
            pat,
        )


def test_hg11_m2_c2_p0_01_nullable_oof_tree_rule_sel_cols_and_otsu_thrs(tmp_path: Path) -> None:
    """HG11-M2-C2-P0-01: OOFPosTreeRuleSpec.sel_cols/otsu_thrs allow valid null entries while rejecting invalid types."""
    rng = np.random.default_rng(77)
    n, nq, d = 180, 12, 4
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 0] = (rng.uniform(size=n) < 0.35).astype(np.float64)
    Xq = rng.normal(0.0, 1.0, size=(nq, d))
    Xq[:, 0] = np.array([1.0, 0.0] * (nq // 2), dtype=np.float64)
    A = np.where(X[:, 0] == 1.0, 1, rng.binomial(1, 0.5, size=n)).astype(np.int8)
    Y = rng.binomial(1, 0.4 + 0.2 * A, size=n).astype(np.float64)
    st_pos = FactualStudy(
        study_id="hg11_pos_null_tree_rules",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
    )
    for preset_nm, ctor in (
        (
            "r10",
            lambda: UnifiedCausalPipelineV35.round10_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
            ),
        ),
        (
            "r11",
            lambda: UnifiedCausalPipelineV35.round11_unified(
                n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
            ),
        ),
    ):
        est = ctor().fit(st_pos, seed=5)
        p_orig = est.predict(st_pos.X_manual_q)
        assert p_orig.extra["abstained"] is True
        assert p_orig.extra["abstention_reason"] == "treatment_positivity_violation"
        zp = tmp_path / f"hg11_{preset_nm}.zip"
        est.save(zp)
        dig = compute_saved_state_digest(zp)
        m_ld = UnifiedCausalPipelineV35.load_trusted(zp, expected_digest=dig)
        p_ld = m_ld.predict(st_pos.X_manual_q)
        assert p_orig.extra["abstained"] is p_ld.extra["abstained"]
        assert np.array_equal(p_orig.propensity_q, p_ld.propensity_q)

        if preset_nm == "r11":
            m_d, npz_b, lgb_b = _read_zip_parts(zp)
            rules = m_d["state"]["positivity_spec"]["oof_tree_rules"]
            assert len(rules) >= 1
            assert any(sc is None for r in rules for sc in r["sel_cols"])
            assert any(ot is None for r in rules for ot in r["otsu_thrs"])
            # Valid null entries accepted in directory format too
            dp = tmp_path / "hg11_r11_dir"
            est.save(dp, as_directory=True)
            assert compute_saved_state_digest(dp) == dig
            # Invalid non-null types in sel_cols and otsu_thrs MUST fail closed!
            for field_k in ("sel_cols", "otsu_thrs"):
                r_idx, null_idx = next(
                    (ri, ci) for ri, r in enumerate(rules) for ci, v in enumerate(r[field_k]) if v is None
                )
                for idx_b, bad_v in enumerate((123, True, "")):
                    mb = json.loads(json.dumps(m_d))
                    mb["state"]["positivity_spec"]["oof_tree_rules"][r_idx][field_k][null_idx] = bad_v
                    for as_dir, nm in (
                        (False, f"hg11_bad_{field_k}_{idx_b}.zip"),
                        (True, f"hg11_bad_{field_k}_{idx_b}_dir"),
                    ):
                        _assert_rejected_everywhere(
                            _repack(tmp_path, mb, npz_b, lgb_b, name=nm, as_dir=as_dir),
                            UnifiedCausalPipelineV35,
                            field_k,
                        )


def test_astra11_m2_c2_p1_01_oof_pos_tree_rule_structural_validation(tmp_path: Path) -> None:
    """ASTRA11-M2-C2-P1-01: Reject all malformed OOFPosTreeRuleSpec archives pre-load/pre-manifest."""
    rng = np.random.default_rng(77)
    n, nq, d = 180, 12, 4
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 0] = (rng.uniform(size=n) < 0.35).astype(np.float64)
    Xq = rng.normal(0.0, 1.0, size=(nq, d))
    Xq[:, 0] = np.array([1.0, 0.0] * (nq // 2), dtype=np.float64)
    A = np.where(X[:, 0] == 1.0, 1, rng.binomial(1, 0.5, size=n)).astype(np.int8)
    Y = rng.binomial(1, 0.4 + 0.2 * A, size=n).astype(np.float64)
    st_pos = FactualStudy(
        study_id="astra11_c2_p1_01_pos_rules",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
    )
    est = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, cf_trees=20, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_pos, seed=5)
    p_orig = est.predict(st_pos.X_manual_q)
    zp = tmp_path / "p1_01_valid.zip"
    dp = tmp_path / "p1_01_valid_dir"
    est.save(zp)
    est.save(dp, as_directory=True)
    orig_dig = compute_saved_state_digest(zp)
    orig_rel_m = build_release_manifest(zp)
    assert verify_release_manifest(zp, orig_rel_m) == orig_dig
    assert verify_release_manifest(dp, orig_rel_m) == orig_dig
    p_dir = UnifiedCausalPipelineV35.load_trusted(dp, expected_digest=orig_dig).predict(st_pos.X_manual_q)
    assert np.array_equal(p_orig.propensity_q, p_dir.propensity_q)

    m_base, npz_b, lgb_b = _read_zip_parts(zp)
    rules = m_base["state"]["positivity_spec"]["oof_tree_rules"]
    assert len(rules) >= 1
    r_sc, i_sc = next((ri, ci) for ri, r in enumerate(rules) for ci, v in enumerate(r["sel_cols"]) if v is None)
    r_ot, i_ot = next((ri, ci) for ri, r in enumerate(rules) for ci, v in enumerate(r["otsu_thrs"]) if v is None)

    def _load_npz_dict(raw_b: bytes) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(raw_b), allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    def _dump_npz_dict(arr_map: dict[str, np.ndarray]) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, **arr_map)
        return buf.getvalue()

    arr_map_base = _load_npz_dict(npz_b)
    # Pick existing incompatible array references directly from the valid archive (Astra's exact mutation 5 & 6)
    incompat_float_key = next(
        k for k, a in arr_map_base.items()
        if a.ndim == 1 and np.issubdtype(a.dtype, np.floating) and a.size >= 1
    )
    incompat_thr_key = next(
        k for k, a in arr_map_base.items()
        if (a.dtype == np.bool_) or (a.ndim != 1) or (a.size != d)
    )

    def _assert_all_apis_reject(bad_p: Path, pat: str) -> None:
        _assert_rejected_everywhere(bad_p, UnifiedCausalPipelineV35, pat)
        with pytest.raises(ValueError, match=pat):
            build_release_manifest(bad_p)
        with pytest.raises(ValueError):
            UnifiedCausalPipelineV35.load_trusted(bad_p, expected_digest=orig_dig)
        with pytest.raises(ValueError):
            verify_release_manifest(bad_p, orig_rel_m)

    # All 12 exact malformed ZIP + dir archives from Astra Audit #2 Cycle 2 §2:
    # 1-4: Unequal parallel list lengths (remove/append null sel_cols and otsu_thrs)
    mut_specs: list[tuple[str, str, dict, bytes]] = []

    mb1 = json.loads(json.dumps(m_base))
    mb1["state"]["positivity_spec"]["oof_tree_rules"][r_sc]["sel_cols"].pop(i_sc)
    mut_specs.append(("rm_null_sel", "equal lengths", mb1, npz_b))

    mb2 = json.loads(json.dumps(m_base))
    mb2["state"]["positivity_spec"]["oof_tree_rules"][r_sc]["sel_cols"].append(None)
    mut_specs.append(("add_null_sel", "equal lengths", mb2, npz_b))

    mb3 = json.loads(json.dumps(m_base))
    mb3["state"]["positivity_spec"]["oof_tree_rules"][r_ot]["otsu_thrs"].pop(i_ot)
    mut_specs.append(("rm_null_otsu", "equal lengths", mb3, npz_b))

    mb4 = json.loads(json.dumps(m_base))
    mb4["state"]["positivity_spec"]["oof_tree_rules"][r_ot]["otsu_thrs"].append(None)
    mut_specs.append(("add_null_otsu", "equal lengths", mb4, npz_b))

    # 5-6: Incompatible existing array references substituted for null sel_cols / otsu_thrs
    mb5 = json.loads(json.dumps(m_base))
    mb5["state"]["positivity_spec"]["oof_tree_rules"][r_sc]["sel_cols"][i_sc] = incompat_float_key
    mut_specs.append(("bad_ref_sel", "sel_cols", mb5, npz_b))

    mb6 = json.loads(json.dumps(m_base))
    mb6["state"]["positivity_spec"]["oof_tree_rules"][r_ot]["otsu_thrs"][i_ot] = incompat_thr_key
    mut_specs.append(("bad_ref_otsu", "otsu_thrs", mb6, npz_b))

    # Additional structural attacks covering every required bullet:
    # 7: Non-boolean / wrong-length keep_pos_mask (padded with False so n_kept==d still matches otsu_thrs!)
    mb7 = json.loads(json.dumps(m_base))
    am7 = dict(arr_map_base)
    kpm_key = mb7["state"]["positivity_spec"]["oof_tree_rules"][0]["keep_pos_mask"]
    am7[kpm_key] = np.array([True] * d + [False, False], dtype=np.bool_)
    mut_specs.append(("bad_kpm_len", "keep_pos_mask", mb7, _dump_npz_dict(am7)))

    mb7b = json.loads(json.dumps(m_base))
    am7b = dict(arr_map_base)
    am7b[kpm_key] = np.ones(d, dtype=np.int64)
    mut_specs.append(("bad_kpm_dtype", "keep_pos_mask", mb7b, _dump_npz_dict(am7b)))

    # 8: Out-of-bounds integer sel_cols & wrong-length bool sel_cols
    next_k = f"a{len(arr_map_base):06d}"
    mb8 = json.loads(json.dumps(m_base))
    am8 = dict(arr_map_base)
    am8[next_k] = np.array([0, d + 5], dtype=np.int64)
    mb8["state"]["positivity_spec"]["oof_tree_rules"][r_sc]["sel_cols"][i_sc] = next_k
    mut_specs.append(("oob_int_sel", "out of bounds", mb8, _dump_npz_dict(am8)))

    mb8b = json.loads(json.dumps(m_base))
    am8b = dict(arr_map_base)
    am8b[next_k] = np.array([True, False], dtype=np.bool_)
    mb8b["state"]["positivity_spec"]["oof_tree_rules"][r_sc]["sel_cols"][i_sc] = next_k
    mut_specs.append(("wrong_len_bool_sel", "boolean mask length", mb8b, _dump_npz_dict(am8b)))

    # 9: Non-finite otsu_thrs of matching width
    mb9 = json.loads(json.dumps(m_base))
    am9 = dict(arr_map_base)
    am9[next_k] = np.array([0.0, float("nan"), 0.0, 0.0], dtype=np.float64)
    mb9["state"]["positivity_spec"]["oof_tree_rules"][r_ot]["otsu_thrs"][i_ot] = next_k
    mut_specs.append(("nan_otsu", "finite", mb9, _dump_npz_dict(am9)))

    # 10: Tree split feature index out of bounds
    mb10 = json.loads(json.dumps(m_base))
    am10 = dict(arr_map_base)
    f0 = mb10["state"]["positivity_spec"]["oof_tree_rules"][0]["forests"][0]
    ft_arr = am10[f0["feature"]].copy()
    cl_arr = am10[f0["children_left"]].copy()
    int_nodes = np.flatnonzero(cl_arr >= 0)
    assert int_nodes.size >= 1
    ft_arr[int_nodes[0]] = d + 10
    am10[f0["feature"]] = ft_arr
    mut_specs.append(("oob_tree_feat", "split feature", mb10, _dump_npz_dict(am10)))

    # 11: target_lids referencing an internal (non-leaf) node and out-of-bounds node
    mb11 = json.loads(json.dumps(m_base))
    mb11["state"]["positivity_spec"]["oof_tree_rules"][0]["target_lids"][0] = [int(int_nodes[0])]
    mut_specs.append(("nonleaf_tid", "leaf node", mb11, npz_b))

    mb11b = json.loads(json.dumps(m_base))
    mb11b["state"]["positivity_spec"]["oof_tree_rules"][0]["target_lids"][0] = [int(cl_arr.size + 3)]
    mut_specs.append(("oob_tid", "out of bounds", mb11b, npz_b))

    # 12: Tree cycle in children_left & non-tree_forest predictor in forests
    mb12 = json.loads(json.dumps(m_base))
    am12 = dict(arr_map_base)
    cl_cyc = am12[f0["children_left"]].copy()
    cr_cyc = am12[f0["children_right"]].copy()
    child_u = int(cl_cyc[0])
    cl_cyc[child_u] = 0
    cr_cyc[child_u] = 0
    am12[f0["children_left"]] = cl_cyc
    am12[f0["children_right"]] = cr_cyc
    mut_specs.append(("tree_cycle", "cycle|split feature|leaf node", mb12, _dump_npz_dict(am12)))

    mb13 = json.loads(json.dumps(m_base))
    mb13["state"]["positivity_spec"]["oof_tree_rules"][0]["forests"][0] = {"kind": "const", "value": 0.5}
    mut_specs.append(("non_tree_forest", "tree_forest", mb13, npz_b))

    for nm_m, pat_m, mb_m, nb_m in mut_specs:
        for as_dir, sfx in ((False, ".zip"), (True, "_dir")):
            bad_p = _repack(tmp_path, mb_m, nb_m, lgb_b, name=f"p1_01_{nm_m}{sfx}", as_dir=as_dir)
            _assert_all_apis_reject(bad_p, pat_m)


# ---------------------------------------------------------------------------
# 5. Persistence Module Static Hygiene (Zero Pickle / Zero np.empty)
# ---------------------------------------------------------------------------


def test_persistence_module_hygiene_zero_pickle_zero_np_empty() -> None:
    p_path = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline" / "persistence.py"
    src = p_path.read_text(encoding="utf-8")
    assert "np.empty(" not in src
    tree = ast.parse(src, filename=str(p_path))
    banned_mods = {"pickle", "copyreg", "joblib", "dill", "inspect", "importlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                assert al.name.split(".")[0] not in banned_mods
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_mods
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"vars", "asdict", "eval", "exec"}
