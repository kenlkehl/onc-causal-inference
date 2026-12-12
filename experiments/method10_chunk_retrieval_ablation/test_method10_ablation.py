"""Protocol section 10 tests for the Method 10 chunk-retrieval ablation.

Run: .venv/bin/python -m pytest -q experiments/method10_chunk_retrieval_ablation
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluate as ev  # noqa: E402
import run_query_ablation as rq  # noqa: E402
from oci.inference.neural_cohort_witness import _torch_soft_activations  # noqa: E402
from oci.models import dina  # noqa: E402


def fake_patients(chunk_lists, y=None, t=None, a=None, nu=None):
    """Patients built directly from per-patient chunk matrices (no cohort files)."""
    p = rq.Patients.__new__(rq.Patients)
    owner = np.concatenate([np.full(len(c), i) for i, c in enumerate(chunk_lists)])
    H = np.vstack([c for c in chunk_lists if len(c)]).astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    width = max(len(c) for c in chunk_lists)
    index = np.zeros((len(chunk_lists), width), dtype=np.int64)
    mask = np.zeros((len(chunk_lists), width), dtype=bool)
    flat = 0
    for i, c in enumerate(chunk_lists):
        index[i, : len(c)] = np.arange(flat, flat + len(c))
        mask[i, : len(c)] = True
        flat += len(c)
    p.H, p.index, p.mask = torch.from_numpy(H), torch.from_numpy(index), torch.from_numpy(mask)
    p.has_chunks = torch.from_numpy(np.array([len(c) > 0 for c in chunk_lists]))
    p.owner, p.rows, p.chunk_ids = owner, np.arange(len(chunk_lists)) + 100, np.arange(len(owner)) + 5000
    if y is not None:
        p.y_np, p.t_np = np.asarray(y, float), np.asarray(t, float)
        p.dn = {"a": np.asarray(a, float), "nu": np.asarray(nu, float)}
        p.y, p.t, p.a, p.nu = (torch.tensor(v, dtype=torch.float32) for v in (p.y_np, p.t_np, a, nu))
    return p


def test_padded_chunks_never_win():  # (i)
    rng = np.random.default_rng(0)
    q = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(2, 8)), dtype=torch.float32), dim=1)
    strong = q[0].numpy()[None, :] * 10  # the padded slot of patient 1 points at this chunk
    p = fake_patients([np.vstack([strong, rng.normal(size=(3, 8))]), rng.normal(size=(1, 8))])
    for pooling, temperature in (("max", None), ("lme", 0.05)):
        z = p.pooled(q, pooling, temperature)
        own = (p.H[4:5] @ q.T)[0]
        assert torch.allclose(z[1], own, atol=1e-6)


def test_logmeanexp_approaches_max_and_matches_repo():  # (ii), (iii)
    rng = np.random.default_rng(1)
    chunks = [rng.normal(size=(n, 16)) for n in (3, 7, 1, 12)]
    p = fake_patients(chunks)
    q = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(3, 16)), dtype=torch.float32), dim=1)
    hard = p.pooled(q, "max", None)
    assert torch.allclose(p.pooled(q, "lme", 1e-4), hard, atol=1e-3)
    padded = p.H[p.index] * p.mask[:, :, None]
    for temperature in (0.02, 0.05, 0.10):
        assert torch.allclose(p.pooled(q, "lme", temperature),
                              _torch_soft_activations(padded, p.mask, q, temperature=temperature), atol=1e-6)
    # -T log J: identical chunks give the same score whatever the chunk count.
    same = [np.tile(rng.normal(size=(1, 16)), (n, 1)) for n in (1, 5, 40)]
    same = [same[0], np.tile(same[0], (5, 1)), np.tile(same[0], (40, 1))]
    z = fake_patients(same).pooled(q, "lme", 0.05)
    assert torch.allclose(z[0], z[1], atol=1e-5) and torch.allclose(z[0], z[2], atol=1e-5)


def synthetic_training(seed=2, n=120):
    rng = np.random.default_rng(seed)
    d = 16
    signal = rng.normal(size=d)
    chunks, mod = [], rng.random(n) < 0.4
    for i in range(n):
        c = rng.normal(size=(rng.integers(2, 6), d))
        if mod[i]:
            c[0] = signal + 0.1 * rng.normal(size=d)
        chunks.append(c)
    t = (rng.random(n) < 0.5).astype(float)
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.2 + 1.5 * t * mod)))).astype(float)
    dn = dina.nuisances(np.full(n, 0.5), np.full(n, y[t == 0].mean()), np.full(n, y[t == 1].mean()))
    return fake_patients(chunks, y, t, dn["a"], dn["nu"]), d


class Cfg(dict):
    __getattr__ = dict.__getitem__


CFG = Cfg(initial_pool_size=8, kmeans_iterations=5, kmeans_sample_chunks=500, temperature=0.05, epsilon=1e-6,
          n_prototypes=3, initialization_max_cosine=0.96, epochs=15, learning_rate=0.025, optimizer_beta1=0.9,
          optimizer_beta2=0.999, optimizer_epsilon=1e-8, optimizer_weight_decay=0.0, optimizer_amsgrad=False,
          optimizer_maximize=False, optimizer_foreach=False, optimizer_capturable=False,
          optimizer_differentiable=False, optimizer_fused=False, gradient_clip_norm=5.0, max_query_drift=0.35,
          query_diversity_weight=0.08, activation_diversity_weight=0.04, anchor_weight=0.15,
          min_activation_sd=0.01, activation_scale_weight=1.0)


def test_identical_starts_and_true_lasso_zeros():  # (iv), (viii)
    train, _ = synthetic_training()
    q0 = rq.initial_queries(train, CFG, seed=3)
    assert torch.equal(q0, rq.initial_queries(train, CFG, seed=3))
    fits = {arm: rq.fit_arm(train, q0, 0.3, arm, CFG, seed=3) for arm in ("max", "lme_0.05")}
    for fit in fits.values():
        assert torch.equal(fit["q0"], q0)
        # Method 10 renormalizes after clamping the drift, so it can exceed the cap by ~1%.
        assert np.all(fit["drift"] <= CFG.max_query_drift * 1.02)
    # A planted beta_k = 0 query never retrieves; selected lists keep the bank's query ids.
    heldout = fake_patients([np.eye(4)[:2], np.eye(4)[2:]])
    fit = {"arm": "max", "queries": np.eye(4)[[0, 2, 3]], "beta": np.array([0.0, 0.7, -0.2])}
    selected, everything = rq.arm_rankings(heldout, fit, outer_fold=1)
    assert set(selected["query_index"]) <= {1, 2} and set(everything["query_index"]) == {0, 1, 2}
    assert selected.loc[selected.chunk_id == 5002, "query_index"].item() == 1


def test_zero_active_run_yields_empty_list():  # (ix)
    heldout = fake_patients([np.eye(4)[:2], np.eye(4)[2:]])
    fit = {"arm": "lme_0.05", "queries": np.eye(4)[:3], "beta": np.zeros(3)}
    selected, everything = rq.arm_rankings(heldout, fit)
    assert selected.empty and len(everything) == 4
    labels = pd.DataFrame({"patient_row": [100, 100, 101, 101], "L_any": [1, 0, 1, 1], "L_pdl1": [1, 0, 1, 1]})
    empty = ev.empty_metrics(["pdl1"], labels)
    assert empty["P@50"] == 0 and empty["R@50"] == 0 and empty["modifier_coverage@50"] == 0
    # Paired values count the empty list as 0 hits in the point estimate and every bootstrap draw.
    pair = {"outer_fold": 1, "patients": [100, 101], "a": (np.zeros(0), np.zeros(0, dtype=int)),
            "b": (np.array([1.0, 1.0, 0.0]), np.array([100, 101, 101]))}
    assert ev.p_at_50(pair["b"][0]) - ev.p_at_50(pair["a"][0]) == pytest.approx(2 / 50)
    boot = ev.bootstrap_p50_difference([pair], draws=50, seed=0)
    assert np.all(np.isfinite(boot)) and np.all(boot >= 0)


def test_heldout_chunkless_patients_use_training_mean():
    train, d = synthetic_training()
    q0 = rq.initial_queries(train, CFG, seed=3)
    fit = rq.fit_arm(train, q0, 0.3, "max", CFG, seed=3)
    rng = np.random.default_rng(9)
    chunks = [rng.normal(size=(2, d)), np.zeros((0, d)), rng.normal(size=(3, d))]
    other = fake_patients(chunks, [1, 0, 1], [1, 1, 0], [0.5] * 3, [0.0] * 3)
    loss = rq.heldout_dina_loss(fit, other)
    x = ((other.pooled(fit["queries"], "max", None) - fit["center"]) / fit["scale"]).numpy()
    x[1] = 0.0
    expected = dina.loss(other.y_np, other.t_np, other.dn["a"], other.dn["nu"], fit["beta0"] + x @ fit["beta"]).mean()
    assert loss == pytest.approx(float(expected), abs=1e-6)


def test_evaluate_end_to_end(tmp_path):  # evaluation on synthetic frozen job outputs
    rng = np.random.default_rng(5)
    labels = pd.DataFrame({"chunk_id": np.arange(400), "chunk_text": "x", "L_pdl1": rng.random(400) < 0.3})
    labels["L_any"] = labels["L_pdl1"]
    labels_path = tmp_path / "labels.parquet"
    labels.to_parquet(labels_path)
    code = {"git_head": "x", "sha256": {}}
    for exp, arms in (("primary", ("max", "lme_0.05")), ("temperature", ("lme_0.02", "lme_0.10"))):
        out = tmp_path / f"results_{exp}"
        out.mkdir()
        for fold in (1, 2):
            for rep in (0, 1):
                chunks = np.arange(200 * (fold - 1), 200 * fold)
                tag = {"cohort": "c", "outer_fold": fold, "repeat": rep}
                frames, fits = [], []
                for arm, variant in [("init", "all")] + [(a, v) for a in arms for v in ("selected", "all")]:
                    if arm == "lme_0.10" and variant == "selected" and fold == 1:
                        continue  # zero-active run: no selected list
                    frames.append(pd.DataFrame({**tag, "arm": arm, "variant": variant, "patient_row": chunks // 4,
                                                "chunk_id": chunks, "query_index": 0,
                                                "cosine_score": rng.random(200)}))
                for arm in arms:
                    zero = arm == "lme_0.10" and fold == 1
                    fits.append({**tag, "arm": arm, "lambda_fraction": "null" if zero else 0.5, "null_chosen": zero,
                                 "n_active": 0 if zero else 2, "zero_active_queries": zero,
                                 "inner_cv_loss": rng.random(), "heldout_dina_loss": 0.6 + rng.random() / 10,
                                 "heldout_constant_dina_loss": 0.65, "mean_drift": 0.3, "max_query_cosine": 0.5,
                                 "inner_cv_seconds": 1.0, "refit_seconds": 1.0})
                stem = out / f"c_outer{fold}_seed{rep}"
                pd.concat(frames).to_parquet(f"{stem}_rankings.parquet")
                np.savez(f"{stem}_params.npz", q0=np.zeros((2, 3)))
                Path(f"{stem}_summary.json").write_text(json.dumps(
                    {"job": tag, "arms": list(arms), "lambda_fractions": ["null", 0.5], "seconds": 1,
                     "heldout_patients": 50, "heldout_eligible_chunks": 200, "witness_config": {},
                     "dropped_query_config_keys": {}, "code": code, "fits": fits}))
    result = subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--results-dir", str(tmp_path / "results_primary"),
                             str(tmp_path / "results_temperature"), "--out-dir", str(tmp_path / "eval"),
                             "--labels", f"c={labels_path}", "--bootstrap", "20"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    pairs = pd.read_csv(tmp_path / "eval/paired_differences.csv")
    primary = pairs[pairs.spec == ev.PRIMARY].iloc[0]
    assert primary.pairs == 4 and primary.n_empty_a == 0
    metrics = pd.read_csv(tmp_path / "eval/fold_metrics.csv")
    empty = metrics[(metrics.arm == "lme_0.10") & (metrics.variant == "selected") & (metrics.outer_fold == 1)]
    assert len(empty) == 2 and (empty["P@50"] == 0).all()
    assert (tmp_path / "eval/paired_comparison.md").read_text().count("Verdict for c") == 1
    assert len(pd.read_csv(tmp_path / "eval/temperature_inner_cv.csv")) == 4  # one T choice per fold x repeat
    assert (pairs.spec == "max/selected:lme_tuned/selected").sum() == 1
    hashes = json.loads((tmp_path / "eval/frozen_artifact_hashes.json").read_text())
    assert sum(k.endswith("_summary.json") for k in hashes) == 8


def test_dina_losses_agree():  # (vii)
    train, _ = synthetic_training()
    delta = np.linspace(-1, 1, len(train.y_np))
    numpy_loss = dina.loss(train.y_np, train.t_np, train.dn["a"], train.dn["nu"], delta).mean()
    torch_loss = dina.torch_loss(train.y, train.t, train.a, train.nu, torch.tensor(delta, dtype=torch.float32))
    assert abs(float(torch_loss) - numpy_loss) < 1e-5


def test_no_chunk_label_reaches_fitting():  # (v)
    source = (HERE / "run_query_ablation.py").read_text()
    assert "chunk_labels" not in source and "L_any" not in source and "oracle" not in source.replace("oracle columns", "")
    assert "true_" not in source


def test_retrieval_records_keep_ids():  # (x)
    heldout = fake_patients([np.eye(4)[:2], np.eye(4)[2:]])
    frame = rq.ranking_rows(heldout, np.eye(4)[:1], arm="max", variant="selected")
    assert {"patient_row", "chunk_id", "query_index", "cosine_score", "arm"} <= set(frame.columns)
    assert frame["chunk_id"].tolist() == [5000, 5001, 5002, 5003]
    assert frame["patient_row"].tolist() == [100, 100, 101, 101]
    assert rq.ranking_rows(heldout, np.zeros((0, 4))).empty


NUISANCE_DIR = Path(os.environ.get("M10_NUISANCE_DIR", "artifacts/method10_chunk_retrieval_ablation/five_conf_five_mod/nuisances"))
RUN_DIR = Path(os.environ.get("M10_RUN_DIR", "/clin-ksg/onc-causal-inference/artifacts/research_all_evidence/"
                                             "five_conf_five_mod_nsclc_full"))


@pytest.mark.skipif(not any(NUISANCE_DIR.glob("outer*_*.parquet")), reason="nuisance artifacts not built")
def test_nuisances_are_out_of_fold():  # (vi)
    """Each part's training rows are exactly its fit rows, its predicted rows are exactly the
    outer held-out (full) or the inner-validation rows, and outer held-out rows never enter
    an inner part. The stacked training predictions are cross-fitted by construction
    (``fit_joint_cross_fitted_nuisance_stacks`` raises if its folds overlap)."""
    splits = {int(s["outer_fold"]): s for s in map(json.loads, (RUN_DIR / "components/tfidf/split_provenance.jsonl")
                                                    .read_text().splitlines()) if s}
    for path in sorted(NUISANCE_DIR.glob("outer*_*.parquet")):
        frame = pd.read_parquet(path)
        outer, part = frame.outer_fold.iloc[0], frame.part.iloc[0]
        fit_rows, heldout_rows = set(splits[outer]["fit_row_ids"]), set(splits[outer]["heldout_row_ids"])
        train = set(frame.loc[frame.role == "train_oof", "row_id"])
        other = set(frame.loc[frame.role != "train_oof", "row_id"])
        assert train and other and not (train & other), path.name
        assert frame[["treatment", "mu0", "mu1"]].notna().all().all(), path.name
        if part == "full":
            assert train == fit_rows and other == heldout_rows, path.name
        else:
            assert train | other == fit_rows and not ((train | other) & heldout_rows), path.name


# ------------------------------------------------------------- no-LASSO follow-up
def test_lambda_zero_restores_dina_gradient():
    """The L1 gate: with every beta_k = 0 the DINA term sends no gradient to the queries;
    lambda = 0 keeps the coefficients nonzero and the gradient flowing."""
    assert rq.arm_pooling("l0-lme_0.05") == ("lme", 0.05) and rq.arm_pooling("l0-max") == ("max", None)
    train, _ = synthetic_training()
    q0 = rq.initial_queries(train, CFG, seed=3)
    free = rq.fit_arm(train, q0, 0.0, "l0-max", CFG, seed=3)
    gated = rq.fit_arm(train, q0, 50.0, "max", CFG, seed=3)
    k = len(q0)
    assert free["lambda"] == 0.0 and np.all(np.abs(free["beta"]) > rq.ZERO_TOL)
    assert free["diagnostics"].shape == (CFG.epochs, 1 + 2 * k)
    assert np.all(free["diagnostics"][:, 1:1 + k] > 0)
    assert np.all(gated["beta"] == 0) and np.all(gated["diagnostics"][:, 1:1 + k] == 0)
    assert np.all(gated["diagnostics"][:, 1 + k:] > 0)  # R(Q) still moves the queries
    assert free["train_dina_loss"] <= rq.constant_dina_loss(train, train) + 1e-9
    frozen = rq.fit_arm(train, q0, 0.0, "q0l0-max", Cfg({**CFG, "epochs": 0}), seed=3)
    assert torch.equal(frozen["queries"], torch.nn.functional.normalize(q0, dim=1)) and frozen["diagnostics"].shape == (0, 1 + 2 * k)


def test_query_top_rows_are_each_querys_own_ranking():
    heldout = fake_patients([np.eye(4)[:2], np.eye(4)[2:]])
    frame = rq.query_top_rows(heldout, np.eye(4)[[0, 3]], top=2, arm="l0-max")
    assert frame.groupby("query_id").chunk_id.first().tolist() == [5000, 5003]
    assert frame.groupby("query_id").size().tolist() == [2, 2]


def test_macro_modifier_metrics():
    base = pd.DataFrame({"chunk_id": np.arange(200), "patient_row": np.arange(200) // 2})
    base["L_a"] = base.chunk_id < 100          # common: prevalence 0.5
    base["L_b"] = base.chunk_id % 20 == 0      # rare: prevalence 0.05
    base["L_any"] = base.L_a | base.L_b
    ranked = base.assign(cosine_score=-base.chunk_id.astype(float), query_index=base.chunk_id % 3)
    m = ev.list_metrics(ranked, ["a", "b"], base)
    assert m["R@20_b"] == pytest.approx(1 / 10) and m["R@20_a"] == pytest.approx(20 / 100)
    assert m["macro_R@20"] == pytest.approx((0.2 + 0.1) / 2)
    assert m["enrich@50_a"] == pytest.approx(2.0) and m["enrich@50_b"] == pytest.approx((3 / 50) / 0.05)
    assert m["macro_enrich@50"] == pytest.approx((2.0 + 1.2) / 2) and m["distinct_queries@50"] == 3
    empty = ev.empty_metrics(["a", "b"], base)
    assert empty["macro_enrich@50"] == 0 and empty["macro_R@50"] == 0 and np.isnan(empty["macro_AP"])


def _write_job(out, tag, arms, code, rng, init_shift=0.0, with_query_top=False):
    chunks = np.arange(200 * (tag["outer_fold"] - 1), 200 * tag["outer_fold"])
    frames, fits, tops = [], [], []
    for arm, variant in [("init", "all")] + [(a, v) for a in arms for v in ("selected", "all")]:
        score = rng.random(200) + (init_shift if arm == "init" else 0.0)
        frames.append(pd.DataFrame({**tag, "arm": arm, "variant": variant, "patient_row": chunks // 4,
                                    "chunk_id": chunks, "query_index": rng.integers(0, 3, 200), "cosine_score": score}))
    for arm in ["init", *arms]:
        for q in range(3):
            tops.append(pd.DataFrame({**tag, "arm": arm, "query_id": q, "rank": np.arange(1, 51),
                                      "patient_row": chunks[:50] // 4, "chunk_id": rng.permutation(chunks)[:50],
                                      "cosine_score": np.linspace(1, 0, 50)}))
    for arm in arms:
        fits.append({**tag, "arm": arm, "lambda_fraction": 0.0, "null_chosen": False, "n_active": 3,
                     "zero_active_queries": False, "inner_cv_loss": 0.6, "heldout_dina_loss": 0.6 + rng.random() / 100,
                     "heldout_constant_dina_loss": 0.6, "mean_drift": 0.3, "max_query_cosine": 0.5,
                     "inner_cv_seconds": 1.0, "refit_seconds": 1.0, "train_dina_loss": 0.55,
                     "train_constant_dina_loss": 0.6, "inner_cv_constant_loss": 0.6, "beta_l2": 0.4,
                     "dina_grad_norm_first_last": [1e-3, 2e-4]})
    stem = out / f"c_outer{tag['outer_fold']}_seed{tag['repeat']}"
    pd.concat(frames).to_parquet(f"{stem}_rankings.parquet")
    if with_query_top:
        pd.concat(tops).to_parquet(f"{stem}_query_top.parquet")
    np.savez(f"{stem}_params.npz", q0=np.zeros((2, 3)))
    Path(f"{stem}_summary.json").write_text(json.dumps(
        {"job": tag, "arms": list(arms), "lambda_fractions": [0.0], "seconds": 1, "heldout_patients": 50,
         "heldout_eligible_chunks": 200, "witness_config": {}, "dropped_query_config_keys": {}, "code": code,
         "fits": fits}))


def test_evaluate_followup_across_code_versions(tmp_path):
    rng = np.random.default_rng(6)
    labels = pd.DataFrame({"chunk_id": np.arange(800), "chunk_text": "x", "L_a": rng.random(800) < 0.4,
                           "L_b": rng.random(800) < 0.1})
    labels["L_any"] = labels.L_a | labels.L_b
    labels.to_parquet(tmp_path / "labels.parquet")
    new, old = tmp_path / "results_l0", tmp_path / "results_primary"
    new.mkdir(), old.mkdir()
    for fold in (1, 2, 3):
        for rep in (0, 1):
            tag = {"cohort": "c", "outer_fold": fold, "repeat": rep}
            _write_job(new, tag, ("l0-max", "l0-lme_0.05"), {"v": 2}, rng, with_query_top=True)
            _write_job(old, tag, ("max", "lme_0.05"), {"v": 1}, rng, init_shift=10.0)
    cmd = [sys.executable, str(HERE / "evaluate.py"), "--results-dir", str(new), str(old), "--out-dir",
           str(tmp_path / "eval"), "--labels", f"c={tmp_path / 'labels.parquet'}", "--bootstrap", "10"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    ranking = pd.read_parquet(tmp_path / "eval/heldout_chunk_ranking.parquet")
    assert ranking.loc[ranking.arm == "init", "cosine_score"].max() < 2  # init lists come whole from the first dir
    mp = pd.read_csv(tmp_path / "eval/metric_paired_differences.csv")
    assert {"init/all:l0-max/all", "max/all:l0-max/all", "l0-max/all:l0-lme_0.05/all"} <= set(mp.spec)
    assert (mp[mp.metric == "macro_enrich@50"].pairs == 6).all()
    red = pd.read_csv(tmp_path / "eval/query_redundancy.csv")
    assert set(red.arm) == {"init", "l0-max", "l0-lme_0.05"} and len(red) == 18
    text = (tmp_path / "eval/paired_comparison.md").read_text()
    assert "No-LASSO follow-up: go/no-go" in text and "**Overall:" in text
    study = json.loads((tmp_path / "eval/study_config.json").read_text())
    assert len(study["code_by_results_dir"]) == 2
    # A directory that mixes code versions is refused.
    _write_job(new, {"cohort": "c", "outer_fold": 4, "repeat": 0}, ("l0-max",), {"v": 3}, rng)
    assert subprocess.run(cmd, capture_output=True, text=True).returncode != 0
