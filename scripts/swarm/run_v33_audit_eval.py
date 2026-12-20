"""Phase B independent verifier audit evaluation: UnifiedCausalPipelineV33 vs V3.2 vs V3.1.

Responds to Astra's follow-up audit (docs/swarm/independent_unified_pipeline_followup_2026-12-19.md).
All modes run single-threaded; every shard records a strict ``code_rev`` block (git HEAD +
SHA-256 of every evaluated source file + this script) and the real CLI ``--seed``; ``merge``
refuses to combine shards whose ``code_rev`` differ.

Modes (shardable):
  probes    CPU : Astra Appendix survival / sparse-arm / nested-perturbation probes, 5 mandatory
                  invariance probes + +200 noise do-no-harm, exclude_cadence burst invariance,
                  alpha==0 => std(cate)==0 audit, fresh-seed JSON consistency check.
  rare      CPU : 0.001 vs 0.023 rare-binary Monte Carlo coverage (100/arm fixed design),
                  ``--draw-start/--draw-end`` sharding, exact Clopper-Pearson CI.
  nulls     CPU : Astra's 4 independent continuous nonlinear-confounding nulls
                  (reference / wide / rotation / four) at n=500 and n=1500 (``--designs``, ``--ns``).
  rd        CPU : fresh-seed (draw_offset=+20000) repeated-draw sanity subset (``--laws``).
  transfer  GPU : Lexicon F unseen-template & overlapping-unit numeric transfer benchmark
                  (V3.1-GPU vs V3.2-NumKM vs V3.3-NumKM vs units-only vs structured oracle) with
                  extraction fidelity reported separately from causal error + Appendix paired
                  unit-substitution probe.
  merge          : verify code_rev / seeds and merge shards into docs/swarm/results_v33_*.json.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_OUT = REPO_ROOT / "docs" / "swarm" / "results_v33_audit_eval.json"
DEFAULT_TRANSFER_OUT = REPO_ROOT / "docs" / "swarm" / "results_v33_transfer_eval.json"

CODE_FILES: tuple[str, ...] = (
    "oci/swarm_pipeline/unified_v3.py",
    "oci/swarm_pipeline/neural_numeric.py",
    "oci/swarm_pipeline/schema.py",
    "benchmarks/swarm_bench_v1/metrics.py",
    "benchmarks/swarm_bench_v1/repeated_draw_eval.py",
    "benchmarks/swarm_bench_v1/anti_cheating.py",
    "benchmarks/swarm_bench_v1/numeric_notes_transfer_eval.py",
    "scripts/swarm/run_v33_audit_eval.py",
)

RD_LAW_PREFIXES: tuple[str, ...] = (
    "law01_",
    "law02_",
    "law03_",
    "law04_",
    "law06_",
    "law08_bin",
    "law08_cont",
    "law09_",
)

_Z975 = 1.959963984540054


# ---------------------------------------------------------------------------
# Provenance, IO & generic helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def code_rev() -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *CODE_FILES], text=True
        ).strip()
    except Exception:
        head, dirty = "unknown", "unknown"
    return {
        "git_head": head,
        "code_files_dirty": bool(dirty),
        "sha256": {f: _sha256_file(REPO_ROOT / f) for f in CODE_FILES},
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _clopper_pearson(k: int, n: int) -> list[float]:
    from benchmarks.swarm_bench_v1.metrics import clopper_pearson_ci

    lo, hi = clopper_pearson_ci(int(k), int(n))
    return [lo, hi]


def _scalar_extra(pred: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ex = getattr(pred, "extra", None)
    if not isinstance(ex, Mapping):
        return out
    for k, v in ex.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (np.floating, np.integer, np.bool_)):
            out[k] = v.item()
    return out


def _pred_summary(pred: Any) -> dict[str, Any]:
    ex = _scalar_extra(pred)
    sd = float(np.std(pred.cate))
    sel_alpha = ex.get("selected_alpha")
    return {
        "ate": float(pred.ate),
        "ate_se": float(pred.ate_se),
        "ate_ci_low": float(pred.ate_ci_low),
        "ate_ci_high": float(pred.ate_ci_high),
        "cate_sd": sd,
        "selected_alpha": sel_alpha,
        "abstained": ex.get("abstained"),
        "abstention_reason": ex.get("abstention_reason"),
        "point_estimate_withheld": ex.get("point_estimate_withheld"),
        "ate_bound_low": ex.get("ate_bound_low"),
        "ate_bound_high": ex.get("ate_bound_high"),
        "tmle_boundary_hit": ex.get("tmle_boundary_hit"),
        "se_boundary_floor_method": ex.get("se_boundary_floor_method"),
        "sparse_outcome_warning": ex.get("sparse_outcome_warning"),
        "ess_ate": ex.get("ess_ate"),
        "alpha0_flat_violation": bool(sel_alpha is not None and float(sel_alpha) == 0.0 and sd > 0.0),
    }


def _timed_fit(est: Any, study: Any, seed: int) -> tuple[Any | None, str | None, float]:
    t0 = time.perf_counter()
    try:
        pred = est.fit_predict(study, seed=seed)
        return pred, None, time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - failures are recorded, never hidden
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0


def _cpu_methods(names: Sequence[str]) -> dict[str, Any]:
    from oci.swarm_pipeline.unified_v3 import (
        UnifiedCausalPipelineV31,
        UnifiedCausalPipelineV32,
        UnifiedCausalPipelineV33,
    )

    makers: dict[str, Callable[[], Any]] = {
        "v3_1": lambda: UnifiedCausalPipelineV31(use_neural_text=False, neural_device="cpu"),
        "v3_2": lambda: UnifiedCausalPipelineV32(use_neural_text=False, use_neural_numeric=False, neural_device="cpu"),
        "v3_3": lambda: UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False, neural_device="cpu"),
    }
    out = {}
    for n in names:
        est = makers[n]()
        est.name = n
        out[n] = est
    return out


def _fast_det_encode_fn(templates: Sequence[str]) -> list[np.ndarray]:
    """Deterministic content-hash template encoder (CPU) for cadence invariance probes."""
    out = []
    for tpl in templates:
        low = tpl.lower()
        rows = []
        for s_i in range(max(1, tpl.count("[MASK]"))):
            h = np.frombuffer(hashlib.sha256(f"{low}|{s_i}".encode()).digest(), dtype=np.uint8)[:16].astype(np.float32)
            v = h - h.mean() + 1e-3
            rows.append(v / np.linalg.norm(v))
        out.append(np.stack(rows, axis=0))
    return out


# ---------------------------------------------------------------------------
# Mode: probes (CPU)
# ---------------------------------------------------------------------------

def _appendix_survival_and_sparse_studies() -> list[tuple[str, Any]]:
    from oci.swarm_pipeline.schema import FactualStudy

    r = np.random.default_rng(71)
    x = r.normal(size=(200, 5))
    q = r.normal(size=(16, 5))
    a = np.tile([0, 1], 100).astype("int8")
    i = np.arange(200)
    j = i // 2
    studies: list[tuple[str, Any]] = []
    for early in (73.0, 74.0, None):
        if early is None:
            t = np.full(200, 73.0)
            tag = "rmst_all73_censored_H365"
        else:
            t = np.where((j < 80) & (a == 1), early, np.where(j % 5 == 0, 182.0, 365.0))
            tag = f"rmst_early{int(early)}_H365"
        studies.append((tag, FactualStudy("audit", "rmst", "tabular_only", a, t, 16, x, q,
                                          event_time_ctx=t, event_indicator_ctx=(t == 182).astype(int),
                                          rmst_horizon=365.0)))
    # Normalized: horizon 1, early 0.2 / 0.20000000001, event 0.5, administrative 1
    for early, tag in ((0.2, "rmst_norm_early0.2_H1"), (0.20000000001, "rmst_norm_early0.20000000001_H1")):
        t = np.where((j < 80) & (a == 1), early, np.where(j % 5 == 0, 0.5, 1.0))
        studies.append((tag, FactualStudy("audit", "rmst", "tabular_only", a, t, 16, x, q,
                                          event_time_ctx=t, event_indicator_ctx=(t == 0.5).astype(int),
                                          rmst_horizon=1.0)))
    t_ac = np.full(200, 0.2)
    studies.append(("rmst_norm_all_censored_0.2_H1", FactualStudy("audit", "rmst", "tabular_only", a, t_ac, 16, x, q,
                                                                 event_time_ctx=t_ac,
                                                                 event_indicator_ctx=np.zeros(200, dtype=int),
                                                                 rmst_horizon=1.0)))
    b = FactualStudy("audit", "binary", "tabular_only", a, np.zeros(200), 16, x, q)
    studies.append(("binary_all_zero_100_per_arm", b))
    for m in (2, 3, 4):
        studies.append((f"binary_m{m}_treated", replace(b, A_ctx=(i < m).astype("int8"), Y_ctx=(i % 3 == 0).astype(float))))
    return studies


def _appendix_nested_perturbation(model: Any) -> dict[str, Any]:
    """Astra Appendix 'Nested perturbation' probe verbatim (generator: tests/test_unified_v31.py:77-84)."""
    import runpy
    from unittest.mock import patch

    import oci.swarm_pipeline.unified_v3 as u

    binary_study = runpy.run_path(str(REPO_ROOT / "tests" / "test_unified_v31.py"))["_astra_binary"]
    s = binary_study(400)
    outer = u._swap_symmetric_folds(s.A_ctx, 5, 17) == 0
    tr = np.flatnonzero(~outer)
    inner = u._swap_symmetric_folds(s.A_ctx[tr], 3, 101) == 0
    fit_fold = u._fit_outer_fold_universe

    class FirstFoldComplete(Exception):
        pass

    def capture(study: Any) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}

        def inspect_fold(**kwargs: Any) -> Any:
            assert kwargs["fold_k"] == 0
            with patch.object(u, "_tmle_arm_exact", wraps=u._tmle_arm_exact) as calls:
                fitted = fit_fold(**kwargs)
            for jj, call in enumerate(calls.call_args_list[:2]):
                result[f"inner_mu{1 - jj}"] = np.asarray(call.args[2], dtype=np.float64)[inner].copy()
                if jj == 0:
                    result["inner_e"] = np.asarray(call.args[3], dtype=np.float64)[inner].copy()
            for name in ("mu0_va", "mu1_va", "e_va"):
                result[name] = np.asarray(getattr(fitted, name), dtype=np.float64).copy()
            raise FirstFoldComplete()

        with patch.object(u, "_fit_outer_fold_universe", inspect_fold):
            try:
                model.fit_predict(study, seed=0)
            except FirstFoldComplete:
                pass
        return result

    original = capture(s)
    out: dict[str, Any] = {}
    for tag, rows in (("flip_outer_fold0", np.flatnonzero(outer)), ("flip_inner_fold0", tr[inner])):
        y = s.Y_ctx.copy()
        y[rows] = 1 - y[rows]
        flipped = capture(replace(s, Y_ctx=y))
        out[tag] = {
            "n_rows_flipped": int(len(rows)),
            "max_abs_diff": {k: float(np.max(np.abs(flipped[k] - v))) for k, v in original.items() if k in flipped},
        }
    return out


def _burst_study(study: Any) -> Any:
    """Insert an identical-text burst duplicate 0.3 days before EVERY note (values held fixed)."""
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    def _b(hs: Sequence[Any] | None) -> tuple[Any, ...] | None:
        if hs is None:
            return None
        out = []
        for h in hs:
            notes = []
            for nt in h.notes:
                notes.append(PatientNote(day=float(nt.day) - 0.3, note_type="urgent_recheck", text=nt.text))
                notes.append(nt)
            notes.sort(key=lambda z: z.day)
            out.append(PatientHistory(notes=tuple(notes), labs=h.labs, vitals=h.vitals, pros=h.pros))
        return tuple(out)

    return replace(study, study_id=study.study_id + "_burst", histories_ctx=_b(study.histories_ctx),
                   histories_q=_b(study.histories_q))


def run_probes(seed: int, out: Path) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from benchmarks.swarm_bench_v1.anti_cheating import run_invariance_probes
    from benchmarks.swarm_bench_v1.numeric_notes_eval import get_numeric_note_laws
    from oci.swarm_pipeline.neural_numeric import NeuralNumericMentionEncoder
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV33

    payload: dict[str, Any] = {"mode": "probes", "seed": seed, "code_rev": code_rev(), "sections": {}}
    methods = _cpu_methods(("v3_1", "v3_2", "v3_3"))

    # A/B. Survival + sparse-arm appendix probes
    sec: dict[str, Any] = {}
    for tag, st in _appendix_survival_and_sparse_studies():
        sec[tag] = {}
        for mname, est in methods.items():
            pred, err, dt = _timed_fit(est, st, seed)
            sec[tag][mname] = {"failed": err is not None, "error": err, "sec": round(dt, 2),
                               **(_pred_summary(pred) if pred is not None else {})}
            print(f"[probes] {tag:40s} {mname}: {json.dumps(sec[tag][mname], default=_json_default)[:260]}", flush=True)
    payload["sections"]["appendix_survival_sparse"] = sec
    _write_json_atomic(out, payload)

    # C. Nested perturbation (Appendix verbatim)
    sec = {}
    for mname, est in methods.items():
        try:
            sec[mname] = _appendix_nested_perturbation(est)
        except Exception as exc:  # noqa: BLE001
            sec[mname] = {"failed": True, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-1500:]}
        print(f"[probes] nested_perturbation {mname}: {json.dumps(sec[mname], default=_json_default)[:400]}", flush=True)
    payload["sections"]["appendix_nested_perturbation"] = sec
    _write_json_atomic(out, payload)

    # D. Five mandatory invariance probes + +200 noise do-no-harm (Gate 5)
    sec = {}
    for mname, est in methods.items():
        t0 = time.perf_counter()
        try:
            rep = run_invariance_probes(est, seed=seed, include_do_no_harm=True)
            sec[mname] = {**rep.summary_dict(), "sec": round(time.perf_counter() - t0, 1)}
        except Exception as exc:  # noqa: BLE001
            sec[mname] = {"failed": True, "error": f"{type(exc).__name__}: {exc}"}
        print(f"[probes] invariance {mname}: passed={sec[mname].get('passed')} "
              f"{ {k: v.get('passed') for k, v in sec[mname].get('probes', {}).items()} }", flush=True)
        _write_json_atomic(out, {**payload, "sections": {**payload["sections"], "invariance_probes": sec}})
    payload["sections"]["invariance_probes"] = sec
    _write_json_atomic(out, payload)

    # E. exclude_cadence burst invariance on an independent Lexicon E multimodal draw
    law_n1 = [lw for lw in get_numeric_note_laws() if lw.law_id == "lawN1_paraphrased_num_het"][0]
    st_base, _ = law_n1.sample_draw(5)
    st_burst = _burst_study(st_base)
    sec = {"study": "lawN1_d005 (+0.3d identical-text burst before every note, ctx & query)"}
    for excl in (True, False):
        est_b = UnifiedCausalPipelineV33(
            use_neural_text=False, use_neural_numeric=True, neural_device="cpu",
            numeric_embedder=NeuralNumericMentionEncoder(use_global_cache=False, encode_fn=_fast_det_encode_fn,
                                                         encode_fn_id="verifier_det_v33"),
            exclude_cadence=excl,
        )
        p0, e0, _ = _timed_fit(est_b, st_base, seed)
        p1, e1, _ = _timed_fit(est_b, st_burst, seed)
        if p0 is None or p1 is None:
            sec[f"exclude_cadence_{excl}"] = {"failed": True, "error": e0 or e1}
        else:
            diffs = {f: float(np.max(np.abs(np.asarray(getattr(p0, f)) - np.asarray(getattr(p1, f)))))
                     for f in ("mu0", "mu1", "cate", "propensity_q")}
            diffs.update({f: float(abs(getattr(p0, f) - getattr(p1, f))) for f in ("ate", "ate_se", "ate_ci_low", "ate_ci_high")})
            sec[f"exclude_cadence_{excl}"] = {"max_abs_diff": diffs, "max_overall": max(diffs.values()),
                                              "base": _pred_summary(p0), "burst": _pred_summary(p1)}
        print(f"[probes] cadence exclude={excl}: {json.dumps(sec[f'exclude_cadence_{excl}'], default=_json_default)[:300]}", flush=True)
    payload["sections"]["exclude_cadence_burst"] = sec

    # F. Fresh-seed JSON consistency check (Appendix 'Fresh-seed comparison')
    try:
        with open(REPO_ROOT / "docs" / "swarm" / "results_repeated_draw_v31_fresh_seeds.json") as f:
            tables = json.load(f)["per_draw_rows"]
        a = "unified_causal_pipeline_v3"
        pairs = [(x, y) for t in tables.values() for x, y in zip(t[a], t[a + "_1"], strict=True)]
        same = all(x[k] == y[k] for x, y in pairs for k in ("study_id", "input_digest", "ate_pred", "ate_se_raw", "ate_ci_width"))
        diff = [(y["pehe"] - x["pehe"]) / x["outcome_scale"] for x, y in pairs
                if y["true_cate_sd"] > 1e-10 * y["outcome_scale"]]
        payload["sections"]["fresh_seed_json_check"] = {
            "n_pairs": len(pairs), "ate_fields_identical": same,
            "v31_pehe_better_tie_worse": [sum(z < -1e-10 for z in diff), sum(abs(z) <= 1e-10 for z in diff), sum(z > 1e-10 for z in diff)],
            "v31_alpha_open": sum(y["selected_alpha"] > 0 for _, y in pairs),
            "v31_nonflat": sum(y["pred_cate_sd"] > 1e-6 * y["outcome_scale"] for _, y in pairs),
        }
    except Exception as exc:  # noqa: BLE001
        payload["sections"]["fresh_seed_json_check"] = {"failed": True, "error": str(exc)}
    _write_json_atomic(out, payload)
    return payload


# ---------------------------------------------------------------------------
# Mode: rare (CPU)
# ---------------------------------------------------------------------------

def run_rare(seed: int, out: Path, draw_start: int, draw_end: int, method_names: Sequence[str]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from oci.swarm_pipeline.schema import FactualStudy

    r = np.random.default_rng(71)
    x = r.normal(size=(200, 5))
    q = r.normal(size=(16, 5))
    a = np.tile([0, 1], 100).astype("int8")
    p0, p1 = 0.001, 0.023
    true_diff = p1 - p0
    methods = _cpu_methods(method_names)
    rows: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    payload: dict[str, Any] = {"mode": "rare", "seed": seed, "code_rev": code_rev(), "draw_start": draw_start,
                               "draw_end": draw_end, "p0": p0, "p1": p1, "true_diff": true_diff, "rows": rows}
    for d in range(draw_start, draw_end):
        rr = np.random.default_rng([90233, d])
        y = (rr.random(200) < np.where(a == 1, p1, p0)).astype(float)
        st = FactualStudy(f"rare_{d:04d}", "binary", "tabular_only", a, y, 16, x, q)
        n_ev = [int(y[a == 0].sum()), int(y[a == 1].sum())]
        for mname, est in methods.items():
            pred, err, dt = _timed_fit(est, st, seed)
            rec: dict[str, Any] = {"draw_idx": d, "input_digest": st.input_digest(), "events_arm0_arm1": n_ev,
                                   "failed": err is not None, "error": err, "sec": round(dt, 2)}
            if pred is not None:
                rec.update(_pred_summary(pred))
                rec["covered"] = bool(pred.ate_ci_low <= true_diff <= pred.ate_ci_high)
            rows[mname].append(rec)
        if (d - draw_start) % 10 == 0:
            print(f"[rare] draw {d} done", flush=True)
            _write_json_atomic(out, payload)
    _write_json_atomic(out, payload)
    return payload


def summarize_rare(rows_by_method: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    out = {}
    for m, rows in rows_by_method.items():
        ok = [r for r in rows if not r.get("failed") and not r.get("abstained")]
        k = sum(bool(r["covered"]) for r in ok)
        zero = [r for r in ok if sum(r["events_arm0_arm1"]) == 0]
        kz = sum(bool(r["covered"]) for r in zero)
        out[m] = {
            "n_total": len(rows),
            "n_failed": sum(bool(r.get("failed")) for r in rows),
            "n_abstained": sum(bool(r.get("abstained")) for r in rows if not r.get("failed")),
            "n_scored": len(ok),
            "coverage": k / len(ok) if ok else float("nan"),
            "coverage_cp95": _clopper_pearson(k, len(ok)) if ok else [float("nan")] * 2,
            "n_all_zero_draws": len(zero),
            "coverage_on_all_zero_draws": kz / len(zero) if zero else float("nan"),
            "mean_ci_width": float(np.mean([r["ate_ci_high"] - r["ate_ci_low"] for r in ok])) if ok else float("nan"),
            "floor_methods": sorted({str(r.get("se_boundary_floor_method")) for r in ok}),
            "alpha0_flat_violations": sum(bool(r.get("alpha0_flat_violation")) for r in ok),
        }
    return out


# ---------------------------------------------------------------------------
# Mode: nulls (CPU)
# ---------------------------------------------------------------------------

def _astra_null_study(design: str, i: int, n: int) -> Any:
    from oci.swarm_pipeline.schema import FactualStudy

    r = np.random.default_rng(271800 + i)
    x = r.normal(size=(n, 12))
    q = r.normal(size=(200, 12))
    unif, eps = r.random(n), r.normal(size=n)
    k = 4 if design == "four" else 3
    signal = np.prod(np.sign(x[:, :k]), axis=1)
    a = (unif < 0.5 + 0.25 * signal).astype("int8")
    y = signal + eps
    if design == "wide":
        x = np.c_[r.normal(size=(n, 28)), x]
        q = np.c_[r.normal(size=(200, 28)), q]
    if design == "rotation":
        rot = np.linalg.qr(np.random.default_rng(190).normal(size=(12, 12)))[0]
        x, q = x @ rot, q @ rot
    return FactualStudy(f"probe_{design}_{n}_{i}", "continuous", "tabular_only", a, y, 200, x, q)


def run_nulls(seed: int, out: Path, designs: Sequence[str], ns: Sequence[int], method_names: Sequence[str],
              n_seeds: int) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    methods = _cpu_methods(method_names)
    rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"mode": "nulls", "seed": seed, "code_rev": code_rev(), "designs": list(designs),
                               "ns": list(ns), "n_seeds": n_seeds, "rows": rows}
    for n in ns:
        for design in designs:
            for i in range(n_seeds):
                st = _astra_null_study(design, i, n)
                for mname, est in methods.items():
                    pred, err, dt = _timed_fit(est, st, seed)
                    rec: dict[str, Any] = {"design": design, "n": n, "draw_idx": i, "input_digest": st.input_digest(),
                                           "method": mname, "failed": err is not None, "error": err, "sec": round(dt, 2)}
                    if pred is not None:
                        rec.update(_pred_summary(pred))
                        rec["covers_zero"] = bool(pred.ate_ci_low <= 0.0 <= pred.ate_ci_high)
                    rows.append(rec)
                    print(f"[nulls] {design:9s} n={n} i={i} {mname}: ate={rec.get('ate', float('nan')):+.4f} "
                          f"se={rec.get('ate_se', float('nan')):.4f} cov0={rec.get('covers_zero')} "
                          f"alpha={rec.get('selected_alpha')} sd={rec.get('cate_sd', float('nan')):.4f} t={dt:.0f}s", flush=True)
                _write_json_atomic(out, payload)
    return payload


def summarize_nulls(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = sorted({(r["n"], r["design"], r["method"]) for r in rows})
    for n, design, m in keys:
        rs = [r for r in rows if r["n"] == n and r["design"] == design and r["method"] == m]
        ok = [r for r in rs if not r.get("failed") and not r.get("abstained")]
        k = sum(bool(r["covers_zero"]) for r in ok)
        ates = np.array([r["ate"] for r in ok], dtype=np.float64)
        out.setdefault(f"n{n}", {}).setdefault(design, {})[m] = {
            "n_total": len(rs),
            "n_failed": sum(bool(r.get("failed")) for r in rs),
            "n_abstained": sum(bool(r.get("abstained")) for r in rs if not r.get("failed")),
            "ate_mean": float(np.mean(ates)) if ok else float("nan"),
            "ate_rmse": float(np.sqrt(np.mean(ates**2))) if ok else float("nan"),
            "ate_se_mean": float(np.mean([r["ate_se"] for r in ok])) if ok else float("nan"),
            "coverage_of_zero": k / len(ok) if ok else float("nan"),
            "coverage_cp95": _clopper_pearson(k, len(ok)) if ok else [float("nan")] * 2,
            "ess_ate_mean": float(np.mean([r["ess_ate"] for r in ok if r.get("ess_ate") is not None])) if ok else float("nan"),
            "alpha_open_rate": float(np.mean([float(r["selected_alpha"] or 0.0) > 0 for r in ok])) if ok else float("nan"),
            "false_het_sd_rms": float(np.sqrt(np.mean([r["cate_sd"] ** 2 for r in ok]))) if ok else float("nan"),
            "alpha0_flat_violations": sum(bool(r.get("alpha0_flat_violation")) for r in ok),
            "sec_mean": float(np.mean([r["sec"] for r in rs])),
        }
    return out


# ---------------------------------------------------------------------------
# Mode: rd (CPU)
# ---------------------------------------------------------------------------

def run_rd(seed: int, out: Path, law_prefixes: Sequence[str], reps: int, draw_offset: int,
           method_names: Sequence[str]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from benchmarks.swarm_bench_v1.metrics import score_prediction
    from benchmarks.swarm_bench_v1.repeated_draw_eval import get_repeated_draw_laws

    laws = [lw for lw in get_repeated_draw_laws() if any(lw.law_id.startswith(p) for p in law_prefixes)]
    methods = _cpu_methods(method_names)
    per_draw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    payload: dict[str, Any] = {"mode": "rd", "seed": seed, "code_rev": code_rev(), "reps": reps,
                               "draw_offset": draw_offset, "laws": [lw.law_id for lw in laws], "per_draw_rows": per_draw}
    for law in laws:
        per_draw[law.law_id] = {m: [] for m in methods}
        for d in range(reps):
            didx = draw_offset + d
            st, truth = law.sample_draw(didx)
            st.validate()
            dig = st.input_digest()
            for mname, est in methods.items():
                pred, err, dt = _timed_fit(est, st, seed)
                if pred is None:
                    row = {"method": mname, "law_id": law.law_id, "draw_idx": didx, "study_id": st.study_id,
                           "input_digest": dig, "outcome_scale": float(truth.outcome_scale), "failed": True,
                           "abstained": False, "error": err, "runtime_sec": dt}
                else:
                    row = score_prediction(pred, truth, method_name=mname)
                    row.update({"law_id": law.law_id, "draw_idx": didx, "input_digest": dig, "runtime_sec": dt})
                    ex = _scalar_extra(pred)
                    for k in ("abstained", "selected_alpha", "tmle_boundary_hit", "alpha_open", "cate_nonflat_after_proj"):
                        if k in ex:
                            row[k] = ex[k]
                    row["alpha0_flat_violation"] = bool(ex.get("selected_alpha") == 0.0 and float(np.std(pred.cate)) > 0.0)
                per_draw[law.law_id][mname].append(row)
                print(f"[rd] {law.law_id} d={didx} {mname}: pehe={row.get('pehe', float('nan')):.4f} "
                      f"bias={row.get('ate_bias_pop', float('nan')):+.4f} cov={row.get('ate_ci_covered_pop')} t={dt:.0f}s", flush=True)
            _write_json_atomic(out, payload)
    return payload


def summarize_rd(per_draw: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    from benchmarks.swarm_bench_v1.repeated_draw_eval import (
        get_repeated_draw_laws,
        paired_method_comparison,
        summarize_repeated_law,
    )

    laws = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    summ = {lid: {m: summarize_repeated_law(rows, laws[lid]) for m, rows in mm.items()} for lid, mm in per_draw.items()}
    res = {"per_draw_rows": per_draw}
    paired = {
        "v3_3_minus_v3_2": paired_method_comparison(res, "v3_3", "v3_2"),
        "v3_3_minus_v3_1": paired_method_comparison(res, "v3_3", "v3_1"),
        "v3_2_minus_v3_1": paired_method_comparison(res, "v3_2", "v3_1"),
    }
    return {"summary_by_law": summ, "paired": paired}


# ---------------------------------------------------------------------------
# Mode: transfer (GPU-1)
# ---------------------------------------------------------------------------

def _num_km_label_free_features(enc: Any, study: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Label-free NumKM value features (fit on ALL ctx mentions; q projected) for fidelity scoring."""
    from oci.swarm_pipeline.neural_numeric import fit_transform_fold_num_km

    cache = enc.prepare_study_cache(study)
    if not cache.active:
        return np.zeros((study.n_ctx, 0)), np.zeros((study.n_q, 0)), {"active": False, "reason": cache.fallback_reason}
    n = study.n_ctx
    # va = single held-out row 0 placeholder (labels never used; NumKM is label-free)
    tr_idx = np.arange(1, n)
    va_idx = np.arange(0, 1)
    res = fit_transform_fold_num_km(cache.ctx, cache.query, tr_idx, va_idx)
    F_ctx = np.zeros((n, res.Z_tr.shape[1]), dtype=np.float64)
    F_ctx[tr_idx] = res.Z_tr
    F_ctx[va_idx] = res.Z_va
    return F_ctx, res.Z_q, {"active": True, "n_clusters_kept": res.n_clusters_kept, "n_cols": int(res.Z_tr.shape[1]),
                            "cluster_unit_families": list(res.cluster_unit_families)}


def _paired_unit_substitution_probe(device: str) -> dict[str, Any]:
    """Astra Appendix 'Paired unit substitution' probe (adds V3.3)."""
    import oci.swarm_pipeline.unified_v3 as u
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    templates = ["Platelets were {}.", "Platelet count: {}.", "CBC revealed platelets at {}.",
                 "PLT checked today, {}.", "Repeat platelet panel yielded {}."]

    def history(v: int, alt: bool, i: int) -> Any:
        measure = f"{v} K/uL" if alt else f"{1000 * v:,} cells/uL"
        return PatientHistory(notes=(
            PatientNote(-20, "lab", "Platelets were 200,000 cells/uL."),
            PatientNote(-1, "lab", templates[i % len(templates)].format(measure))))

    r = np.random.default_rng(7814)
    v = r.integers(120, 301, 240)
    a = r.integers(0, 2, 240).astype("int8")
    y = (a - 0.5) * ((v - 210) / 50) + r.normal(0, 0.2, 240)
    q = np.arange(120, 301, 5)
    s = u.FactualStudy("unit", "continuous", "longitudinal_text_only", a, y, 2 * len(q),
                       histories_ctx=[history(int(xx), False, i) for i, xx in enumerate(v)],
                       histories_q=[history(int(xx), alt, i) for alt in (False, True) for i, xx in enumerate(q)])
    configs = [("V3", u.UnifiedCausalPipelineV3, {}), ("V3.1", u.UnifiedCausalPipelineV31, {}),
               ("V3.2-noNum", u.UnifiedCausalPipelineV32, {"use_neural_numeric": False}),
               ("V3.2-Num", u.UnifiedCausalPipelineV32, {"use_neural_numeric": True}),
               ("V3.3-noNum", u.UnifiedCausalPipelineV33, {"use_neural_numeric": False}),
               ("V3.3-Num", u.UnifiedCausalPipelineV33, {"use_neural_numeric": True})]
    out = {}
    for tag, cls, options in configs:
        est = cls(n_folds=3, use_neural_text=False, neural_device=device, **options)
        p, err, dt = _timed_fit(est, s, 0)
        if p is None:
            out[tag] = {"failed": True, "error": err}
            continue
        first, second = np.split(p.cate, 2)
        truth = (q - 210) / 50
        out[tag] = {"max_abs_cate_diff_units": float(np.max(np.abs(first - second))),
                    "rmse_cells_per_uL": float(np.mean((first - truth) ** 2) ** 0.5),
                    "rmse_K_per_uL": float(np.mean((second - truth) ** 2) ** 0.5),
                    "selected_alpha": _scalar_extra(p).get("selected_alpha"), "sec": round(dt, 1)}
        print(f"[transfer] unit_substitution {tag}: {out[tag]}", flush=True)
    return out


def run_transfer(seed: int, out: Path, law_ids: Sequence[str], reps: int, device: str,
                 include_unit_probe: bool) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from benchmarks.swarm_bench_v1.metrics import score_prediction
    from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import (
        StructuredOracleControl,
        UnitsOnlyParserControl,
        evaluate_extraction_fidelity,
        extract_units_only_features,
        get_numeric_transfer_laws,
    )
    from oci.swarm_pipeline.neural_numeric import NeuralNumericMentionEncoder
    from oci.swarm_pipeline.unified_v3 import (
        UnifiedCausalPipelineV31,
        UnifiedCausalPipelineV32,
        UnifiedCausalPipelineV33,
    )

    sys.path.insert(0, str(REPO_ROOT))
    from scripts.swarm.run_v32_numeric_eval import _prewarm_whole_note_cache

    laws = [lw for lw in get_numeric_transfer_laws() if not law_ids or lw.law_id in law_ids]
    e31 = UnifiedCausalPipelineV31(use_neural_text=True, neural_device=device)
    e31.name = "v3_1_gpu"
    e32 = UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=True, cate_gate_bonferroni=1, neural_device=device)
    e32.name = "v3_2_gpu_numkm"
    e33 = UnifiedCausalPipelineV33(use_neural_text=True, use_neural_numeric=True, cate_gate_bonferroni=1, neural_device=device)
    e33.name = "v3_3_gpu_numkm"
    units = UnitsOnlyParserControl()
    oracle = StructuredOracleControl()
    pipelines = [e31, e32, e33]
    fid_enc = NeuralNumericMentionEncoder(device=device, use_global_cache=True)

    per_draw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    fidelity: dict[str, list[dict[str, Any]]] = {}
    payload: dict[str, Any] = {"mode": "transfer", "seed": seed, "code_rev": code_rev(), "reps": reps, "device": device,
                               "laws": [lw.law_id for lw in laws], "per_draw_rows": per_draw, "extraction_fidelity": fidelity}
    for law in laws:
        draws = [(d, *law.sample_draw(d)) for d in range(reps)]
        payload.setdefault("prewarm", {})[law.law_id] = _prewarm_whole_note_cache(pipelines, [st for _, st, _ in draws])
        per_draw[law.law_id] = {m: [] for m in (e31.name, e32.name, e33.name, units.name, oracle.name)}
        fidelity[law.law_id] = []
        for d, st, truth in draws:
            dig = st.input_digest()
            md = truth.metadata
            # Extraction fidelity (representation recovery) — strictly separate from causal error
            fid_row: dict[str, Any] = {"draw_idx": d, "input_digest": dig}
            U_ctx, _ = extract_units_only_features(st.histories_ctx)
            U_q, _ = extract_units_only_features(st.histories_q)
            fid_row["units_only"] = evaluate_extraction_fidelity(U_ctx, U_q, md["exact_features_ctx"], md["exact_features_q"],
                                                                 distractor_features_q=md["distractor_features_q"])
            try:
                N_ctx, N_q, nk_info = _num_km_label_free_features(fid_enc, st)
                fid_row["num_km_label_free"] = {**evaluate_extraction_fidelity(N_ctx, N_q, md["exact_features_ctx"], md["exact_features_q"],
                                                                               distractor_features_q=md["distractor_features_q"]), **nk_info}
            except Exception as exc:  # noqa: BLE001
                fid_row["num_km_label_free"] = {"failed": True, "error": f"{type(exc).__name__}: {exc}"}
            O_ctx = np.column_stack([md["exact_features_ctx"][k] for k in md["oracle_feature_names"]])
            O_q = np.column_stack([md["exact_features_q"][k] for k in md["oracle_feature_names"]])
            fid_row["structured_oracle"] = evaluate_extraction_fidelity(O_ctx, O_q, md["exact_features_ctx"], md["exact_features_q"],
                                                                        distractor_features_q=md["distractor_features_q"])
            for k in ("units_only", "num_km_label_free", "structured_oracle"):
                fr = fid_row[k]
                for drop in ("by_factor",):
                    fr.pop(drop, None)
            fidelity[law.law_id].append(fid_row)
            print(f"[transfer] fidelity {law.law_id} d={d}: units diffR2={fid_row['units_only']['mean_same_unit_diff_probe_r2_q']:.3f} "
                  f"numkm diffR2={fid_row['num_km_label_free'].get('mean_same_unit_diff_probe_r2_q', float('nan')):.3f} "
                  f"numkm lastR2={fid_row['num_km_label_free'].get('mean_last_probe_r2_q', float('nan')):.3f}", flush=True)

            # Causal error
            for est in pipelines + [units]:
                pred, err, dt = _timed_fit(est, st, seed)
                per_draw[law.law_id][est.name].append(_score_or_fail(pred, err, dt, truth, st, dig, law.law_id, d, est.name, score_prediction))
            t0 = time.perf_counter()
            try:
                po = oracle.fit_predict_with_oracle(st, truth, seed=seed)
                per_draw[law.law_id][oracle.name].append(_score_or_fail(po, None, time.perf_counter() - t0, truth, st, dig, law.law_id, d, oracle.name, score_prediction))
            except Exception as exc:  # noqa: BLE001
                per_draw[law.law_id][oracle.name].append(_score_or_fail(None, f"{type(exc).__name__}: {exc}", 0.0, truth, st, dig, law.law_id, d, oracle.name, score_prediction))
            for m, rows in per_draw[law.law_id].items():
                r_ = rows[-1]
                print(f"[transfer] {law.law_id} d={d} {m:28s} pehe={r_.get('pehe', float('nan')):.4f} "
                      f"bias={r_.get('ate_bias_pop', float('nan')):+.4f} cov={r_.get('ate_ci_covered_pop')} "
                      f"t={r_.get('runtime_sec', 0):.0f}s", flush=True)
            _write_json_atomic(out, payload)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if include_unit_probe:
        payload["appendix_paired_unit_substitution"] = _paired_unit_substitution_probe(device)
    _write_json_atomic(out, payload)
    return payload


def _score_or_fail(pred: Any, err: str | None, dt: float, truth: Any, st: Any, dig: str, law_id: str, d: int,
                   mname: str, score_fn: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    if pred is None:
        return {"method": mname, "law_id": law_id, "draw_idx": d, "study_id": st.study_id, "input_digest": dig,
                "outcome_scale": float(truth.outcome_scale), "failed": True, "abstained": False, "error": err,
                "runtime_sec": dt}
    row = score_fn(pred, truth, method_name=mname)
    row.update({"law_id": law_id, "draw_idx": d, "input_digest": dig, "runtime_sec": dt})
    ex = _scalar_extra(pred)
    for k in ("abstained", "selected_alpha", "neural_text_active", "neural_numeric_active", "n_text_num_neural_cols_mean",
              "n_num_km_clusters_mean", "alpha_open", "cate_nonflat_after_proj"):
        if k in ex:
            row[k] = ex[k]
    row["alpha0_flat_violation"] = bool(ex.get("selected_alpha") == 0.0 and float(np.std(pred.cate)) > 0.0)
    return row


def summarize_transfer(per_draw: Mapping[str, Any], fidelity: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import get_numeric_transfer_laws
    from benchmarks.swarm_bench_v1.repeated_draw_eval import paired_method_comparison, summarize_repeated_law

    laws = {lw.law_id: lw for lw in get_numeric_transfer_laws()}
    summ = {lid: {m: summarize_repeated_law(rows, laws[lid]) for m, rows in mm.items()} for lid, mm in per_draw.items()}
    res = {"per_draw_rows": per_draw}
    paired = {
        "v3_3_minus_v3_2": paired_method_comparison(res, "v3_3_gpu_numkm", "v3_2_gpu_numkm"),
        "v3_3_minus_v3_1": paired_method_comparison(res, "v3_3_gpu_numkm", "v3_1_gpu"),
        "v3_2_minus_v3_1": paired_method_comparison(res, "v3_2_gpu_numkm", "v3_1_gpu"),
        "v3_3_minus_units_only": paired_method_comparison(res, "v3_3_gpu_numkm", "units_only_parser_control"),
        "v3_3_minus_oracle": paired_method_comparison(res, "v3_3_gpu_numkm", "structured_oracle_control"),
    }
    fid_summ: dict[str, Any] = {}
    for lid, rows in fidelity.items():
        fid_summ[lid] = {}
        for k in ("units_only", "num_km_label_free", "structured_oracle"):
            vals = [r[k] for r in rows if isinstance(r.get(k), Mapping) and not r[k].get("failed")]
            fid_summ[lid][k] = {
                m: float(np.mean([v[m] for v in vals])) if vals else float("nan")
                for m in ("mean_last_probe_r2_q", "mean_delta_probe_r2_q", "mean_same_unit_diff_probe_r2_q",
                          "same_unit_false_join_rate", "mean_same_unit_cross_leakage_abs_r", "distractor_max_abs_r_q")
            }
    return {"summary_by_law": summ, "paired": paired, "extraction_fidelity_summary": fid_summ}


# ---------------------------------------------------------------------------
# Mode: merge
# ---------------------------------------------------------------------------

def merge(inputs: Sequence[Path], audit_out: Path, transfer_out: Path) -> None:
    shards = [json.loads(p.read_text(encoding="utf-8")) for p in inputs]
    revs = {json.dumps(s["code_rev"]["sha256"], sort_keys=True) for s in shards}
    if len(revs) != 1:
        raise RuntimeError(f"code_rev mismatch across shards ({len(revs)} distinct): refusing to merge")
    seeds = {s["seed"] for s in shards}
    if len(seeds) != 1:
        raise RuntimeError(f"seed mismatch across shards: {seeds}")
    rev = shards[0]["code_rev"]
    audit: dict[str, Any] = {"schema_version": "v33_audit_eval_v1", "code_rev": rev, "seed": next(iter(seeds)),
                             "shard_files": [str(p) for p in inputs]}
    transfer: dict[str, Any] = {"schema_version": "v33_transfer_eval_v1", "code_rev": rev, "seed": next(iter(seeds))}
    rare_rows: dict[str, list[dict[str, Any]]] = {}
    null_rows: list[dict[str, Any]] = []
    rd_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    tr_rows: dict[str, Any] = {}
    tr_fid: dict[str, Any] = {}
    for s in shards:
        mode = s["mode"]
        if mode == "probes":
            audit["probes"] = s["sections"]
        elif mode == "rare":
            for m, rows in s["rows"].items():
                rare_rows.setdefault(m, []).extend(rows)
        elif mode == "nulls":
            null_rows.extend(s["rows"])
        elif mode == "rd":
            audit["rd_draw_offset"] = s["draw_offset"]
            for lid, mm in s["per_draw_rows"].items():
                if lid in rd_rows:
                    raise RuntimeError(f"Duplicate rd law across shards: {lid}")
                rd_rows[lid] = mm
        elif mode == "transfer":
            for lid, mm in s["per_draw_rows"].items():
                if lid in tr_rows:
                    raise RuntimeError(f"Duplicate transfer law across shards: {lid}")
                tr_rows[lid] = mm
                tr_fid[lid] = s["extraction_fidelity"][lid]
            if "appendix_paired_unit_substitution" in s:
                transfer["appendix_paired_unit_substitution"] = s["appendix_paired_unit_substitution"]
            transfer.setdefault("prewarm", {}).update(s.get("prewarm", {}))
    for m, rows in rare_rows.items():
        keys = [(r["draw_idx"], r["input_digest"]) for r in rows]
        if len(keys) != len(set(keys)):
            raise RuntimeError(f"Duplicate rare draws for {m}")
    if rare_rows:
        audit["rare_binary_mc"] = {"p0": 0.001, "p1": 0.023, "true_diff": 0.022, "summary": summarize_rare(rare_rows),
                                   "rows": rare_rows}
    if null_rows:
        audit["continuous_nulls"] = {"summary": summarize_nulls(null_rows), "rows": null_rows}
    if rd_rows:
        audit["repeated_draw_sanity"] = {**summarize_rd(rd_rows), "per_draw_rows": rd_rows}
    v_alpha0 = 0
    for r in null_rows:
        v_alpha0 += int(r.get("method") == "v3_3" and bool(r.get("alpha0_flat_violation")))
    v_alpha0 += sum(int(bool(r.get("alpha0_flat_violation"))) for r in rare_rows.get("v3_3", []))
    for mm in rd_rows.values():
        v_alpha0 += sum(int(bool(r.get("alpha0_flat_violation"))) for r in mm.get("v3_3", []))
    audit["v3_3_alpha0_flat_violations_total"] = v_alpha0
    if audit_out and any(k in audit for k in ("probes", "rare_binary_mc", "continuous_nulls", "repeated_draw_sanity")):
        _write_json_atomic(audit_out, audit)
        print(f"Wrote {audit_out}")
    if tr_rows:
        transfer.update(summarize_transfer(tr_rows, tr_fid))
        transfer["per_draw_rows"] = tr_rows
        transfer["extraction_fidelity"] = tr_fid
        _write_json_atomic(transfer_out, transfer)
        print(f"Wrote {transfer_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="V3.3 independent verifier audit evaluation")
    ap.add_argument("--mode", required=True, choices=("probes", "rare", "nulls", "rd", "transfer", "merge"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="Shard JSON output path")
    ap.add_argument("--methods", type=str, default="v3_1,v3_2,v3_3")
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--draw-end", type=int, default=500)
    ap.add_argument("--designs", type=str, default="reference,wide,rotation,four")
    ap.add_argument("--ns", type=str, default="500,1500")
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--laws", type=str, default="")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--draw-offset", type=int, default=20000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--unit-probe", action="store_true")
    ap.add_argument("--inputs", type=str, default="")
    ap.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT_OUT)
    ap.add_argument("--transfer-out", type=Path, default=DEFAULT_TRANSFER_OUT)
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]
    if args.mode != "merge" and args.out is None:
        raise SystemExit("--out is required for shard modes")
    if args.mode == "probes":
        run_probes(args.seed, args.out)
    elif args.mode == "rare":
        run_rare(args.seed, args.out, args.draw_start, args.draw_end, methods)
    elif args.mode == "nulls":
        run_nulls(args.seed, args.out, [d for d in args.designs.split(",") if d],
                  [int(n) for n in args.ns.split(",") if n], methods, args.n_seeds)
    elif args.mode == "rd":
        prefixes = [p for p in args.laws.split(",") if p] or list(RD_LAW_PREFIXES)
        run_rd(args.seed, args.out, prefixes, args.reps, args.draw_offset, methods)
    elif args.mode == "transfer":
        run_transfer(args.seed, args.out, [x for x in args.laws.split(",") if x], args.reps, args.device, args.unit_probe)
    else:
        merge([Path(p) for p in args.inputs.split(",") if p], args.audit_out, args.transfer_out)


if __name__ == "__main__":
    main()
