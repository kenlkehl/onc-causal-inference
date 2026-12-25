"""Invented scorer and ledger fixtures. These never invoke any study generator or fit."""

import dataclasses
import json
import lzma
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from scripts.swarm import round8_evidence as ev
from scripts.swarm import round8_factual as wire
from scripts.swarm import (
    round8_probes as probes,
)
from scripts.swarm import (
    round8_score as score,
)
from scripts.swarm import (
    round8_trial as trial,
)


def test_fabricated_widths():
    # Every training set contains both empty and populated observed feeds.
    hs = (
        PatientHistory(encounters=()),
        PatientHistory(encounters=(PatientEncounter(-1),)),
    ) * 4
    s = FactualStudy(
        "toy",
        "binary",
        "multimodal",
        np.arange(8) % 2,
        np.arange(8) % 2,
        2,
        histories_ctx=hs,
        histories_q=hs[:2],
    )
    folds = [np.arange(4), np.arange(4, 8)]
    zero = {"presence": 0, "bag": 0, "sequence": 0}
    trace = {
        "context": ev.counts(hs, 8),
        "query": ev.counts(hs[:2], 2),
        "mode": "sequence",
        "diagnostic_widths": zero,
        "inactive_reason": "no_variable_features",
        "folds": [
            {
                "fold": k,
                "training": ev.counts(hs[:4], 4),
                "widths": zero,
                "inactive_reason": "no_variable_features",
            }
            for k in range(2)
        ],
    }
    extra = {
        "encounters": trace,
        "fold_activity": [
            {
                "inner_encounter_maps": 2,
                "attached_widths": {"manual": 0, "encounter": 0},
            }
            for _ in folds
        ],
    }
    with pytest.raises(ValueError, match="Diagnostic map"):
        ev._encounter_trace(
            s, SimpleNamespace(extra=extra), wire.SETTINGS["sequence"], folds, False
        )
    trace["diagnostic_widths"] = ev._reconstruct(hs, "sequence", True)
    for f in extra["fold_activity"]:
        f["inner_encounter_widths"] = [zero, zero]
        f["attached_encounter_tiers"] = zero
    with pytest.raises(ValueError, match="tier widths"):
        ev._encounter_trace(
            s, SimpleNamespace(extra=extra), wire.SETTINGS["sequence"], folds, False
        )


def test_missing_law():
    rows = [
        {
            "group": "powered",
            "law": "a",
            "comparable": True,
            "reference_scaled_pehe": 0.4,
            "candidate_scaled_pehe": x,
            "delta_scaled_pehe": x - 0.4,
        }
        for x in (0.1, 0.3)
    ]
    rows += [{"group": "powered", "law": "b", "comparable": False}] * 2
    result = score.metrics.endpoint(rows, {"powered"}, "scaled_pehe")
    assert result["eligible"] == 4 and result["paired"] == 2 and not result["complete"]
    assert score._mcse_guard(result)["conditional_mcse"] is None


@dataclass
class ToyTruth:
    study_id: str
    n_ctx: int
    n_q: int
    metadata: dict
    mu0_q: np.ndarray
    mu1_q: np.ndarray
    cate_q: np.ndarray
    prop_q: np.ndarray
    sigma0_sq_q: np.ndarray
    sigma1_sq_q: np.ndarray
    outcome_type: str = "binary"
    modality: str = "multimodal"
    tier: str = trial.SUITE
    horizon: None = None
    is_null_cate: bool = True
    is_exact_zero_effect: bool = True
    ate_pop: float = 0.0
    ate_query: float = 0.0
    eif_se_n: float = 0.03
    outcome_scale: float = 1.0


def test_inconsistent_null():
    # One study at the minimum dimensions allowed by validate_case.
    n, q = 800, 200
    patient = PatientHistory(
        notes=(PatientNote(-1, "note", "test"),), encounters=(PatientEncounter(-1),)
    )
    s = FactualStudy(
        "toy",
        "binary",
        "multimodal",
        np.arange(n) % 2,
        np.arange(n) % 2,
        q,
        np.zeros((n, 1)),
        np.zeros((q, 1)),
        histories_ctx=(patient,) * n,
        histories_q=(patient,) * q,
    )
    half = np.full(q, 0.5)
    md = {
        "law_id": "toy",
        "family_id": "invented",
        "evaluation_group": "null",
        "split": "sealed_eval",
        "identifiable": True,
        "structural_positivity_violation": False,
        "structural_followup_violation": False,
        "unsupported_q_mask": np.zeros(q, bool),
        "true_prop_ctx": np.full(n, 0.5),
        "true_y0_ctx": np.full(n, 0.5),
        "true_y1_ctx": np.full(n, 0.5),
        "true_cate_sd_ref": 0.0,
    }
    t = ToyTruth("toy", n, q, md, half, half, np.zeros(q), half, half**2, half**2)
    trial.validate_case(s, t, "toy", 0)
    bad = {
        "non-null context arm means": replace(
            t, metadata=dict(md, true_y1_ctx=np.ones(n))
        ),
        "impossible Bernoulli variance": replace(t, sigma1_sq_q=np.ones(q)),
        "missing reference SD": replace(
            t, metadata={k: v for k, v in md.items() if k != "true_cate_sd_ref"}
        ),
        "string null indicator": replace(t, is_null_cate="False"),
    }
    for altered in bad.values():
        with pytest.raises(ValueError):
            trial.validate_case(s, altered, "toy", 0)


def test_corrupt_public_probe():
    r = {
        "seed": 0,
        "study_seed": 61,
        "pehe_clean": 0.2,
        "pehe_noisy": -0.5,
        "pehe_degradation_ratio": -2.5,
        "ate_err_noisy": -9.0,
        "ate_err_clean": 0.1,
        "eif_se_n": 0.1,
        "passed": True,
    }
    d = {
        "p_signal": 8,
        "p_noise_added": 200,
        "seeds": [0],
        "vary_study_seed": True,
        "per_seed": [r],
        "n_seeds_passed": 1,
    }
    with pytest.raises(ValueError, match="absolute public metric"):
        probes.verdict("noise_0", d)


def test_missing_warning():
    s = FactualStudy(
        "toy",
        "binary",
        "tabular_only",
        np.array([0, 1]),
        np.array([0.0, 1.0]),
        2,
        np.ones((2, 1)),
        np.ones((2, 1)),
    )
    half = np.full(2, 0.5)
    extras = {
        "abstained": False,
        "point_estimate_withheld": False,
        "selected_alpha": 0.0,
        "_oof_audit_arrays": {k: half for k in wire.OOF},
    }
    p = CausalPrediction(
        half, half, np.zeros(2), 0.0, 0.1, propensity_q=half, extra=extras
    )
    with pytest.raises(ValueError, match="assignment warning"):
        wire.validate_prediction(s, p)
    p2 = replace(p, extra=dict(extras, unassessed_small_cell_warning=True))
    assert not score._same(p, p2)


def fixtures():
    n, q = 8, 2
    mono = PatientHistory(encounters=())
    visit = PatientHistory(
        notes=(PatientNote(-4, "note", "Check"),),
        encounters=(PatientEncounter(-2, "office", ("Z00.0",), ()),),
    )
    hs = (visit, mono) * 4
    studies = []
    for g, (group, nlaw) in enumerate(trial.GROUPS.items()):
        for law_i in range(nlaw):
            law = f"toy_{g}_{law_i}"
            ident = group != "structural"
            ctl = group == "control"
            null = group == "null" or (ctl and law_i == 0)
            fu = not ident and law_i == 1
            ot = "rmst" if fu else ("continuous" if group == "weak" else "binary")
            bits = np.arange(n) % 2
            a = bits.copy()
            if not ident and not fu:
                a[::4] = 1
            if not ident:
                a = np.roll(a, 1)
            # Labels below are oracle-side fields only.
            metadata = {
                "law_id": law,
                "family_id": "toy",
                "evaluation_group": group,
                "split": "sealed_eval",
                "identifiable": ident,
                "structural_positivity_violation": not ident and not fu,
                "structural_followup_violation": fu,
                "unsupported_q_mask": np.array([not ident, False]),
                "true_cate_sd_ref": 0.0 if null else 0.125,
                "z_robinson_1d_ref": 5.0 if group == "powered" else 1.0,
            }
            if not ident:
                metadata.update(manski_ate_bounds=(-0.5, 0.5))
            for draw in trial.DRAWS:
                raw_id = f"{law}/draw{draw}"
                x = np.arange(n + q, dtype=float)[:, None] + len(studies) / 137
                args = {"histories_ctx": hs, "histories_q": hs[:q]} if not ctl else {}
                if fu:
                    args.update(event_indicator_ctx=bits, rmst_horizon=1.0)
                s_raw = FactualStudy(
                    raw_id,
                    ot,
                    "tabular_only" if ctl else "multimodal",
                    a,
                    bits,
                    q,
                    x[:n],
                    x[n:],
                    **args,
                )
                s = wire.stripped(s_raw)
                target = np.zeros(q) if null else np.array([0.125, 0.375])
                half = np.full(q, 0.5)
                tox = ToyTruth(
                    raw_id,
                    n,
                    q,
                    metadata,
                    half,
                    half + target,
                    target,
                    half,
                    np.full(q, 0.25),
                    (half + target) * (half - target),
                    modality=s.modality,
                    outcome_type=ot,
                    horizon=s.rmst_horizon,
                    is_null_cate=null,
                    is_exact_zero_effect=null,
                    ate_pop=float(target.mean()),
                    ate_query=float(target.mean()),
                )
                info = {
                    "law": law,
                    "group": group,
                    "family": "toy",
                    "draw": draw,
                    "study_id": raw_id,
                    "original": s_raw.input_digest(),
                    "key": s.input_digest(),
                    "target": wire.fingerprint(dataclasses.asdict(tox)),
                }

                predictions = {}
                for m in wire.planned_methods(group):
                    active = m not in ("off", "wide") and not ctl
                    widths = {"presence": 3 if active else 0, "bag": 0, "sequence": 0}
                    trace = {
                        "context": ev.counts(s.histories_ctx, n),
                        "query": ev.counts(s.histories_q, q),
                        "diagnostic_widths": widths,
                        "inactive_reason": None if active else "no_training_feed",
                        "folds": [{"widths": widths}] if active else [],
                    }
                    extras = {
                        "abstained": not ident,
                        "point_estimate_withheld": not ident,
                        "abstention_reason": None if ident else "support",
                        "selected_alpha": 0.0 if null or not ident else 1.0,
                        "encounters": trace,
                        "query_positivity_supported": [ident or fu, True],
                        "query_empty_pair_warning": [False, False],
                        "unassessed_small_cell_warning": (m == "sequence" and ctl),
                    }
                    if fu:
                        extras.update(followup_unsupported_query_mask=[True, False])
                    if ident:
                        extras["_oof_audit_arrays"] = {
                            k: np.full(n, 0.5) for k in wire.OOF
                        }
                        err = 0.05 if not active and not ctl and not null else 0.0
                        pred = CausalPrediction(
                            half,
                            half + target + err,
                            target + err,
                            tox.ate_pop + err,
                            0.1,
                            propensity_q=half,
                            extra=extras,
                        )
                    else:
                        extras["identification_bounds"] = {
                            "manski_ate_bound": [-1.0, 1.0]
                        }
                        na = np.full(q, np.nan)
                        pred = CausalPrediction(
                            na, na, na, np.nan, np.nan, propensity_q=half, extra=extras
                        )
                    wire.validate_prediction(s, pred)
                    predictions[m] = pred
                studies.append((info, s, tox, predictions))
    return studies


def test_presence_alone_is_not_sequence_activation():
    studies = fixtures()
    jobs = trial.schedule([i for i, *_ in studies])
    assert len(jobs) == len(set(map(tuple, jobs))) == trial.N_JOBS
    checks = {m: {"all_passed": True, "failed": []} for m in wire.METHODS}

    def assess():
        cells, diffs, _, result = score.analyze(studies, checks, {"passed": True})
        assert len(cells) == trial.N_JOBS and len(diffs) == 480 + 16 * wire.TEST_WIDE
        return result

    first = assess()
    assert set(first["failed_gates"]) == {"identical_controls", "sequence_activation"}
    for i, _, _, pp in studies:
        p = pp["sequence"]
        p.extra["unassessed_small_cell_warning"] = False
        if i["group"] == "powered":
            p.extra["encounters"]["folds"][0]["widths"]["sequence"] = 2
            b = pp["bag"]
            pp["bag"] = replace(b, mu1=b.mu1 + 0.01, cate=b.cate + 0.01)
    result = assess()
    assert result["provisional_switch"]
    assert result["contrasts"]["sequence_vs_bag"]["changed_with_sequence_columns"] == 32
    checks["sequence"] = {"all_passed": False, "failed": ["noise_1"]}
    assert assess()["failed_gates"] == ["public_checks"]
    bad = studies[0][3].pop("off")
    with pytest.raises(ValueError, match="missing|Missing"):
        assess()
    studies[0][3]["off"] = bad
    studies[0][0]["target"] = "d" * 64
    with pytest.raises(ValueError):
        assess()


def test_peer_jobs_and_aliases_are_outside_the_worker_scope(tmp_path):
    root = tmp_path / "trial"
    source = root / "worker"
    current = root / "current"
    current.mkdir(parents=True)
    secret = root / "first" / "3"
    secret.mkdir(parents=True)
    (current / "alias").symlink_to(secret, target_is_directory=True)
    for path in (
        secret,
        current / ".." / "first" / "3" / "p.npz",
        current / "alias" / "receipt.json",
        root / "inputs",
        root,
        tmp_path / "docs/swarm/evidence",
    ):
        assert not wire._permitted_path(path, source, current)
    for path in (
        source / "scripts/swarm/round8_factual.py",
        current / "tmp",
        current / "cwd/x.npz",
        tmp_path / "model/config.json",
    ):
        assert wire._permitted_path(path, source, current)


def rejected(name, callback):
    try:
        callback()
    except (ValueError, KeyError, FileNotFoundError):
        return
    else:
        raise AssertionError("Accepted " + name)


def check_wire(directory, cases):
    info, study, _, pp = cases[0]
    payload = directory / (info["key"] + ".npz")
    assert wire.export_input(study, payload) == info["key"]
    spec = dict(info, payload=wire.sha(payload))
    recovered = trial.input_record(directory, spec)
    output = directory / "y.npz"
    wire.write_prediction(output, recovered, "sequence", pp["sequence"], 0.2)
    result, dt = wire.read_prediction(output, recovered, "sequence")
    assert dt == 0.2 and result.digest("input", "v35") == pp["sequence"].digest(
        "input", "v35"
    )
    rejected(
        "wrong prediction mode", lambda: wire.read_prediction(output, recovered, "off")
    )
    rejected(
        "mismatched study",
        lambda: wire.read_prediction(output, cases[1][1], "sequence"),
    )
    with payload.open("ab") as f:
        f.write(b"x")
    rejected("changed payload", lambda: trial.input_record(directory, spec))


def check_publication(directory, rows):
    # verify_inventory checks schedule, hashes and ledger consistency. Here the
    # placeholders stand in for the separate real-estimator receipt validation.
    launch = "invented"
    seal = {"roster": rows}
    jobs = trial.schedule(rows)
    rejected("missing study", lambda: trial.schedule(rows[:-1]))
    rejected("duplicate study", lambda: trial.schedule([rows[0], *rows[:-1]]))
    changed = deepcopy(rows)
    changed[0]["group"] = "powered"
    rejected("changed group", lambda: trial.schedule(changed))
    directory.mkdir()
    outputs = directory / "predictions"
    outputs.mkdir()
    trial.dump(directory / "seal.json", seal)
    trial.dump(directory / "authorization.json", trial.authorization(seal))
    trial.dump(
        directory / "started.json",
        {
            "launch": launch,
            "workers": 1,
            "authorization": wire.sha(directory / "authorization.json"),
        },
    )
    index = []
    empty = sha256(b"").hexdigest()
    for j, (key, method) in enumerate(jobs):
        output = outputs / trial._filename(j, method)
        output.write_bytes(f"invented artifact {j}".encode())
        receipt = {"input": key, "method": method, "prediction": wire.sha(output)}
        files = {
            "p.npz": receipt["prediction"],
            "process.log": empty,
            "receipt.json": sha256(
                (wire.canonical(receipt) + "\n").encode()
            ).hexdigest(),
        }
        entry = {
            "key": key,
            "method": method,
            "status": 0,
            "log_hex": "",
            "files": files,
            "started_utc": "2026-01-01T10:00:00+00:00",
            "ended_utc": "2026-01-01T10:00:01+00:00",
        }
        index.append({"job": entry, "receipt": receipt, "failed_first": None})
    logs = [[""] for _ in index]
    with lzma.open(directory / "process_logs.json.xz", "wt") as f:
        json.dump(logs, f)

    def verify(entries):
        (directory / "jobs.json").write_text(wire.canonical(entries))
        files = trial.inventory(directory)
        files.pop("frozen.json", None)
        (directory / "frozen.json").write_text(
            wire.canonical({"files": files, "launch": launch})
        )
        return trial.verify_inventory(directory, seal, launch)

    assert len(verify(index)) == trial.N_JOBS

    rejected("missing job", lambda: verify(index[:-1]))
    rejected("duplicate job", lambda: verify([index[0], *index[:-1]]))
    wrong_method = deepcopy(index)
    wrong_method[0]["receipt"]["method"] = index[1]["receipt"]["method"]
    rejected("changed method in receipt", lambda: verify(wrong_method))
    broken = deepcopy(index)
    broken[2]["job"]["log_hex"] = "10"
    rejected("altered worker log", lambda: verify(broken))
    extra = directory / "unexpected.txt"
    extra.write_text("extra")
    rejected("unexpected file", lambda: verify(index))
    extra.unlink()
    output.write_bytes(b"changed")
    rejected("changed prediction bytes", lambda: verify(index))


def test_full_fake_inventory_and_payload_mutations(tmp_path):
    cases = fixtures()
    check_wire(tmp_path, cases)
    check_publication(tmp_path / "publication", [row for row, *_ in cases])


def test_context_reference_precision():
    n = 8
    a = np.arange(n) % 2
    u = np.full(n, 0.1, dtype=np.float32)
    v = np.where(np.arange(n) % 4 < 2, 0.89, 0.9).astype(np.float32)
    e = np.full(n, 0.5, dtype=np.float32)
    u64, v64 = u.astype(float), v.astype(float)
    tau = v64 - u64
    assert np.max(np.abs(tau - (v - u))) > 1.0e-8
    md = {"true_y0_ctx": u, "true_y1_ctx": v, "true_prop_ctx": e, "identifiable": True}
    t = ToyTruth(
        "toy",
        n,
        n,
        md,
        u64,
        v64,
        tau,
        e,
        np.ones(n),
        np.ones(n),
        outcome_type="continuous",
        is_null_cate=False,
        is_exact_zero_effect=False,
        ate_pop=float(tau.mean()),
        ate_query=float(tau.mean()),
    )
    y = np.where(a, v64, u64)
    s = SimpleNamespace(A_ctx=a, Y_ctx=y, outcome_type="continuous", n_ctx=n)
    estimates = {
        "e_oof": e.astype(float),
        "mu0_oof": u64,
        "mu1_oof": v64,
        "alpha0_oof": np.full(n, 2.0),
        "alpha1_oof": np.full(n, 2.0),
    }
    p = SimpleNamespace(extra={"_oof_audit_arrays": estimates}, ate=t.ate_pop)
    before = wire.fingerprint(dataclasses.asdict(t))
    promoted = score._context_for_arithmetic(t)
    result = score.metrics._drift(s, p, promoted)
    assert (
        result["context_mix"]
        == result["weight_product"]
        == result["outcome_residual"]
        == 0.0
    )
    assert (
        t.metadata["true_y1_ctx"] is v
        and t.metadata["true_prop_ctx"].dtype == np.float32
    )
    assert promoted.metadata["true_y1_ctx"].dtype == np.float64
    assert wire.fingerprint(dataclasses.asdict(t)) == before
