"""Check the historical exploratory records using only public draws, without refitting."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from oci.swarm_pipeline.schema import CausalPrediction
from scripts.swarm import round7_development as dev
from scripts.swarm import round7_pilots as pilots
from scripts.swarm.round7_factual import require, sha

PUBLIC = Path(__file__).resolve().parent / "public"
BUNDLE = PUBLIC / "pilot_evidence.tar.xz"


def pack(root: Path):
    # Preserve bytes of the original pilot records, including timing fields.
    pilots.collect(root, PUBLIC)
    with tarfile.open(BUNDLE, "x:xz", format=tarfile.USTAR_FORMAT) as bundle:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                require(not p.is_symlink(), "Unexpected link")
                member = tarfile.TarInfo(p.relative_to(root).as_posix())
                member.size = p.stat().st_size
                with p.open("rb") as f:
                    bundle.addfile(member, f)


def _replay(root, name, s, t, r):
    with np.load(root / "values" / (name + ".npz"), allow_pickle=False) as f:
        header = json.loads(str(f["record"]))
        require(
            header == {k: v for k, v in r.items() if k != "file_sha256"},
            "Mismatched record",
        )
        prediction = CausalPrediction(
            f["mu0"],
            f["mu1"],
            f["cate"],
            *f["scalars"],
            f["propensity_q"],
            json.loads(str(f["extra"])),
        )
    prediction.validate(s.n_q, s.outcome_type, horizon=s.rmst_horizon)
    require(
        prediction.digest(s.study_id, r["method"]) == r["prediction"],
        "Prediction digest changed",
    )
    require(
        r["withheld"] == prediction.extra["point_estimate_withheld"],
        "Inconsistent release",
    )
    require(r["abstained"] == prediction.extra["abstained"], "Inconsistent abstention")
    if r["withheld"]:
        return
    p = prediction
    oof = p.extra["_oof_audit_arrays"]

    def rmse(x):
        return np.sqrt(np.mean(np.square(x)))

    expected = {
        "ate": p.ate,
        "ate_se": p.ate_se,
        "low": p.ate_ci_low,
        "high": p.ate_ci_high,
        "mean_error": abs(p.ate - t.ate_pop) / t.outcome_scale,
        "pehe": rmse(p.cate - t.cate_q),
        "centered_pehe": np.std(p.cate - t.cate_q),
        "flat": rmse(p.ate - t.cate_q),
        "prop_rmse": rmse(p.propensity_q - t.prop_q),
        "arm_rmse": rmse([p.mu0 - t.mu0_q, p.mu1 - t.mu1_q]),
        "pred_sd": np.std(p.cate),
        "selected_alpha": p.extra["selected_alpha"],
    }
    md = t.metadata
    if all(k in md for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx")):
        expected["ctx_prop_rmse"] = rmse(np.asarray(oof["e_oof"]) - md["true_prop_ctx"])
        expected["ctx_arm_rmse"] = rmse(
            [np.asarray(oof[f"mu{a}_oof"]) - md[f"true_y{a}_ctx"] for a in (0, 1)]
        )
    for k, v in expected.items():
        np.testing.assert_allclose(
            r[k], v, rtol=1e-12, atol=1e-12, err_msg=f"{name}/{k}"
        )


def verify(root):
    entries = {"__".join(map(str, job)): job for job in pilots.jobs()}
    allowed = {name + ".json" for name in entries}
    saved = {name for name, job in entries.items() if job[-1].startswith("prior_")}
    allowed.update(f"values/{name}.npz" for name in saved)
    with tarfile.open(BUNDLE, "r:xz") as archive:
        members = archive.getmembers()
        require(
            len(members) == len(allowed) == 252
            and {m.name for m in members} == allowed
            and all(m.isfile() and m.size <= 4_000_000 for m in members),
            "Wrong pilot file roster",
        )
        archive.extractall(root, filter="data")
    out = root / "rebuilt"
    pilots.collect(root, out)
    for f in ("pilots.csv", "width.csv", "pilots.json"):
        require(sha(out / f) == sha(PUBLIC / f), f"Changed derived file {f}")
    plan = json.loads((PUBLIC / "pilot_sources.json").read_bytes())
    sources = {a["source"] for a in plan["stages"]}
    metadata = json.loads((PUBLIC / "pilots.json").read_bytes())
    require(
        len(sources) == 7 and set(metadata["source_counts"]) == sources,
        "Unrecorded source",
    )
    # Each comparator shares the same public factual digest, scale and
    # population target. The earlier 180 records lack per-patient arrays.
    seen = {}
    for name, (key, draw, extra, method) in entries.items():
        r = json.loads((root / (name + ".json")).read_bytes())
        if (key, draw, extra) not in seen:
            if key in dev.WIDE:
                s, t = dev.width_truth(key, draw, extra)
            else:
                s, t = dev._public_draw(key, draw, extra)
            seen[key, draw, extra] = s, t
        s, t = seen[key, draw, extra]
        require(s.input_digest() == r["input"], f"Factual source changed for {name}")
        np.testing.assert_allclose(
            [r["target"], r["true_sd"], r["scale"]],
            [t.ate_pop, np.std(t.cate_q), t.outcome_scale],
            rtol=1e-12,
            atol=1e-12,
        )
        if not r["withheld"]:
            np.testing.assert_allclose(
                r["mean_error"],
                abs(r["ate"] - t.ate_pop) / t.outcome_scale,
                rtol=1e-12,
                atol=1e-12,
            )
            require(
                r["hit"] == bool(r["low"] <= t.ate_pop <= r["high"]),
                "Changed interval hit",
            )
        require(
            bool(r.get("file_sha256")) == (name in saved), "Pilot record type changed"
        )
        if name in saved:
            _replay(root, name, s, t, r)
    print(
        f"{len(entries)} records, {len(seen)} inputs, {len(saved)} saved predictions and three published files verified"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack",
        type=Path,
        help="One-time packaging from the original pilot work directory",
    )
    args = parser.parse_args()
    if args.pack:
        pack(args.pack)
    with TemporaryDirectory() as dest:
        verify(Path(dest))
