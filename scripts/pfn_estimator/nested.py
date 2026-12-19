"""Exploratory context-size experiment on new randomized incomplete-record studies."""

import argparse
import fcntl
import json
import time
from itertools import count
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.unified_challenge import clinical_studies
from scripts.pfn_v5_pilot import disable_cudnn_attention

from .analyze import (
    CORE,
    ENDPOINTS,
    METRICS,
    MOMENTS,
    SCALE,
    contrast_weights,
    contrasts,
    read,
    summarize,
    validate_moments,
    write,
)
from .compare import ordered_jobs
from .evaluate import fingerprint, report_case
from .run import SEEDS, VARIANTS, digest_file, model_for

FORMS = ("main", "pair", "threshold", "smooth")
LINKS = ("rd", "rr", "odds")
WIDTHS = (32, 500)
LAWS = ("zero", "reversal")
SIZES = (1280, 5000)


def populations():
    """Pick labels before observing responses. The parameter RNG is independent of N."""
    cells = {}
    for seed in count(17766277):
        if seed % 3 != 1:
            continue
        first = next(clinical_studies(seed, 64, 8, randomized=True, widths=(32,)))
        a = FORMS.index(first["modifier_form"])
        b = LINKS.index(first["binary_link"])
        for w, p in enumerate(WIDTHS):
            if (seed // 3) % 3 == (a + b + w) % 3:
                cells.setdefault(
                    (a, b, w),
                    {
                        "seed": seed,
                        "p": p,
                        "form": FORMS[a],
                        "link": LINKS[b],
                        "sign": (-1) ** (a + b + w),
                        "baseline": (seed // 3) % 3,
                    },
                )
        if len(cells) == 24:
            return [cells[k] for k in sorted(cells)]


def cases(plan):
    for spec in plan:
        studies = clinical_studies(
            spec["seed"],
            5000,
            128,
            randomized=True,
            widths=(spec["p"],),
            sign=spec["sign"],
        )
        for s in studies:
            if s["law"] not in LAWS:
                continue
            ot = s["endpoint"]
            if s["modifier_form"] != spec["form"] or (
                ot == "binary" and s["binary_link"] != spec["link"]
            ):
                raise ValueError("generator parameter labels changed")
            for n in SIZES:
                x = np.concatenate([s["X"][:n], s["X"][5000:]])
                meta = dict(spec, ot=ot, law=s["law"], obs=0, panel="nested", n=n)
                yield (
                    meta,
                    (
                        x,
                        s["t"][:n],
                        s["y"][:n],
                        s["event"][:n] if s["event"] is not None else None,
                        s["true_y0"][5000:],
                        s["true_ite"][5000:],
                        1.0,
                    ),
                )


def prepare(path):
    plan = populations()
    digests = [fingerprint(data) for meta, data in cases(plan)]
    if len(digests) != 288 or len(set(digests)) != 288:
        raise ValueError("wrong number of distinct cases")
    payload = json.dumps({"populations": plan, "sha": digests}, indent=2) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("context panel changed")
    path.write_text(payload)
    print("context manifest", digest_file(path))


def score(root, seeds, variants, device):
    manifest = json.loads((root / "nested.json").read_text())
    for s, name in ordered_jobs(seeds, variants):
        folder = root / str(s) / name
        weights = folder / "research.pt"
        out = folder / "nested.jsonl"
        with (folder / ".nested.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            if (
                digest_file(weights)
                != json.loads((folder / "evaluation.json").read_text())["weights"]
            ):
                raise ValueError("fit has changed since primary scoring")
            m = model_for(
                torch.load(weights, map_location="cpu", weights_only=False),
                name,
                device,
            ).eval()
            tmp = out.with_suffix(".tmp")
            start = time.monotonic()
            with tmp.open("w") as f:
                for i, ((meta, data), sha) in enumerate(
                    zip(cases(manifest["populations"]), manifest["sha"], strict=True)
                ):
                    row = report_case(m, meta, data)
                    if row["sha"] != sha:
                        raise ValueError("nested case changed")
                    f.write(
                        json.dumps(row, default=lambda x: x.item(), allow_nan=False)
                        + "\n"
                    )
                    if (i + 1) % 24 == 0:
                        f.flush()
                        print(
                            s,
                            name,
                            i + 1,
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )
            tmp.replace(out)
            del m


def grid(root, seeds, variants):
    plan = json.loads((root / "nested.json").read_text())
    if len(plan["populations"]) != 24 or len(plan["sha"]) != 288:
        raise ValueError("incomplete nested plan")
    index = {r["seed"]: j for j, r in enumerate(plan["populations"])}
    values = np.full((len(seeds), len(variants), 3, 2, 2, 24, 10), np.nan)
    for a, s in enumerate(seeds):
        for b, name in enumerate(variants):
            rows = read(root / str(s) / name / "nested.jsonl")
            if [row["sha"] for row in rows] != plan["sha"]:
                raise ValueError("unpaired data")
            m = np.array([[row[k] for k in MOMENTS] for row in rows])
            validate_moments(m)
            for r, v in zip(rows, m, strict=True):
                j = index[r["seed"]]
                if any(r[k] != v for k, v in plan["populations"][j].items()):
                    raise ValueError("inconsistent population")
                key = (
                    a,
                    b,
                    ENDPOINTS.index(r["ot"]),
                    LAWS.index(r["law"]),
                    SIZES.index(r["n"]),
                    j,
                )
                values[key] = np.r_[v, (v[3] - v[4]) ** 2, v[4] ** 2]
    if not np.isfinite(values).all():
        raise ValueError("incomplete or nonfinite grid")
    for k in (4, 6):
        oracle = values[..., k]
        # Same true effects for both context sizes, across all fits.
        np.testing.assert_allclose(
            oracle, np.broadcast_to(oracle[:1, :1, :, :, :1, :], oracle.shape)
        )
    return values, plan["populations"]


def analysis(root, seeds, variants):
    x, plan = grid(root, seeds, variants)
    weights = contrast_weights(variants)
    groups = {"all": np.ones(24, dtype=bool)}
    for k, levels in (("form", FORMS), ("p", WIDTHS)):
        for level in levels:
            groups[str(level)] = np.array([s[k] == level for s in plan])
    result = []
    paired = []
    draws = (
        np.random.default_rng(1846).multinomial(24, np.full(24, 1 / 24), size=5000) / 24
    )
    for a, ot in enumerate(ENDPOINTS):
        for b, law in enumerate(LAWS):
            y = x[:, :, a, b]  # sequence, variant, size, population, moment
            units = SCALE[ot]
            for group, keep in groups.items():
                per = y[:, :, :, keep, :].mean(axis=3)
                totals = np.concatenate([per, per.mean(0, keepdims=True)])
                table = summarize(totals, units)
                for i, s in enumerate([*seeds, "pooled"]):
                    for j, v in enumerate(variants):
                        for k, n in enumerate(SIZES):
                            result.append(
                                dict(
                                    ot=ot,
                                    law=law,
                                    group=group,
                                    populations=int(keep.sum()),
                                    train=s,
                                    variant=v,
                                    n=n,
                                    **dict(zip(METRICS, table[i, j, k], strict=True)),
                                )
                            )
            # Pool within populations before resampling paired context sizes.
            samples = np.einsum("bp,vnpd->bvnd", draws, y.mean(0))
            per = y.mean(3)
            joined = np.concatenate([per.mean(0, keepdims=True), per, samples], axis=0)
            changes = {}
            scores = summarize(joined, units)
            for j, v in enumerate(variants):
                changes[v, "larger-smaller"] = scores[:, j, 1] - scores[:, j, 0]
            if weights:
                diffs = [contrasts(joined[:, :, k], units, weights) for k in range(2)]
                for j, v in enumerate(weights):
                    for k, n in enumerate(SIZES):
                        changes[v, str(n)] = diffs[k][:, j]
                    changes[v, "larger-smaller"] = diffs[1][:, j] - diffs[0][:, j]
            for (name, setting), rows in changes.items():
                for key in CORE:
                    z = rows[:, METRICS.index(key)]
                    if not np.isfinite(z[0]):
                        continue
                    boot = z[1 + len(seeds) :]
                    lo, hi = (
                        np.quantile(boot, [0.025, 0.975])
                        if np.isfinite(boot).all()
                        else (None, None)
                    )
                    paired.append(
                        dict(
                            ot=ot,
                            law=law,
                            contrast=name,
                            setting=setting,
                            metric=key,
                            difference=z[0],
                            lower=lo,
                            upper=hi,
                            **{"d" + str(s): z[1 + i] for i, s in enumerate(seeds)},
                        )
                    )
    dest = root / "analysis"
    dest.mkdir(exist_ok=True)
    write(dest / "nested.csv", result)
    write(dest / "nested_paired.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["plan", "score", "summary"])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.stage == "plan":
        prepare(a.root / "nested.json")
    elif a.stage == "score":
        disable_cudnn_attention()
        torch.set_num_threads(1)
        score(a.root, a.seeds, a.variants, a.device)
    else:
        analysis(a.root, a.seeds, a.variants)
