"""Secondary analysis of frozen combination rules on reserved synthetic patients.

Every reader in the primary comparison uses the reference model. Reuse its
per-study predictions for separate questions about the weighting rule.
The prediction function cannot access scoring labels, study names or laws.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.representation_lab import calibration

from . import metrics, projection_check, reader_summary
from . import reader_trials as sim
from .confirm_models import digest
from .development import Example


def selection(folder, base, plan, *, group_device=None):
    models, hashes = projection_check.variants(folder, base)
    names = [str(x) for x in models["reference"]["names"]]
    if len(set(names)) != len(names) or set(names) & (
        set(models) | {"equal", "unshrunk"}
    ):
        raise ValueError("ambiguous component")
    meta = {
        "models": hashes,
        "components": names,
        "readers": sorted(
            {"large", "both", "documented", plan["text"], plan["combined"]}
        ),
        "methods": [*models, "unshrunk", "equal", *names],
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(projection_check.__file__),
                Path(__file__).with_name("shrink.py"),
                Path(calibration.__file__),
            ]
        },
    }
    if group_device:
        from . import shape_blend

        if set(meta["methods"]) & set(shape_blend.NAMES):
            raise ValueError("conflicting predictor names")
        meta["group_comparison"] = shape_blend.protocol(group_device)
        meta["methods"].extend(shape_blend.NAMES)
    return models, meta


def predict(study, models, *, group_device=None):
    """Identical bank, ordering and support requirement to network.predict."""
    ref = models["reference"]
    names, build = network.predictors(ref["format"])
    if any(
        tuple(m["names"]) != names or str(m["format"]) != str(ref["format"])
        for m in models.values()
    ):
        raise ValueError("different prediction algorithm")
    bank = build(study)
    if not all(bank.support):
        raise ValueError("unsupported follow-up")
    m = ref.copy()
    for k in ("evidence_scale", "residual_check", "overlap_adjustment", "wide_only"):
        m.pop(k, None)
    predictions = projection_check.evaluate(study, bank, {**models, "unshrunk": m})
    weights = np.full((4, len(names)), 1.0 / len(names))
    predictions["equal"] = network.combine(study, bank, weights)
    for j, name in enumerate(names):
        # Use the same four-channel reconstruction and clipping for individuals.
        weights.fill(0.0)
        weights[:, j] = 1.0
        predictions[name] = network.combine(study, bank, weights)
    if group_device:
        from . import shape_blend

        predictions.update(
            shape_blend.predict(
                study, bank, ref, predictions["reference"], device=group_device
            )
        )
    return predictions


def results(study, models, target, unit, *, group_device=None):
    output = predict(study, models, group_device=group_device)
    comparison = Example(study, target, unit, {})
    return {k: metrics.score(v, comparison) for k, v in output.items()}


def verify(primary, extra, meta):
    if set(extra) != (set(primary) & set(meta["readers"])):
        raise ValueError("missing secondary reader")
    for key, scores in extra.items():
        if scores.get("reference") != primary[key] or set(scores) != set(
            meta["methods"]
        ):
            raise ValueError("inconsistent secondary comparison")
        for row in scores.values():
            if (
                set(row) != set(primary[key])
                or not np.isfinite(list(row.values())).all()
            ):
                raise ValueError("wrong scores")
            for t in "ctd":
                if not np.isclose(
                    row[t + "var"], primary[key][t + "var"], rtol=1.0e-9, atol=1.0e-10
                ):
                    raise ValueError("different study target")
                if not np.isclose(
                    row[t + "mse"],
                    row[t + "cmse"] + row[t + "ave"],
                    rtol=1.0e-9,
                    atol=1.0e-10,
                ):
                    raise ValueError("wrong squared error decomposition")


def report(a, protocol, path_for):
    import pandas as pd

    # The main report has already checked identity, completeness, support,
    # question definitions, paired policies and score arithmetic.
    meta = protocol["secondary"]
    records = []
    for i, r, law, policy, ot in product(
        range(len(protocol["groups"])),
        range(sim.REPEATS),
        sim.LAWS,
        sim.POLICIES,
        sim.ENDPOINTS,
    ):
        block = json.loads(path_for(a, i, r, law, policy, ot).read_text())
        extra = block.get("secondary", {})
        verify(block["scores"], extra, meta)
        labels = block["spec"]["labels"]
        for reader, scores in extra.items():
            for method, row in scores.items():
                records.append(
                    {
                        "reader": reader,
                        "method": method,
                        "cohort": protocol["groups"][i],
                        "repeat": r,
                        "law": law,
                        "policy": policy,
                        "ot": ot,
                        "constant": labels["variation"] < 1.0e-7,
                        **row,
                    }
                )
    df = pd.DataFrame(records)
    dest = a.report / "combination"
    save(dest, df)
    save(a.report / "eligible/combination", reader_summary.eligible(df))


def save(dest, df):
    import pandas as pd

    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / "cases.csv", index=False)
    group = ["reader", "method", "ot"]
    metrics.summary(df, group).to_csv(dest / "overall.csv", index=False)
    for key in ("cohort", "constant", "law", "policy"):
        metrics.summary(df, [*group, key]).to_csv(dest / (key + ".csv"), index=False)
    omissions = []
    for site in sorted(df.cohort.unique()):
        omissions.append(
            metrics.summary(df[df.cohort != site], group).assign(omitted=site)
        )
    pd.concat(omissions).to_csv(dest / "omit.csv", index=False)
