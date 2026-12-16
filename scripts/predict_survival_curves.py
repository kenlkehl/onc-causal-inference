"""Output paired survival curves for a disjoint query table. Research pilot only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from oci.tabular_pfn.cli import ORACLE_COLUMN_PREFIXES
from oci.tabular_pfn.intervals import (
    BootstrapCI,
    add_ci_arguments,
    append_intervals,
    ci_from_args,
    paired_intervals,
)
from oci.tabular_pfn.outcomes import reserved_feature_columns
from oci.tabular_pfn.preprocessing import TabularPreprocessor, read_tabular_file
from oci.tabular_pfn.survival_curve import (
    DAYS_PER_UNIT,
    ENDS,
    LANDMARKS,
    CurveInputs,
    CurvePilotPFN,
    as_days,
)
from scripts.pilot_survival_curves import load_head
from scripts.prepare_survival_curves import digest, load_backbone, set_device


def _table(path: Path, id_col: str):
    if path.suffix.lower() in (".csv", ".tsv"):
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        return pcsv.read_csv(
            path,
            parse_options=pcsv.ParseOptions(delimiter=delimiter),
            convert_options=pcsv.ConvertOptions(column_types={id_col: pa.string()}),
        )
    return read_tabular_file(path)


def _ids(table, col):
    if col not in table.column_names:
        raise ValueError(f"Missing patient ID {col}")
    raw = table[col].to_pylist()
    ids = [str(s).strip() for s in raw]
    if (
        not ids
        or any(s is None or str(s).strip().lower() in ("", "nan") for s in raw)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Use unique nonempty IDs for both tables")
    return ids


def from_tables(
    cfg,
    context,
    queries,
    features,
    time_unit,
    *,
    id_col="patient_id",
    treatment_col="treatment_indicator",
    time_col="event_time",
    event_col="event_indicator",
):
    """Explicit baseline features only, with encoding fit on context patients."""
    labels = {id_col, treatment_col, time_col, event_col}
    if len(labels) != 4 or labels - set(context.column_names):
        raise ValueError(
            "Context requires distinct ID, treatment, time, and event columns"
        )
    if not features or len(set(features)) != len(features):
        raise ValueError("Supply distinct pretreatment features")
    banned = reserved_feature_columns(
        id_col, treatment_col, "outcome_indicator", time_col, event_col
    )
    banned = {name.casefold() for name in banned}
    if any(
        col.casefold() in banned or col.casefold().startswith(ORACLE_COLUMN_PREFIXES)
        for col in features
    ):
        raise ValueError(
            "Do not use identifiers, outcomes or simulator truth as predictors"
        )
    for table in (context, queries):
        if len(table.column_names) != len(set(table.column_names)) or set(
            features
        ) - set(table.column_names):
            raise ValueError(
                "Tables need unique column names and the same requested features"
            )
    ids = _ids(queries, id_col)
    if set(ids).intersection(_ids(context, id_col)):
        raise ValueError("Context and query patient IDs must be disjoint")
    return ids, _encode(
        cfg, context, queries, features, time_unit, treatment_col, time_col, event_col
    )


def _encode(
    cfg, context, queries, features, time_unit, treatment_col, time_col, event_col
):
    # Original IDs are checked before sampling. Duplicated context rows are
    # intentional in bootstrap draws and are never checked as new patients.
    pp = TabularPreprocessor.for_model_config(cfg)
    x, m = pp.fit_transform(context, list(features))
    q, mq = pp.transform(queries)
    a = np.asarray(context[treatment_col].to_pylist(), dtype=float)
    u = as_days(context[time_col].to_pylist(), time_unit)
    d = np.asarray(context[event_col].to_pylist(), dtype=float)
    return CurveInputs(x, a, u, d, q, m, mq).checked()


def as_table(ids, result):
    """One row per query patient and requested landmark. Treatment 1 minus 0."""
    h = result.days.detach().cpu().numpy()
    n = len(ids)
    if result.survival.shape != (n, 2, len(h)):
        raise ValueError("Query predictions do not match the ID vector")
    count = result.at_risk.cpu().numpy()
    outside = result.extrapolated.cpu().numpy()

    def flat(values):
        return values.detach().cpu().numpy().ravel()

    return pa.table(
        {
            "patient_id": np.repeat(ids, len(h)).tolist(),
            "horizon_days": np.tile(h, n),
            "survival_0": flat(result.survival[:, 0]),
            "survival_1": flat(result.survival[:, 1]),
            "survival_difference_pp": flat(100.0 * result.survival_difference),
            "rmst_0_days": flat(result.restricted_mean[:, 0]),
            "rmst_1_days": flat(result.restricted_mean[:, 1]),
            "rmst_difference_days": flat(result.days_gained),
            "at_risk_0": np.tile(count[0], n),
            "at_risk_1": np.tile(count[1], n),
            "thin_followup": np.tile((count < 10).any(0), n),
            "extrapolation_0": np.tile(outside[0], n),
            "extrapolation_1": np.tile(outside[1], n),
        }
    )


def curve_intervals(
    model: CurvePilotPFN,
    data: CurveInputs,
    pred,
    ci: BootstrapCI,
    *,
    encode_sample=None,
):
    """Pointwise arm and effect intervals at the requested times, plus optional bands.

    Pass a callback that re-encodes sampled raw rows for data-dependent features.
    Array inputs otherwise assume a fixed feature representation.
    """

    def numpy(tensor):
        return tensor.detach().cpu().numpy()

    def values(result):
        return np.stack(
            [numpy(result.survival), numpy(result.restricted_mean)], axis=-1
        )

    c = data.checked()
    days = numpy(pred.days)

    def predict_rows(rows):
        if encode_sample is None:
            sample = CurveInputs(
                c.x[rows],
                c.treatment[rows],
                c.days[rows],
                c.event[rows],
                c.query,
                c.missing[rows],
                c.query_missing,
            )
        else:
            sample = encode_sample(rows)
        return values(model.predict_curve(sample, days))

    return paired_intervals(
        c.treatment,
        values(pred),
        predict_rows,
        ci,
        outcome="curve",
        days=days,
        at_risk=numpy(pred.at_risk),
    )


def predict(args):
    if args.output.exists():
        raise FileExistsError("Choose a new prediction file")
    if args.output.suffix.lower() not in (".csv", ".parquet"):
        raise ValueError("Use a .csv or .parquet destination")
    if args.landmarks is None and args.landmark_unit != "days":
        raise ValueError("Specify --landmarks when changing landmark units")
    days = as_days(
        args.landmarks if args.landmarks is not None else LANDMARKS, args.landmark_unit
    )
    if not np.all((days > 0) & (days <= ENDS[-1])):
        raise ValueError(f"Use distinct positive landmarks up to {ENDS[-1]} days")
    # The curve decoder operates in float32. Do not silently emit duplicate
    # time points or a time of zero after conversion to the model's units.
    days = days.astype(np.float32)
    if len(np.unique(days)) != len(days) or np.any(days <= 0):
        raise ValueError("Use distinct positive landmarks at the model's time precision")
    ci = ci_from_args(args)
    head, _ = load_head(args.checkpoint, digest(args.backbone), args.device)
    model = CurvePilotPFN(load_backbone(args.backbone, args.device), head).eval()
    context = _table(args.context, args.id_col)
    queries = _table(args.queries, args.id_col)
    ids, data = from_tables(
        model.backbone.cfg,
        context,
        queries,
        args.features,
        args.time_unit,
        id_col=args.id_col,
        treatment_col=args.treatment_col,
        time_col=args.time_col,
        event_col=args.event_col,
    )
    pred = model.predict_curve(data, days)
    table = as_table(ids, pred)
    if ci is not None:

        def encode_sample(rows):
            return _encode(
                model.backbone.cfg,
                context.take(rows),
                queries,
                args.features,
                args.time_unit,
                args.treatment_col,
                args.time_col,
                args.event_col,
            )

        bounds = curve_intervals(model, data, pred, ci, encode_sample=encode_sample)
        table = append_intervals(table, ci, bounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        pcsv.write_csv(table, args.output)
    else:
        pq.write_table(table, args.output)
    print(
        "Research pilot. Rows",
        len(table),
        "patients",
        len(ids),
        "landmarks beyond follow-up in either arm",
        int(pred.extrapolated.any(0).sum()),
        "landmarks with fewer than 10 at risk in either arm",
        int((pred.at_risk < 10).any(0).sum()),
    )
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("backbone", "checkpoint", "context", "queries", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--features",
        nargs="+",
        required=True,
        help="Pretreatment columns shared across tables",
    )
    p.add_argument("--id-col", default="patient_id")
    p.add_argument("--treatment-col", default="treatment_indicator")
    p.add_argument("--time-col", default="event_time")
    p.add_argument("--event-col", default="event_indicator")
    p.add_argument("--time-unit", choices=tuple(DAYS_PER_UNIT), required=True)
    p.add_argument("--landmarks", type=float, nargs="+")
    p.add_argument("--landmark-unit", choices=tuple(DAYS_PER_UNIT), default="days")
    p.add_argument("--device", default="cpu")
    p.add_argument("--gpu-memory", type=float, default=0.12)
    add_ci_arguments(p, curves=True)
    args = p.parse_args()
    set_device(args.device, args.gpu_memory)
    predict(args)


if __name__ == "__main__":
    main()
