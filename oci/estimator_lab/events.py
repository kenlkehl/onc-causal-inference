"""Flatten dated events from the Stream C schema without a list of clinical variables."""

from collections import defaultdict
from math import exp, isfinite, log1p


def observations(row):
    """Yield (channel, day, value), retaining source units and coding systems."""
    for modality in ("labs", "vitals", "pros", "encounters"):
        for record in row.get(modality) or ():
            day = record["day_from_index"]
            if day is None or not isfinite(day) or day > 0:
                raise ValueError("missing or post-index event date")
            if modality == "vitals":
                for k, v in record.items():
                    if k not in {"day_from_index", "delta_years"} and v is not None:
                        yield ("v", k), day, float(v)
            elif modality == "labs":
                for item in record.get("results") or ():
                    v = item.get("value")
                    if v is not None:
                        yield ("l", item["component"], item.get("unit") or ""), day, float(v)
            elif modality == "pros":
                for item in record.get("responses") or ():
                    v = item.get("score")
                    if v is not None:
                        yield (
                            ("p", record["instrument"], item["symptom"], item["attribute"]),
                            day,
                            float(v),
                        )
            else:
                yield ("setting", record["setting"]), day, None
                for kind in ("icd10cm", "cpt"):
                    for code in record.get(kind) or ():
                        yield (kind, code), day, None


def describe(row):
    """Apply the same time summaries to every series, regardless of its code."""
    traces = defaultdict(list)
    for key, day, val in observations(row):
        if val is not None and not isfinite(val):
            raise ValueError("nonfinite observation")
        traces[key].append((day, val))
    result = {}
    for key, data in traces.items():
        data.sort(key=lambda z: z[0])
        days, vals = zip(*data, strict=True)
        count = len(days)
        result[key + ("count",)] = log1p(count)
        result[key + ("recent",)] = log1p(sum(exp(d / 60.0) for d in days))
        result[key + ("age",)] = log1p(-days[-1])
        if vals[-1] is None:
            continue
        avg = sum(vals) / count
        result[key + ("last",)] = vals[-1]
        result[key + ("mean",)] = avg
        if count > 1:
            result[key + ("min",)] = min(vals)
            result[key + ("max",)] = max(vals)
            result[key + ("change",)] = vals[-1] - vals[0]
            result[key + ("sd",)] = (sum((v - avg) ** 2 for v in vals) / count) ** 0.5
            t = sum(days) / count
            var = sum((d - t) ** 2 for d in days)
            if var:
                result[key + ("slope",)] = sum((d - t) * (v - avg) for d, v in data) / var
    return result
