"""New factual studies on histories from Stream C training cancers only.

No component fits the transformation on a scored disease family. The
recorded covariates supply the counterfactual scoring definition. A model
receives only the measurements for its specified view.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .history import CHECK, DEVELOP, cohorts

# Fixed across patients, populations and mechanisms, including those in which
# several (or all) of these variables play no role.
BASIC = ("age", "male", "ecog", "creatinine", "hemoglobin", "albumin", "platelets", "diabetes")
VIEWS = ("table", "text", "history", "combined", "documented")
LAWS = ("null", "constant", "response", "selection", "temporal")


def load(i, split, root=Path("lab/rich_arrays"), features=Path("lab/history")):
    if split not in ("notes_develop", "notes_check"):
        raise ValueError("unrecognized partition")
    meta, _, _, groups = cohorts(root)
    check = split == "notes_check"
    key = (CHECK if check else DEVELOP)[i]
    rows = groups[key]
    notes = np.load(features / "note_projection.npy", mmap_mode="r")[rows].copy()
    events = np.load(features / "event_projection.npy", mmap_mode="r")[rows].copy()
    recorded = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, :70].copy()
    cols = meta["documented_columns"][:70]
    return key, notes, events, recorded, cols


def views(notes, events, raw, cols):
    table = raw[:, [cols.index(k) for k in BASIC]]
    fusion = (notes + events) / 2.0
    return {
        "table": (table, 0),
        "text": (notes, 32),
        "history": (fusion, 32),
        "combined": (np.column_stack([table, fusion]), 32),
        "documented": (raw, 0),
    }


def measurements(key, raw, cols, root=Path("lab/rich_arrays"), features=Path("lab/history")):
    _, _, _, groups = cohorts(root)
    rows = groups[key]
    text = np.load(features / "text_proxy.npy", mmap_mode="r")[rows].copy()
    history = np.load(features / "history_proxy.npy", mmap_mode="r")[rows].copy()
    basic = [cols.index(k) for k in BASIC]
    augmented = history.copy()
    augmented[:, basic] = raw[:, basic]
    return {
        "measured_text": (text, 0),
        "measured_history": (history, 0),
        "measured_combined": (augmented, 0),
    }


def learned(key, raw, cols, encoders, root=Path("lab/rich_arrays"), features=Path("lab/history")):
    _, _, _, groups = cohorts(root)
    rows = groups[key]
    out = {}
    for name, combined, distributed in encoders:
        z = np.load(features / (name + ".npy"), mmap_mode="r")[rows].astype(float)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite features")
        x = np.column_stack([raw[:, [cols.index(k) for k in BASIC]], z]) if combined else z
        label = name + ("_plus" if combined else "") + ("" if distributed else "_axis")
        out[label] = (x, z.shape[1] if distributed else 0)
    return out


def studies(name, i):
    key, notes, events, raw, cols = load(i, "notes_develop")
    if name == "notes_develop":
        values = views(notes, events, raw, cols)
    elif name == "notes_proxies":
        values = measurements(key, raw, cols)
    elif name in {"notes_neural", "notes_blend", "notes_tokens"}:
        encoders = {
            "notes_neural": ("ssl", "aux"),
            "notes_blend": ("joint", "lex_joint"),
            "notes_tokens": ("lex_ssl", "lex_aux"),
        }[name]
        values = learned(key, raw, cols, [(encoder, False, True) for encoder in encoders])
    elif name in {"notes_discovery", "notes_direction", "notes_pure"}:
        encoders = {
            "notes_discovery": (
                "lex_aux",
                "lex_aux_tasks_logcosh",
                "lex_aux_words_logcosh",
                "lex_ssl_words_logcosh",
            ),
            "notes_direction": (
                "lex_aux_tasks_fourth",
                "lex_aux_tasks_polar",
                "lex_aux_words_fourth",
                "lex_aux_words_polar",
            ),
            "notes_pure": ("lex_ssl", "lex_ssl_words_fourth", "lex_ssl_words_polar"),
        }[name]
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_richer":
        encoders = ("raw64_tasks_logcosh", "raw64_words_logcosh", "pure64ssl_words_logcosh")
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_sparse":
        encoders = ("single64_words_logcosh", "raw64_tasks_fourth", "pure64ssl_words_fourth")
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_repeat":
        encoders = (
            "repeat_0.12_64_logcosh",
            "repeat_1.2_64_logcosh",
            "repeat_0.12_96_logcosh",
            "repeat_1.2_96_logcosh",
        )
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_mix":
        encoders = (
            "raw64_tasks_mixture",
            "raw64_words_mixture",
            "lex_aux_tasks_mixture",
            "pure64ssl_words_mixture",
        )
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_denoise":
        encoders = (
            "denoise64_words_logcosh",
            "denoise64_words_fourth",
            "plain96_words_logcosh",
            "plain96_words_fourth",
        )
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    elif name == "notes_next":
        values = {
            k: v for k, v in views(notes, events, raw, cols).items() if k in {"table", "documented"}
        }
        values.update(
            learned(
                key,
                raw,
                cols,
                [
                    (e, f, False)
                    for e in ("raw64_tasks_fourth", "denoise64_words_logcosh")
                    for f in (False, True)
                ],
            )
        )
    elif name == "notes_more":
        encoders = [
            "balance80_words_logcosh",
            "balance96_words_logcosh",
            "events64_words_logcosh",
            "events96_events_logcosh",
            "raw96_tasks_logcosh",
            "raw128_tasks_logcosh",
            "single96_words_logcosh",
            "assisted96_tasks_logcosh",
            "fused_logcosh",
        ]
        values = learned(key, raw, cols, [(encoder, False, False) for encoder in encoders])
    else:
        raise ValueError("use the separate assessment protocol after freezing weights")

    def r(k):
        return raw[:, cols.index(k)]

    n = 4096
    q = 512

    def centered(x):
        return np.clip((x - x.mean()) / max(x.std(), 1.0e-5), -2.5, 2.5)

    age = centered(r("age"))
    f = centered(np.log1p(r("frailty_count")))
    kidney = centered(np.log(r("creatinine").clip(0.1)))
    call = centered(np.log1p(r("triage_call_count_90")))
    trend = centered(r("weight_change_180"))
    social = centered(r("ses_barrier_score"))
    perf = centered(r("ecog"))
    alb = centered(r("albumin"))
    risk = 0.46 * perf - 0.45 * alb + 0.41 * f - 0.29 * trend + 0.37 * call
    selection = 0.35 * age + 0.44 * perf - 0.4 * alb + 0.45 * social + 0.6 * call - 0.55 * trend
    for j, law in enumerate(LAWS):
        rng = np.random.default_rng([72552, i, j])
        patients = rng.permutation(len(notes))[: n + q]
        c, k = patients[:n], patients[n:]
        signal = 2 * np.tanh(0.47 * centered(perf * kidney))
        obs = law != "response"
        contrast = 0.0 * risk
        if law == "constant":
            contrast += rng.choice([-1, 1]) * rng.uniform(0.4, 1.1)
        if law in ("response", "selection"):
            contrast += 0.17 + signal * rng.uniform(0.6, 1.25)
        if law == "temporal":
            contrast += 0.28 + 0.95 * np.tanh(trend * call * social)
        a = rng.random(n) < expit(rng.uniform(-0.8, 0.8) + (selection[c] if obs else 0.0))
        wi = range(n), a.astype(int)
        eta = risk[:, None] + rng.uniform(-1.2, 1.2)
        delta = contrast[:, None] * (np.arange(2) - rng.uniform(0.0, 1.0))
        for endpoint in ENDPOINTS:
            event = horizon = None
            unit = 1.0
            if endpoint == "binary":
                arms = expit(eta + delta)
                y = rng.random(n) < arms[c][wi]
            elif endpoint == "continuous":
                unit = rng.uniform(1.0, 4.0)
                arms = 12.0 + unit * (eta + 0.6 * delta)
                y = arms[c][wi] + unit * rng.normal(size=n)
            else:
                unit = horizon = 730.0
                scale = np.exp(-0.6 * eta + delta)
                arms = horizon * scale * (-np.expm1(-1.0 / scale))
                time = rng.exponential(scale=scale[c][wi])
                stop = np.minimum(1.0, rng.exponential(scale=np.where(a, 1.9, 3.2)))
                y = horizon * np.minimum(time, stop)
                event = time <= stop
            if not np.isfinite(arms).all():
                raise ValueError("missing generator values")
            for view, (x, embedded) in values.items():
                info = {
                    "ot": endpoint,
                    "law": law,
                    "obs": int(obs),
                    "view": view,
                    "seed": i,
                    "cohort": key,
                    "n": n,
                    "p": x.shape[1],
                }
                yield Example(
                    Study(x[c], a, y, x[k], endpoint, event, horizon, embedded), arms[k], unit, info
                )
