"""Score frozen held-out chunk rankings against evaluation-only chunk labels.

Order of operations: hash every job output (rankings, summaries, parameters), write the
hashes, check that every job ran the same code, build the inner-CV temperature choice
(``lme_tuned``) from the frozen summaries, and only then read the labels.

Empty-list policy (fixed before any result): every budget k has denominator k. A
selected-query list that is empty because LASSO kept no query (or inner CV chose the
null model) scores 0 hits: P@k = R@k = lift = coverage = 0; PR-AUC and AP are undefined.
Paired comparisons count such runs as 0 hits; a pair is skipped only when an arm was
not run for that fold/repeat (e.g. ``original_m10`` exists for repeat 0 only).

Several results directories may come from different code versions (e.g. the DINA + LASSO
study and the later no-LASSO follow-up); each directory must be internally consistent, and
every version is recorded. A list present in several directories (``init``,
``original_m10``) is taken whole from the first directory given.

Writes fold_metrics.csv, paired_differences.csv, metric_paired_differences.csv,
excess_dina_loss.csv, query_identity.csv, query_redundancy.csv, temperature_inner_cv.csv,
top50_consistency.csv, heldout_chunk_ranking.parquet (top 100 per list, with text and
labels), fit_summaries.csv, frozen_artifact_hashes.json, study_config.json,
query_parameters.npz, and paired_comparison.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

BUDGETS = (20, 50, 100)
KEYS = ["cohort", "outer_fold", "repeat", "arm", "variant"]
TEMPERATURE_ARMS = ("lme_0.02", "lme_0.05", "lme_0.10")
PRIMARY = "max/selected:lme_0.05/selected"
DEFAULT_PAIRS = ",".join([
    PRIMARY,                                                    # primary endpoint
    "max/all:lme_0.05/all",                                     # same, without LASSO selection
    "max/selected:lme_tuned/selected",                          # T chosen by inner-CV DINA loss
    "max/all:max/selected", "lme_0.05/all:lme_0.05/selected",   # LASSO selected vs all queries
    "init/all:max/selected", "init/all:lme_0.05/selected",      # untrained Q0
    "original_m10/all:max/selected", "original_m10/all:lme_0.05/selected",  # production bank
    "lme_0.05/selected:lme_0.02/selected", "lme_0.05/selected:lme_0.10/selected",  # descriptive only
])
DESCRIPTIVE_ONLY = {"lme_0.05/selected:lme_0.02/selected", "lme_0.05/selected:lme_0.10/selected"}
# No-LASSO follow-up (README, fixed before its runs): DINA with lambda = 0, all-query lists.
NOLASSO_ARMS = ("l0-max", "l0-lme_0.05")
NOLASSO_PRIMARY_METRIC = "macro_enrich@50"
MATERIAL_MACRO_ENRICH = 0.10   # material gain over the paired Q0/all list
LOSS_MARGIN = 0.002            # held-out DINA loss minus constant-effect loss: "not materially worse"
HARM_LOSS = 0.01               # ... "materially worse" (with its fold-level CI above 0)
METRIC_PAIRS = [
    "init/all:l0-max/all", "init/all:l0-lme_0.05/all",          # primary for the follow-up
    "max/all:l0-max/all", "lme_0.05/all:l0-lme_0.05/all",       # LASSO fit vs lambda = 0 fit
    "l0-max/all:l0-lme_0.05/all",                               # pooling once L1 is removed
    "init/all:max/all", "init/all:lme_0.05/all",                # earlier finding, same metrics
    "init/all:original_m10/all",
]
PAIR_METRICS = ["macro_enrich@50", "macro_R@20", "macro_R@50", "macro_R@100", "macro_AP",
                "balanced_macro_enrich@50", "P@50", "modifier_coverage@50", "distinct_queries@50"]
MATERIAL_P50 = 0.05      # success rule (README): material P@50 gain
MATERIAL_COVERAGE = 0.5  # or material gain in distinct modifiers covered in the top 50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["cosine_score", "chunk_id"], ascending=[False, True], kind="mergesort")


def list_metrics(frame: pd.DataFrame, modifiers, base: pd.DataFrame) -> dict:
    ranked = _ordered(frame)
    y = ranked["L_any"].to_numpy(bool)
    total_pos = int(base["L_any"].sum())
    out = {"retrieved": len(ranked), "heldout_eligible": len(base), "base_rate": float(base["L_any"].mean())}
    for k in BUDGETS:
        out[f"P@{k}"] = float(y[:k].sum() / k)
        out[f"R@{k}"] = float(y[:k].sum() / total_pos) if total_pos else np.nan
    out["lift@50"] = out["P@50"] / out["base_rate"]
    complete = len(ranked) == len(base)
    out["PR_AUC"] = float(average_precision_score(y, ranked["cosine_score"])) if complete and y.any() else np.nan
    top50 = ranked.head(50)
    out["modifier_coverage@50"] = int(sum(top50[f"L_{m}"].any() for m in modifiers))
    out["distinct_queries@50"] = int(top50["query_index"].nunique())
    best = ranked.drop_duplicates("patient_row")  # patient-balanced: one chunk per patient
    for m in modifiers:
        rate, total_m = float(base[f"L_{m}"].mean()), int(base[f"L_{m}"].sum())
        out[f"P@50_{m}"] = float(top50[f"L_{m}"].sum() / 50)
        out[f"enrich@50_{m}"] = out[f"P@50_{m}"] / rate if rate else np.nan
        for k in BUDGETS:
            out[f"R@{k}_{m}"] = float(ranked[f"L_{m}"].head(k).sum() / total_m) if total_m else np.nan
        out[f"AP_{m}"] = (float(average_precision_score(ranked[f"L_{m}"], ranked["cosine_score"]))
                          if complete and ranked[f"L_{m}"].any() else np.nan)
        out[f"balanced_enrich@50_{m}"] = float(best[f"L_{m}"].head(50).sum() / 50) / rate if rate else np.nan
    out.update(_macro(out, modifiers))
    patients = base["patient_row"].nunique()
    out["balanced_P@patients"] = float(best["L_any"].mean()) if len(best) else np.nan
    out["balanced_P@50"] = float(best["L_any"].head(50).sum() / 50)
    out["balanced_R@50"] = float(best["L_any"].head(50).sum() / patients)
    return out


def _macro(out: dict, modifiers) -> dict:
    """Unweighted means over modifiers (rare modifiers count as much as common ones)."""
    mean = lambda prefix: float(np.nanmean([out[f"{prefix}{m}"] for m in modifiers])) \
        if any(np.isfinite(out[f"{prefix}{m}"]) for m in modifiers) else np.nan
    return {"macro_enrich@50": mean("enrich@50_"), **{f"macro_R@{k}": mean(f"R@{k}_") for k in BUDGETS},
            "macro_AP": mean("AP_"), "balanced_macro_enrich@50": mean("balanced_enrich@50_")}


def empty_metrics(modifiers, base: pd.DataFrame) -> dict:
    """The empty-list policy: zero hits at every budget."""
    out = {"retrieved": 0, "heldout_eligible": len(base), "base_rate": float(base["L_any"].mean())}
    out.update({f"P@{k}": 0.0 for k in BUDGETS} | {f"R@{k}": 0.0 for k in BUDGETS})
    out.update({"lift@50": 0.0, "PR_AUC": np.nan, "modifier_coverage@50": 0, "distinct_queries@50": 0})
    for m in modifiers:
        out.update({f"P@50_{m}": 0.0, f"enrich@50_{m}": 0.0, f"AP_{m}": np.nan, f"balanced_enrich@50_{m}": 0.0})
        out.update({f"R@{k}_{m}": 0.0 for k in BUDGETS})
    out.update(_macro(out, modifiers))
    out.update({"balanced_P@patients": np.nan, "balanced_P@50": 0.0, "balanced_R@50": 0.0})
    return out


def p_at_50(labels: np.ndarray) -> float:
    return float(labels[:50].sum() / 50)


def bootstrap_p50_difference(pairs, draws: int, seed: int) -> np.ndarray:
    """Patient-cluster bootstrap of the mean paired P@50 difference over (fold, repeat) pairs.

    Each draw resamples held-out patients with replacement inside each outer fold (the
    same draw for both arms and all repeats of that fold); a duplicated patient repeats
    its chunks in the ranked list. An empty list scores 0 in every draw.
    """
    rng = np.random.default_rng(seed)
    by_fold = {}
    for pair in pairs:
        by_fold.setdefault(pair["outer_fold"], []).append(pair)
        patients = np.asarray(pair["patients"])
        for arm in ("a", "b"):  # owner -> position in the fold's patient list, once
            pair[f"{arm}_pos"] = np.searchsorted(patients, pair[arm][1])
    ranks = np.arange(1, 51)
    results = np.empty(draws)
    for b in range(draws):
        diffs = []
        for fold_pairs in by_fold.values():
            n = len(fold_pairs[0]["patients"])
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            for pair in fold_pairs:
                values = []
                for arm in ("a", "b"):
                    labels = pair[arm][0]
                    if len(labels) == 0:
                        values.append(0.0)
                        continue
                    cum = np.cumsum(counts[pair[f"{arm}_pos"]])
                    top = np.searchsorted(cum, ranks[ranks <= cum[-1]])
                    values.append(float(labels[top].sum() / 50))
                diffs.append(values[1] - values[0])
        results[b] = np.mean(diffs)
    return results


def fold_level_interval(folds, diffs):
    """t-interval over outer-fold means of the paired differences (repeats averaged within fold).

    Unlike the patient bootstrap, this carries repeat-to-repeat variation (query start,
    which lambda inner CV picks, empty lists) and treats the repeats of a fold as dependent.
    """
    means = pd.Series(diffs).groupby(np.asarray(folds)).mean().to_numpy()
    if len(means) < 2:
        return np.nan, np.nan
    half = stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))
    return float(means.mean() - half), float(means.mean() + half)


def metric_pair_rows(cm: pd.DataFrame, cohort: str) -> list:
    """Paired (fold, repeat) differences B - A for every PAIR_METRICS column, fold-level t CI."""
    rows = []
    for spec in METRIC_PAIRS:
        (arm_a, var_a), (arm_b, var_b) = (side.split("/") for side in spec.split(":"))
        a = cm[(cm.arm == arm_a) & (cm.variant == var_a)].set_index(["outer_fold", "repeat"])
        b = cm[(cm.arm == arm_b) & (cm.variant == var_b)].set_index(["outer_fold", "repeat"])
        both = a.index.intersection(b.index)
        if not len(both):
            continue
        for metric in PAIR_METRICS:
            d = (b.loc[both, metric] - a.loc[both, metric]).dropna()
            if not len(d):
                continue
            low, high = fold_level_interval(d.index.get_level_values("outer_fold"), d.to_numpy())
            rows.append({"cohort": cohort, "spec": spec, "comparison": f"{arm_b}/{var_b} - {arm_a}/{var_a}",
                         "metric": metric, "pairs": len(d), "mean_a": float(a.loc[d.index, metric].mean()),
                         "mean_b": float(b.loc[d.index, metric].mean()), "mean_diff": float(d.mean()),
                         "fold_ci_low": low, "fold_ci_high": high})
    return rows


def excess_loss_rows(cf: pd.DataFrame, cohort: str) -> list:
    """Held-out DINA loss of the refitted model minus the constant-effect model, per arm."""
    rows = []
    for arm, g in cf.groupby("arm"):
        d = (g.heldout_dina_loss - g.heldout_constant_dina_loss).to_numpy()
        low, high = fold_level_interval(g.outer_fold.to_numpy(), d)
        train = (g["train_dina_loss"] - g["train_constant_dina_loss"]) if "train_dina_loss" in g else pd.Series(dtype=float)
        rows.append({"cohort": cohort, "arm": arm, "fits": len(g), "mean_excess_heldout_loss": float(d.mean()),
                     "fold_ci_low": low, "fold_ci_high": high,
                     "mean_excess_train_loss": float(train.mean()) if train.notna().any() else np.nan})
    return rows


def query_identity(query_top: pd.DataFrame, labels: pd.DataFrame, modifiers, base_rates: dict):
    """Per query: modifier mix of its own top-50 held-out chunks; per run: redundancy."""
    cols = ["chunk_id", "L_any"] + [f"L_{m}" for m in modifiers]
    qt = query_top[query_top["rank"] <= 50].merge(labels[cols], on="chunk_id", how="left", validate="many_to_one")
    ident, redundancy = [], []
    for key, g in qt.groupby(["cohort", "outer_fold", "repeat", "arm", "query_id"]):
        rates = base_rates[key[1]]
        enrich = {m: float(g[f"L_{m}"].mean()) / rates[m] if rates[m] else np.nan for m in modifiers}
        ident.append({**dict(zip(["cohort", "outer_fold", "repeat", "arm", "query_id"], key)),
                      "P_any": float(g.L_any.mean()), **{f"P_{m}": float(g[f"L_{m}"].mean()) for m in modifiers},
                      **{f"enrich_{m}": v for m, v in enrich.items()},
                      "dominant_modifier": max(enrich, key=lambda m: enrich[m] if np.isfinite(enrich[m]) else -1)})
    ident = pd.DataFrame(ident)
    for key, g in qt.groupby(["cohort", "outer_fold", "repeat", "arm"]):
        sets = [set(r.chunk_id) for _, r in g.groupby("query_id")]
        jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        mine = ident[(ident.outer_fold == key[1]) & (ident.repeat == key[2]) & (ident.arm == key[3])]
        redundancy.append({**dict(zip(["cohort", "outer_fold", "repeat", "arm"], key)),
                           "mean_pairwise_top50_jaccard": float(np.mean(jac)) if jac else np.nan,
                           "union_top50_chunks": len(set().union(*sets)),
                           "distinct_dominant_modifiers": int(mine.dominant_modifier.nunique()),
                           **{f"best_query_enrich_{m}": float(mine[f"enrich_{m}"].max()) for m in modifiers}})
    return ident, pd.DataFrame(redundancy)


def nolasso_rule(mp: pd.DataFrame, el: pd.DataFrame) -> dict | None:
    """The follow-up's go/no-go rule (README), per lambda = 0 arm, across both cohorts."""
    cohorts = sorted(mp.cohort.unique())
    verdicts = {}
    for arm in NOLASSO_ARMS:
        per = {}
        for cohort in cohorts:
            r = mp[(mp.cohort == cohort) & (mp.spec == f"init/all:{arm}/all") & (mp.metric == NOLASSO_PRIMARY_METRIC)]
            e = el[(el.cohort == cohort) & (el.arm == arm)]
            if r.empty or e.empty:
                continue
            r, e = r.iloc[0], e.iloc[0]
            per[cohort] = {
                "diff": r.mean_diff, "ci": (r.fold_ci_low, r.fold_ci_high), "excess_loss": e.mean_excess_heldout_loss,
                "gain": bool(r.mean_diff >= MATERIAL_MACRO_ENRICH and r.fold_ci_low > 0),
                "loss_ok": bool(e.mean_excess_heldout_loss <= LOSS_MARGIN),
                "harm": bool(r.fold_ci_high < 0 or (e.mean_excess_heldout_loss > HARM_LOSS and e.fold_ci_low > 0)),
            }
        if per:
            verdicts[arm] = per
    if not verdicts:
        return None
    promising = [a for a, per in verdicts.items() if len(per) == len(cohorts)
                 and all(c["gain"] and c["loss_ok"] and not c["harm"] for c in per.values())]
    harmful = all(any(c["harm"] for c in per.values()) for per in verdicts.values())
    overall = "Promising" if promising else "Harmful" if harmful else "Weak"
    return {"arms": verdicts, "promising_arms": promising, "overall": overall}


def add_tuned_arm(rankings: pd.DataFrame, fits: pd.DataFrame):
    """``lme_tuned``: per job, the Smooth-Max temperature with the lowest inner-CV DINA loss.

    Uses only the frozen summaries (inner validation of the outer-training rows).
    """
    lme = fits[fits.arm.isin(TEMPERATURE_ARMS)]
    choices = []
    for key, group in lme.groupby(["cohort", "outer_fold", "repeat"]):
        if group.arm.nunique() < len(TEMPERATURE_ARMS):
            continue
        best = group.loc[group.inner_cv_loss.idxmin()]
        choices.append({**dict(zip(["cohort", "outer_fold", "repeat"], key)), "chosen_arm": best.arm,
                        **{f"inner_cv_loss_{a}": float(group.loc[group.arm == a, "inner_cv_loss"].iloc[0])
                           for a in TEMPERATURE_ARMS}})
    choices = pd.DataFrame(choices)
    if choices.empty:
        return rankings, fits, choices
    pick = choices[["cohort", "outer_fold", "repeat", "chosen_arm"]].rename(columns={"chosen_arm": "arm"})
    tuned_r = rankings.merge(pick, on=["cohort", "outer_fold", "repeat", "arm"]).assign(arm="lme_tuned")
    tuned_f = fits.merge(pick, on=["cohort", "outer_fold", "repeat", "arm"])
    tuned_f = tuned_f.assign(tuned_from=tuned_f.arm, arm="lme_tuned")
    return pd.concat([rankings, tuned_r], ignore_index=True), pd.concat([fits, tuned_f], ignore_index=True), choices


def top50_consistency(cr: pd.DataFrame) -> pd.DataFrame:
    """Run-to-run consistency: mean pairwise Jaccard of top-50 chunk sets across repeats."""
    rows = []
    for (cohort, fold, arm, variant), g in cr.groupby(["cohort", "outer_fold", "arm", "variant"]):
        sets = [set(_ordered(r).head(50).chunk_id) for _, r in g.groupby("repeat")]
        if len(sets) < 2:
            continue
        values = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        rows.append({"cohort": cohort, "outer_fold": fold, "arm": arm, "variant": variant,
                     "top50_jaccard": float(np.mean(values))})
    return pd.DataFrame(rows)


def write_study_record(out: Path, dirs, summaries, sources) -> None:
    """study_config.json (provenance) and query_parameters.npz (all fitted query banks)."""
    here = Path(__file__).resolve().parent
    record = {
        "code": summaries[0]["code"] if summaries else None,
        "code_by_results_dir": {str(d): code for d, code in sorted(_codes_by_dir(dirs).items())},
        "nolasso_rule": {"primary_metric": NOLASSO_PRIMARY_METRIC, "material_gain": MATERIAL_MACRO_ENRICH,
                         "loss_margin": LOSS_MARGIN, "harm_loss": HARM_LOSS, "arms": NOLASSO_ARMS},
        "evaluation_code_sha256": {f.name: sha256(f) for f in sorted(here.glob("*.py"))},
        "results_dirs": [str(d) for d in dirs],
        "empty_list_policy": "an empty selected-query list scores 0 hits at every budget (denominator k)",
        "success_rule": {"material_P@50_gain": MATERIAL_P50, "material_coverage@50_gain": MATERIAL_COVERAGE,
                         "primary_pair": PRIMARY},
        "jobs": [{**s["job"], "arms": s["arms"], "lambda_fractions": s["lambda_fractions"], "seconds": s["seconds"],
                  "heldout_patients": s["heldout_patients"], "heldout_eligible_chunks": s["heldout_eligible_chunks"]}
                 for s in summaries],
        "witness_config": summaries[0]["witness_config"] if summaries else None,
        "dropped_query_config_keys": summaries[0]["dropped_query_config_keys"] if summaries else None,
        "sources": {},
    }
    for spec in sources:  # COHORT=RUN_DIR,DATASET,NUISANCE_DIR
        cohort, paths = spec.split("=", 1)
        run_dir, dataset, nuisance_dir = (Path(p) for p in paths.split(","))
        cache = next((run_dir / "components/embedding_cache/cache").glob("cecnn_*"))
        splits = [json.loads(line) for line in
                  (run_dir / "components/tfidf/split_provenance.jsonl").read_text().splitlines() if line.strip()]
        record["sources"][cohort] = {
            "run_dir": str(run_dir), "dataset": str(dataset), "dataset_sha256": sha256(dataset),
            "split_provenance_sha256": sha256(run_dir / "components/tfidf/split_provenance.jsonl"),
            "outer_splits": {int(s["outer_fold"]): {"fit_rows": len(s["fit_row_ids"]),
                                                    "heldout_rows": len(s["heldout_row_ids"])} for s in splits},
            "embedding_cache": str(cache),
            "cache_sha256": {f: sha256(cache / f) for f in ("offsets.npy", "chunk_texts.jsonl", "chunk_embeddings.npy")},
            "nuisance_sha256": {f.name: sha256(f) for f in sorted(nuisance_dir.glob("outer*.parquet"))},
            "nuisance_dropped_config_keys": json.loads((nuisance_dir / "dropped_config_keys.json").read_text()),
        }
    (out / "study_config.json").write_text(json.dumps(record, indent=1, default=str))
    arrays = {}
    for d in dirs:
        for f in sorted(d.glob("*_params.npz")):
            with np.load(f) as params:
                arrays.update({f"{d.name}/{f.name.removesuffix('_params.npz')}/{k}": params[k] for k in params.files})
    np.savez_compressed(out / "query_parameters.npz", **arrays)


def _codes_by_dir(dirs) -> dict:
    """One code fingerprint per results directory (raises if a directory mixes versions)."""
    out = {}
    for d in dirs:
        codes = {json.dumps(json.loads(f.read_text()).get("code"), sort_keys=True) for f in d.glob("*_summary.json")}
        if len(codes) > 1:
            raise RuntimeError(f"{d}: jobs ran {len(codes)} different code versions; rerun the stale ones")
        if codes:
            out[d] = json.loads(codes.pop())
    return out


def _fmt(value, digits=3):
    try:
        return f"{float(value):.{digits}f}" if np.isfinite(float(value)) else ""
    except (TypeError, ValueError):
        return ""


def success_rule(cm: pd.DataFrame, cp: pd.DataFrame, cf: pd.DataFrame) -> dict | None:
    """The README's operationalization of protocol section 8, applied to the primary pair."""
    primary = cp[cp.spec == PRIMARY]
    if primary.empty:
        return None
    p = primary.iloc[0]
    cov = cm[cm.variant == "selected"].pivot_table(index=["outer_fold", "repeat"], columns="arm",
                                                   values="modifier_coverage@50")
    dcov = float((cov["lme_0.05"] - cov["max"]).mean()) if {"lme_0.05", "max"} <= set(cov.columns) else np.nan
    dl = cf.pivot_table(index=["outer_fold", "repeat"], columns="arm", values="heldout_dina_loss")
    dloss = (dl["lme_0.05"] - dl["max"]).dropna() if {"lme_0.05", "max"} <= set(dl.columns) else pd.Series(dtype=float)
    zero = cf.groupby("arm")["zero_active_queries"].sum()
    gain = bool((p.mean_diff_P50 >= MATERIAL_P50 and p.boot_ci_low > 0 and p.fold_ci_low > 0)
                or (np.isfinite(dcov) and dcov >= MATERIAL_COVERAGE))
    loss_harm = bool(len(dloss) > 1 and dloss.mean() - 1.96 * dloss.std(ddof=1) / np.sqrt(len(dloss)) > 0)
    zero_harm = bool(zero.get("lme_0.05", 0) > zero.get("max", 0))
    return {"p50": p, "dcov": dcov, "dloss": float(dloss.mean()) if len(dloss) else np.nan,
            "zero_max": int(zero.get("max", 0)), "zero_lme": int(zero.get("lme_0.05", 0)), "gain": gain,
            "loss_harm": loss_harm, "zero_harm": zero_harm,
            "verdict": "Smooth-Max preferred" if gain and not (loss_harm or zero_harm) else "Max preferred (simpler)"}


def _col(g, name):
    return g[name] if name in g else pd.Series(np.nan, index=g.index)


def write_markdown(out: Path, metrics, pairs, fits, choices, consistency, metric_pairs=None, excess=None,
                   redundancy=None) -> None:
    metric_pairs = pd.DataFrame() if metric_pairs is None else metric_pairs
    excess = pd.DataFrame() if excess is None else excess
    redundancy = pd.DataFrame() if redundancy is None else redundancy
    lines = ["# Paired comparison: Max vs Smooth-Max effect queries", "",
             "Generated by `evaluate.py` from frozen rankings. Empty selected-query lists score 0 hits "
             "(denominator k). Pairs are (outer fold, repeat). Patient-bootstrap CIs resample held-out "
             "patients within folds (runs fixed); fold-level CIs are t-intervals over the outer-fold means "
             "of the paired differences (carry repeat-to-repeat variation; 4 df with 5 folds).", ""]
    for cohort, cm in metrics.groupby("cohort"):
        lines += [f"## {cohort}", "", "### Retrieval (mean over folds x repeats)", "",
                  "| arm | variant | lists | empty | P@20 | P@50 | P@100 | lift@50 | R@50 | PR-AUC | coverage@50 | balanced P@50 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (arm, variant), g in cm.groupby(["arm", "variant"]):
            lines.append(f"| {arm} | {variant} | {len(g)} | {int((g.retrieved == 0).sum())} | "
                         + " | ".join(_fmt(g[c].mean()) for c in ("P@20", "P@50", "P@100", "lift@50", "R@50",
                                                                  "PR_AUC", "modifier_coverage@50", "balanced_P@50"))
                         + " |")
        base = cm.drop_duplicates("outer_fold")["base_rate"].mean()
        lines += ["", f"Held-out base rate of positive eligible chunks: {base:.3f}.", ""]
        mods = [c.removeprefix("enrich@50_") for c in cm.columns if c.startswith("enrich@50_") and cm[c].notna().any()]
        if len(mods) > 1:
            lines += ["### Per-modifier enrichment in the top 50 (P@50_m / base rate_m)", "",
                      "| arm | variant | " + " | ".join(mods) + " |", "|---|---|" + "---|" * len(mods)]
            for (arm, variant), g in cm.groupby(["arm", "variant"]):
                lines.append(f"| {arm} | {variant} | " + " | ".join(_fmt(g[f'enrich@50_{m}'].mean(), 2) for m in mods) + " |")
            lines.append("")
        lines += ["### Modifier-aware retrieval (macro = unweighted mean over modifiers)", "",
                  "| arm | variant | macro enrich@50 | macro R@20 | macro R@50 | macro R@100 | macro AP | "
                  "balanced macro enrich@50 | distinct queries@50 |", "|---|---|---|---|---|---|---|---|---|"]
        for (arm, variant), g in cm.groupby(["arm", "variant"]):
            lines.append(f"| {arm} | {variant} | " + " | ".join(
                _fmt(g[c].mean(), 4 if c.startswith("macro_R") else 3)
                for c in ("macro_enrich@50", "macro_R@20", "macro_R@50", "macro_R@100", "macro_AP",
                          "balanced_macro_enrich@50", "distinct_queries@50")) + " |")
        lines.append("")
        mp = metric_pairs[metric_pairs.cohort == cohort] if len(metric_pairs) else metric_pairs
        if len(mp):
            lines += ["### Paired modifier-aware differences (B - A; fold-level 95% CI)", "",
                      "| comparison | pairs | " + " | ".join(PAIR_METRICS[:2] + ["macro_AP", "balanced_macro_enrich@50",
                                                                            "P@50"]) + " |",
                      "|---|---|---|---|---|---|---|"]
            for comp, g in mp.groupby("comparison", sort=False):
                cell = lambda m: (lambda r: f"{r.mean_diff:+.3f} [{_fmt(r.fold_ci_low)}, {_fmt(r.fold_ci_high)}]")(
                    g[g.metric == m].iloc[0]) if (g.metric == m).any() else ""
                lines.append(f"| {comp} | {int(g.pairs.max())} | " + " | ".join(
                    cell(m) for m in ("macro_enrich@50", "macro_R@20", "macro_AP", "balanced_macro_enrich@50", "P@50"))
                    + " |")
            lines.append("")
        cr = redundancy[redundancy.cohort == cohort] if len(redundancy) else redundancy
        if len(cr):
            mods = [c.removeprefix("best_query_enrich_") for c in cr.columns if c.startswith("best_query_enrich_")]
            lines += ["### Per-query identity (each query's own top-50 held-out chunks)", "",
                      "| arm | runs | pairwise top-50 Jaccard | union of top-50s | distinct dominant modifiers | "
                      + " | ".join(f"best-query enrich {m}" for m in mods) + " |",
                      "|---|---|---|---|---|" + "---|" * len(mods)]
            for arm, g in cr.groupby("arm"):
                lines.append(f"| {arm} | {len(g)} | {_fmt(g.mean_pairwise_top50_jaccard.mean(), 2)} | "
                             f"{_fmt(g.union_top50_chunks.mean(), 0)} | {_fmt(g.distinct_dominant_modifiers.mean(), 2)} | "
                             + " | ".join(_fmt(g[f'best_query_enrich_{m}'].mean(), 2) for m in mods) + " |")
            lines.append("")
        cp = pairs[pairs.cohort == cohort]
        lines += ["### Paired P@50 differences (B - A)", "",
                  "| comparison | pairs | B empty | A empty | mean diff | patient-bootstrap 95% CI | fold-level 95% CI | "
                  "both non-empty: mean diff | note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in cp.itertuples():
            lines.append(f"| {r.comparison} | {r.pairs} | {r.n_empty_b} | {r.n_empty_a} | {_fmt(r.mean_diff_P50)} | "
                         f"[{_fmt(r.boot_ci_low)}, {_fmt(r.boot_ci_high)}] | [{_fmt(r.fold_ci_low)}, {_fmt(r.fold_ci_high)}] | "
                         f"{_fmt(r.mean_diff_P50_both_nonempty)} | {r.note} |")
        cf = fits[fits.cohort == cohort]
        lines += ["", "### Fit diagnostics (mean over folds x repeats)", "",
                  "| arm | fits | null chosen | zero active | mean active | held-out DINA loss | constant-effect loss | "
                  "train loss - constant | inner-CV loss - constant | ||beta|| | DINA grad (first, last) | "
                  "mean drift | max query cos | inner-CV s | refit s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, g in cf.groupby("arm"):
            grads = [v for v in _col(g, "dina_grad_norm_first_last") if isinstance(v, (list, tuple))]
            grad = f"{np.mean([v[0] for v in grads]):.2e}, {np.mean([v[1] for v in grads]):.2e}" if grads else ""
            lines.append(f"| {arm} | {len(g)} | {int(g.null_chosen.sum())} | {int(g.zero_active_queries.sum())} | "
                         f"{_fmt(g.n_active.mean(), 2)} | {_fmt(g.heldout_dina_loss.mean(), 4)} | "
                         f"{_fmt(g.heldout_constant_dina_loss.mean(), 4)} | "
                         f"{_fmt((_col(g, 'train_dina_loss') - _col(g, 'train_constant_dina_loss')).mean(), 4)} | "
                         f"{_fmt((g.inner_cv_loss - _col(g, 'inner_cv_constant_loss')).mean(), 4)} | "
                         f"{_fmt(_col(g, 'beta_l2').mean(), 3)} | {grad} | {_fmt(g.mean_drift.mean())} | "
                         f"{_fmt(g.max_query_cosine.mean())} | {_fmt(g.inner_cv_seconds.mean(), 0)} | "
                         f"{_fmt(g.refit_seconds.mean(), 0)} |")
        ce = excess[excess.cohort == cohort] if len(excess) else excess
        if len(ce):
            lines += ["", "Held-out DINA loss minus constant-effect loss (fold-level 95% CI): "
                      + "; ".join(f"{r.arm}: {r.mean_excess_heldout_loss:+.4f} [{_fmt(r.fold_ci_low, 4)}, "
                                  f"{_fmt(r.fold_ci_high, 4)}]" for r in ce.itertuples())]
        lam = {arm: g.lambda_fraction.astype(str).value_counts().to_dict() for arm, g in cf.groupby("arm")}
        lines += ["", "Chosen lambda fractions (of lambda_max at Q0): "
                  + "; ".join(f"{a}: " + ", ".join(f"{k} x{n}" for k, n in d.items()) for a, d in lam.items()), ""]
        cc = consistency[consistency.cohort == cohort] if len(consistency) else consistency
        if len(cc):
            lines += ["Run-to-run consistency (mean pairwise Jaccard of top-50 chunk sets across repeats): "
                      + "; ".join(f"{a}/{v}: {_fmt(g.top50_jaccard.mean(), 2)}"
                                  for (a, v), g in cc.groupby(["arm", "variant"])), ""]
        ch = choices[choices.cohort == cohort] if len(choices) else choices
        if len(ch):
            lines += ["### Temperature chosen on inner validation (lowest inner-CV DINA loss)", "",
                      "Chosen T counts: " + ", ".join(f"{a}: {n}" for a, n in ch.chosen_arm.value_counts().items())
                      + ". Mean inner-CV loss: "
                      + ", ".join(f"{a}: {ch[f'inner_cv_loss_{a}'].mean():.4f}" for a in TEMPERATURE_ARMS), ""]
        rule = success_rule(cm, cp, cf)
        if rule:
            p = rule["p50"]
            lines += ["### Success rule (preregistered operationalization; README)", "",
                      f"- Primary P@50 difference (lme_0.05 - max, selected lists): {p.mean_diff_P50:+.3f} "
                      f"(patient bootstrap [{p.boot_ci_low:+.3f}, {p.boot_ci_high:+.3f}], fold-level "
                      f"[{p.fold_ci_low:+.3f}, {p.fold_ci_high:+.3f}]); material gain requires >= {MATERIAL_P50} "
                      "with both intervals above 0.",
                      f"- Coverage@50 difference: {rule['dcov']:+.2f} modifiers (material: >= {MATERIAL_COVERAGE}).",
                      f"- Held-out DINA loss difference: {rule['dloss']:+.4f} (harm if its 95% CI is above 0: "
                      f"{rule['loss_harm']}).",
                      f"- Zero-active runs: max {rule['zero_max']}, lme_0.05 {rule['zero_lme']} "
                      f"(harm if Smooth-Max has more: {rule['zero_harm']}).",
                      "- Downstream Stage II recovery: not evaluated.",
                      f"- **Verdict for {cohort}: {rule['verdict']}.**", ""]
    rule = nolasso_rule(metric_pairs, excess) if len(metric_pairs) and len(excess) else None
    if rule:
        lines += ["## No-LASSO follow-up: go/no-go (README, fixed before its runs)", "",
                  f"Primary metric {NOLASSO_PRIMARY_METRIC}, lambda = 0 arm minus the paired Q0/all list. Gain: "
                  f">= {MATERIAL_MACRO_ENRICH} with fold-level CI above 0; held-out loss acceptable if excess over the "
                  f"constant-effect model <= {LOSS_MARGIN}; harm if the CI is below 0, or excess loss > {HARM_LOSS} "
                  "with its fold-level CI above 0.", "",
                  "| arm | cohort | diff | fold-level 95% CI | excess held-out loss | gain | loss ok | harm |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm, per in rule["arms"].items():
            for cohort, c in per.items():
                lines.append(f"| {arm} | {cohort} | {c['diff']:+.3f} | [{_fmt(c['ci'][0])}, {_fmt(c['ci'][1])}] | "
                             f"{c['excess_loss']:+.4f} | {c['gain']} | {c['loss_ok']} | {c['harm']} |")
        lines += ["", f"**Overall: {rule['overall']}**"
                  + (f" ({', '.join(rule['promising_arms'])})" if rule["promising_arms"] else "") + ".", ""]
    (out / "paired_comparison.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--labels", nargs="+", required=True, help="COHORT=PATH pairs")
    parser.add_argument("--pairs", default=DEFAULT_PAIRS, help="comma-separated ARM/VARIANT:ARM/VARIANT (B - A)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--sources", nargs="*", default=[], help="COHORT=RUN_DIR,DATASET,NUISANCE_DIR (provenance)")
    args = parser.parse_args()
    dirs = [Path(d) for d in args.results_dir]
    results = Path(args.out_dir)
    results.mkdir(parents=True, exist_ok=True)

    # 1. Freeze: hash every job output before anything label-related is opened.
    files = sorted(f for d in dirs for pattern in ("*_rankings.parquet", "*_summary.json", "*_params.npz",
                                                    "*_query_top.parquet") for f in d.glob(pattern))
    (results / "frozen_artifact_hashes.json").write_text(json.dumps({str(f): sha256(f) for f in files}, indent=1))
    summaries = [json.loads(f.read_text()) for d in dirs for f in sorted(d.glob("*_summary.json"))]
    _codes_by_dir(dirs)
    # "init" and "original_m10" lists recur in every experiment directory: each list is taken
    # whole from the first directory that has it (never mixed chunk by chunk across versions).
    def first_dir_lists(pattern, keys):
        frames = [pd.read_parquet(f).assign(_dir=i) for i, d in enumerate(dirs) for f in sorted(d.glob(pattern))]
        if not frames:
            return pd.DataFrame()
        frame = pd.concat(frames, ignore_index=True)
        first = frame.groupby(keys)["_dir"].transform("min")
        return frame[frame["_dir"] == first].drop(columns="_dir").reset_index(drop=True)
    rankings = first_dir_lists("*_rankings.parquet", KEYS)
    query_top = first_dir_lists("*_query_top.parquet", ["cohort", "outer_fold", "repeat", "arm"])
    fits = pd.DataFrame([fit for s in summaries for fit in s["fits"]])
    rankings, fits, choices = add_tuned_arm(rankings, fits)
    choices.to_csv(results / "temperature_inner_cv.csv", index=False)
    zero = {(f.cohort, f.outer_fold, f.repeat, f.arm) for f in fits[fits.zero_active_queries].itertuples()}

    # 2. Labels (evaluation only).
    metric_rows, top_rows, pair_rows, consistency = [], [], [], []
    identity, redundancy = [], []
    for spec in args.labels:
        cohort, path = spec.split("=", 1)
        labels = pd.read_parquet(path)
        modifiers = [c[2:] for c in labels.columns if c.startswith("L_") and c != "L_any"]
        cols = ["chunk_id", "chunk_text", "L_any"] + [f"L_{m}" for m in modifiers]
        cr = rankings[rankings.cohort == cohort].merge(labels[cols], on="chunk_id", how="left", validate="many_to_one")
        if cr["L_any"].isna().any():
            raise RuntimeError("ranking chunk missing from label table")
        base = {fold: g.drop_duplicates("chunk_id") for fold, g in cr[cr.arm == "init"].groupby("outer_fold")}
        lists = {}
        for key, group in cr.groupby(KEYS):
            row = dict(zip(KEYS, key))
            metric_rows.append({**row, **list_metrics(group, modifiers, base[row["outer_fold"]])})
            ordered = _ordered(group)
            lists[key] = (ordered["L_any"].to_numpy(float), ordered["patient_row"].to_numpy())
            top = ordered.head(100).assign(rank=np.arange(1, min(len(group), 100) + 1))
            top_rows.append(top.rename(columns={"L_any": "oracle_positive", "query_index": "query_id"}))
        for c, fold, rep, arm in sorted(zero):
            if c == cohort:  # empty selected lists exist only as summary flags
                lists[(c, fold, rep, arm, "selected")] = (np.zeros(0), np.zeros(0, dtype=int))
                metric_rows.append({"cohort": c, "outer_fold": fold, "repeat": rep, "arm": arm, "variant": "selected",
                                    **empty_metrics(modifiers, base[fold])})
        consistency.append(top50_consistency(cr))
        if len(query_top) and (query_top.cohort == cohort).any():
            rates = {fold: {m: float(b[f"L_{m}"].mean()) for m in modifiers} for fold, b in base.items()}
            ident, red = query_identity(query_top[query_top.cohort == cohort], labels, modifiers, rates)
            identity.append(ident)
            redundancy.append(red)
        for spec_pair in args.pairs.split(","):
            (arm_a, var_a), (arm_b, var_b) = (side.split("/") for side in spec_pair.split(":"))
            pairs = []
            for fold, rep in sorted({(k[1], k[2]) for k in lists if k[0] == cohort}):
                a, b = lists.get((cohort, fold, rep, arm_a, var_a)), lists.get((cohort, fold, rep, arm_b, var_b))
                if a is None or b is None:
                    continue  # arm not run for this fold/repeat
                pairs.append({"outer_fold": fold, "patients": sorted(base[fold]["patient_row"].unique()), "a": a, "b": b})
            if not pairs:
                continue
            point = np.array([p_at_50(p["b"][0]) - p_at_50(p["a"][0]) for p in pairs])
            both = np.array([len(p["a"][0]) > 0 and len(p["b"][0]) > 0 for p in pairs])
            boot = bootstrap_p50_difference(pairs, args.bootstrap, seed=7)
            fold_low, fold_high = fold_level_interval([p["outer_fold"] for p in pairs], point)
            pair_rows.append({
                "cohort": cohort, "spec": spec_pair, "comparison": f"{arm_b}/{var_b} - {arm_a}/{var_a}",
                "pairs": len(pairs), "n_empty_a": int(sum(len(p["a"][0]) == 0 for p in pairs)),
                "n_empty_b": int(sum(len(p["b"][0]) == 0 for p in pairs)),
                "mean_diff_P50": float(point.mean()), "sd_diff": float(point.std(ddof=1)) if len(point) > 1 else np.nan,
                "boot_ci_low": float(np.percentile(boot, 2.5)), "boot_ci_high": float(np.percentile(boot, 97.5)),
                "fold_ci_low": fold_low, "fold_ci_high": fold_high,
                "mean_diff_P50_both_nonempty": float(point[both].mean()) if both.any() else np.nan,
                "note": ("primary" if spec_pair == PRIMARY else
                         "descriptive only: T is chosen on inner validation" if spec_pair in DESCRIPTIVE_ONLY else ""),
            })
    metrics = pd.DataFrame(metric_rows)
    pairs_frame = pd.DataFrame(pair_rows)
    metric_pairs = pd.DataFrame([r for c, cm in metrics.groupby("cohort") for r in metric_pair_rows(cm, c)])
    excess = pd.DataFrame([r for c, cf in fits.groupby("cohort") for r in excess_loss_rows(cf, c)])
    identity = pd.concat(identity, ignore_index=True) if identity else pd.DataFrame()
    redundancy = pd.concat(redundancy, ignore_index=True) if redundancy else pd.DataFrame()
    metric_pairs.to_csv(results / "metric_paired_differences.csv", index=False)
    excess.to_csv(results / "excess_dina_loss.csv", index=False)
    identity.to_csv(results / "query_identity.csv", index=False)
    redundancy.to_csv(results / "query_redundancy.csv", index=False)
    consistency = pd.concat(consistency, ignore_index=True) if consistency else pd.DataFrame()
    metrics.to_csv(results / "fold_metrics.csv", index=False)
    pairs_frame.to_csv(results / "paired_differences.csv", index=False)
    consistency.to_csv(results / "top50_consistency.csv", index=False)
    pd.concat(top_rows, ignore_index=True).to_parquet(results / "heldout_chunk_ranking.parquet", index=False)
    fits.to_csv(results / "fit_summaries.csv", index=False)
    write_study_record(results, dirs, summaries, args.sources)
    write_markdown(results, metrics, pairs_frame, fits, choices, consistency, metric_pairs, excess, redundancy)
    print(pairs_frame.drop(columns=["spec"]).to_string())


if __name__ == "__main__":
    main()
