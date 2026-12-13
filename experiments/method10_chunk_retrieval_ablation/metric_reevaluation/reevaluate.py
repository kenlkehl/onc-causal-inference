"""Metric-only re-evaluation of frozen Method 10 query banks (research plan section 1).

No query model is refitted. Order of operations per cohort:

1. Hash every input read (fitted parameters, stored rankings and summaries, production
   banks, embedding cache, split file).
2. Label-free: rebuild each bank's full held-out cosine rankings from its saved queries,
   check them against the stored rankings, draw the seeded null banks, and hash every
   ranking (real-bank scores are also saved to ``frozen_scores/``).
3. Only then read ``chunk_labels.parquet`` (hashed first) and compute the metrics.

``run`` does one cohort; ``combine`` merges cohorts into the deliverables:
query_modifier_enrichment.csv, query_modifier_ap.csv, query_modifier_assignment.csv,
random_baseline_summary.csv, plus bank_summary.csv, bank_vs_null.csv, query_dominant.csv,
reproduction_check.csv, and summary_tables.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import query_metrics as qm  # noqa: E402

SIBLING = Path("/med_onc/Uno/Meng/onc-causal-inference/.claude/worktrees/intelligent-chaum-8de4b5")
DEFAULT_ABLATION = SIBLING / "artifacts/method10_chunk_retrieval_ablation"
RUNS = Path("/clin-ksg/onc-causal-inference/artifacts/research_all_evidence")
FOLDS = (1, 2, 3, 4, 5)
REPEATS = (0, 1, 2, 3, 4)
# bank name -> (results directory, parameter-key prefix); production Method 10 is separate.
FITTED_BANKS = {
    "Q0": ("results_primary", "q0"),
    "lasso_max": ("results_primary", "max"),
    "lasso_lme_0.05": ("results_primary", "lme_0.05"),
    "l0_max": ("results_nolasso", "l0-max"),
    "l0_lme_0.05": ("results_nolasso", "l0-lme_0.05"),
}
SELECTED_BANKS = ("lasso_max", "lasso_lme_0.05")
STORED_ARM = {"init": "Q0", "max": "lasso_max", "lme_0.05": "lasso_lme_0.05", "l0-max": "l0_max",
              "l0-lme_0.05": "l0_lme_0.05", "original_m10": "m10_production"}
PRODUCTION = "m10_production"
NULLS = tuple(qm.NULL_CODES)
BANK_ORDER = ["Q0", "lasso_max", "lasso_lme_0.05", "l0_max", "l0_lme_0.05", PRODUCTION, *NULLS]
SUMMARY_METRICS = ["matched_macro_enrichment", "n_enriched_modifiers", "assigned_macro_ap", "oracle_macro_best_ap",
                   "balanced_matched_macro_enrichment", "balanced_n_enriched_modifiers", "pooled_macro_enrichment",
                   "pooled_P@50_any", "mean_pairwise_top_jaccard", "distinct_dominant_enriched"]
NULL_COMPARE = ["matched_macro_enrichment", "n_enriched_modifiers", "assigned_macro_ap",
                "balanced_matched_macro_enrichment"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------------ label-free
class CohortData:
    """Frozen chunk embeddings, eligibility (Method 10's informative-chunk rule), outer splits."""

    def __init__(self, run_dir: Path):
        from oci.inference.neural_query_agentic_forest import informative_chunk_mask

        (cache,) = sorted((run_dir / "components/embedding_cache/cache").glob("cecnn_*"))
        self.cache, self.run_dir = cache, run_dir
        self.offsets = np.load(cache / "offsets.npy")
        self.embeddings = np.load(cache / "chunk_embeddings.npy")
        texts = [json.loads(line)["chunks"] for line in open(cache / "chunk_texts.jsonl")]
        self.eligible = np.concatenate([informative_chunk_mask(t) for t in texts])
        self.split_file = run_dir / "components/tfidf/split_provenance.jsonl"
        self.splits = {int(s["outer_fold"]): s for s in map(json.loads, self.split_file.read_text().splitlines())}

    def chunks(self, rows):
        """Unit-norm eligible chunk embeddings of ``rows`` (row order, then chunk order),
        their global chunk ids, and owning dataset rows (as run_query_ablation.Cohort.chunks)."""
        ids = np.concatenate([np.flatnonzero(self.eligible[self.offsets[r]:self.offsets[r + 1]]) + self.offsets[r]
                              for r in rows])
        owner = np.searchsorted(self.offsets, ids, side="right") - 1
        matrix = np.asarray(self.embeddings[ids], dtype=np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix, ids.astype(np.int64), owner.astype(np.int64)


def input_files(ablation: Path, cohort: str, cache: Path, split_file: Path, run_dir: Path) -> list[Path]:
    files = []
    for results in sorted({d for d, _ in FITTED_BANKS.values()}):
        for outer in FOLDS:
            for repeat in REPEATS:
                stem = ablation / cohort / results / f"{cohort}_outer{outer}_seed{repeat}"
                files += [Path(f"{stem}_{s}") for s in ("params.npz", "rankings.parquet", "summary.json")]
                if Path(f"{stem}_query_top.parquet").exists():
                    files.append(Path(f"{stem}_query_top.parquet"))
    files += [run_dir / f"components/neural_queries/outer_{o:03d}_full/queries.npz" for o in FOLDS]
    files += [cache / f for f in ("offsets.npy", "chunk_texts.jsonl", "chunk_embeddings.npy")] + [split_file]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen artifacts: {missing}")
    return files


def fitted_banks(ablation: Path, cohort: str, outer: int, run_dir: Path):
    """(bank, variant, repeat, queries (K, d), query ids) for every frozen bank of one fold, plus
    the Q0 cross-directory check."""
    banks, checks = [], []
    for repeat in REPEATS:
        params = {}
        for results in sorted({d for d, _ in FITTED_BANKS.values()}):
            with np.load(ablation / cohort / results / f"{cohort}_outer{outer}_seed{repeat}_params.npz") as p:
                params[results] = {k: p[k] for k in p.files}
        checks.append({"outer_fold": outer, "repeat": repeat, "check": "q0_primary_vs_nolasso_max_abs_diff",
                       "value": float(np.max(np.abs(params["results_primary"]["q0"]
                                                    - params["results_nolasso"]["q0"])))})
        for bank, (results, key) in FITTED_BANKS.items():
            queries = params[results][key if key == "q0" else f"{key}__queries"]
            banks.append((bank, "all", repeat, queries, np.arange(len(queries))))
            if bank in SELECTED_BANKS:
                selected = np.asarray(params[results][f"{key}__selected"], dtype=bool)
                beta = np.asarray(params[results][f"{key}__beta"])
                if not np.array_equal(selected, np.abs(beta) > 1e-7):
                    raise RuntimeError(f"{bank} outer {outer} repeat {repeat}: selected flags disagree with beta")
                banks.append((bank, "selected", repeat, queries[selected], np.flatnonzero(selected)))
    with np.load(run_dir / f"components/neural_queries/outer_{outer:03d}_full/queries.npz") as p:
        banks.append((PRODUCTION, "all", 0, p["effect_queries"], np.arange(len(p["effect_queries"]))))
    return banks, checks


def reproduction_checks(ablation: Path, cohort: str, outer: int, heldout_ids: np.ndarray, real: dict) -> list:
    """Compare rebuilt rankings with the stored (GPU) ones: chunk set, pooled cosine, k*, top-50."""
    rows = []
    position = pd.Series(np.arange(len(heldout_ids)), index=heldout_ids)
    for results in sorted({d for d, _ in FITTED_BANKS.values()}):
        for repeat in REPEATS:
            stem = ablation / cohort / results / f"{cohort}_outer{outer}_seed{repeat}"
            stored = pd.read_parquet(f"{stem}_rankings.parquet")
            for (arm, variant), g in stored.groupby(["arm", "variant"]):
                bank = STORED_ARM.get(arm)
                if bank is None or (arm == "init" and results != "results_primary"):
                    continue  # the no-LASSO directory regenerated Q0 (checked via the parameter files)
                key = (bank, variant, repeat)
                if key not in real:
                    continue
                scores, query_ids = real[key]["scores"], real[key]["query_ids"]
                pos = position.reindex(g.chunk_id.to_numpy()).to_numpy()
                same_set = variant != "all" or (len(g) == len(heldout_ids) and not np.isnan(pos).any())
                pos = pos[~np.isnan(pos)].astype(int)
                mine = scores[pos].max(axis=1)
                k_star = query_ids[scores[pos].argmax(axis=1)]
                ordered = g.sort_values(["cosine_score", "chunk_id"], ascending=[False, True], kind="mergesort")
                stored_top = set(ordered.chunk_id.head(50))
                my_top = set(heldout_ids[real[key]["pooled"][:50]])
                rows.append({"outer_fold": outer, "repeat": repeat, "results_dir": results, "bank": bank,
                             "variant": variant, "check": "stored_ranking",
                             "same_chunk_set": bool(same_set),
                             "max_abs_cosine_diff": float(np.max(np.abs(mine - g.cosine_score.to_numpy()[:len(pos)]))),
                             "k_star_agreement": float(np.mean(k_star == g.query_index.to_numpy()[:len(pos)])),
                             "pooled_top50_jaccard": len(stored_top & my_top) / len(stored_top | my_top)})
            top_file = Path(f"{stem}_query_top.parquet")
            if top_file.exists():
                top = pd.read_parquet(top_file)
                for arm, g in top.groupby("arm"):
                    bank = STORED_ARM.get(arm)
                    key = (bank, "all", repeat)
                    if arm == "init" or key not in real:
                        continue
                    jac = []
                    for k, gk in g[g["rank"] <= 50].groupby("query_id"):
                        mine = set(heldout_ids[real[key]["orders"][:50, int(k)]])
                        jac.append(len(mine & set(gk.chunk_id)) / len(mine | set(gk.chunk_id)))
                    rows.append({"outer_fold": outer, "repeat": repeat, "results_dir": results, "bank": bank,
                                 "variant": "all", "check": "stored_query_top50", "query_top50_jaccard": float(np.mean(jac))})
    return rows


def build_fold(data: CohortData, ablation: Path, cohort: str, outer: int, draws: int, witness: dict) -> dict:
    """All rankings of one outer fold, label-free."""
    import torch
    from oci.inference.neural_cohort_witness import _torch_spherical_kmeans

    split = data.splits[outer]
    heldout_rows = np.asarray(split["heldout_row_ids"], dtype=int)
    if set(heldout_rows) & set(split["fit_row_ids"]):
        raise RuntimeError("outer-training and held-out patients overlap")
    H, ids, owner = data.chunks(heldout_rows)
    banks, checks = fitted_banks(ablation, cohort, outer, data.run_dir)
    real = {}
    for bank, variant, repeat, queries, query_ids in banks:
        if len(queries) == 0:
            real[(bank, variant, repeat)] = {"scores": np.zeros((len(ids), 0), np.float32), "query_ids": query_ids,
                                             "orders": np.zeros((len(ids), 0), np.int32), "pooled": None}
            continue
        scores = qm.cosine_scores(H, queries)
        real[(bank, variant, repeat)] = {"scores": scores, "query_ids": np.asarray(query_ids),
                                         "orders": qm.rank_orders(scores, ids), "pooled": qm.pooled_order(scores, ids)}
    checks += reproduction_checks(ablation, cohort, outer, ids, real)

    nulls = {}
    train, _, _ = data.chunks(np.asarray(split["fit_row_ids"], dtype=int))
    train_t = torch.from_numpy(train)
    for draw in range(draws):
        rng = qm.null_rng(cohort, outer, "null_random_chunks", draw)
        orders, pooled = qm.random_chunk_orders(rng, len(ids))
        nulls[("null_random_chunks", draw)] = {"orders": orders, "pooled": pooled, "query_ids": np.arange(5)}
        rng = qm.null_rng(cohort, outer, "null_isotropic", draw)
        scores = qm.cosine_scores(H, qm.isotropic_directions(rng, H.shape[1]))
        nulls[("null_isotropic", draw)] = {"orders": qm.rank_orders(scores, ids), "pooled": qm.pooled_order(scores, ids),
                                           "query_ids": np.arange(5)}
        rng = qm.null_rng(cohort, outer, "null_train_centroids", draw)
        seed = int(rng.integers(2**31 - 1))
        pool = _torch_spherical_kmeans(train_t, n_clusters=int(witness["initial_pool_size"]),
                                       iterations=int(witness["kmeans_iterations"]),
                                       max_samples=int(witness["kmeans_sample_chunks"]), seed=seed).numpy()
        chosen = qm.centroid_choice(rng, len(pool))
        scores = qm.cosine_scores(H, pool[chosen])
        nulls[("null_train_centroids", draw)] = {"orders": qm.rank_orders(scores, ids),
                                                 "pooled": qm.pooled_order(scores, ids), "query_ids": np.arange(5),
                                                 "kmeans_seed": seed, "centroids": chosen.tolist()}
    return {"ids": ids, "owner": owner, "real": real, "nulls": nulls, "checks": checks}


# ------------------------------------------------------------------------------ labels
def label_matrix(labels: pd.DataFrame, modifiers: list[str], ids: np.ndarray, owner: np.ndarray) -> np.ndarray:
    frame = labels.set_index("chunk_id").reindex(ids)
    if frame["patient_row"].isna().any() or not np.array_equal(frame["patient_row"].to_numpy(int), owner):
        raise RuntimeError("label table does not align with the held-out eligible chunks")
    return frame[[f"L_{m}" for m in modifiers]].to_numpy(bool)


def score_bank(entry: dict, labels: np.ndarray, owner: np.ndarray) -> tuple[dict, dict]:
    orders = entry["orders"]
    if orders.shape[1] == 0:
        m = labels.shape[1]
        metrics = {"enrichment": np.zeros((0, m)), "ap": np.zeros((0, m)), "balanced_enrichment": np.zeros((0, m)),
                   "prevalence": qm.prevalence(labels), "positives": labels.sum(axis=0), "budget": min(50, len(labels))}
    else:
        metrics = qm.query_label_metrics(orders, labels, owner)
    evaluable = metrics["positives"] > 0
    summary = qm.bank_summary(metrics["enrichment"], metrics["ap"], metrics["balanced_enrichment"], evaluable)
    summary.update(qm.pooled_metrics(entry["pooled"], labels))
    summary.update(qm.top_overlap(orders) if orders.shape[1] else {"mean_pairwise_top_jaccard": np.nan,
                                                                   "union_top_chunks": 0})
    dom = qm.dominant_modifiers(metrics["enrichment"])
    e = metrics["enrichment"]
    enriched_dom = [d for k, d in enumerate(dom) if e[k, d] > 1]
    summary["distinct_dominant_modifiers"] = int(len(set(dom.tolist())))
    summary["distinct_dominant_enriched"] = int(len(set(enriched_dom)))
    return metrics, summary


def run_cohort(args) -> None:
    cohort = args.cohort
    ablation = Path(args.ablation_dir)
    run_dir = RUNS / f"{cohort}_nsclc_full"
    out = Path(args.out_dir) / "per_cohort" / cohort
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    code = {f.name: sha256(f) for f in sorted(HERE.glob("*.py"))}  # the code this run executes
    import torch

    torch.set_num_threads(args.threads)
    data = CohortData(run_dir)
    files = input_files(ablation, cohort, data.cache, data.split_file, run_dir)
    frozen = {"inputs": {str(f): sha256(f) for f in files}}
    witness = json.loads((ablation / cohort / "results_primary" / f"{cohort}_outer1_seed0_summary.json").read_text())[
        "witness_config"]
    print(json.dumps({"cohort": cohort, "hashed_inputs": len(files), "s": round(time.time() - started)}), flush=True)

    folds = {}
    ranking_rows, checks = [], []
    score_dir = out / "frozen_scores"
    score_dir.mkdir(exist_ok=True)
    for outer in args.folds:
        fold = build_fold(data, ablation, cohort, outer, args.null_draws, witness)
        folds[outer] = fold
        arrays = {"chunk_id": fold["ids"], "patient_row": fold["owner"]}
        for (bank, variant, repeat), entry in fold["real"].items():
            arrays[f"{bank}/{variant}/repeat{repeat}/scores"] = entry["scores"]
            arrays[f"{bank}/{variant}/repeat{repeat}/query_ids"] = entry["query_ids"]
            ranking_rows.append({"outer_fold": outer, "bank": bank, "variant": variant, "repeat": repeat, "draw": -1,
                                 "n_queries": entry["orders"].shape[1],
                                 "sha256": qm.orders_digest(entry["orders"], entry["pooled"])})
        for (null, draw), entry in fold["nulls"].items():
            ranking_rows.append({"outer_fold": outer, "bank": null, "variant": "all", "repeat": -1, "draw": draw,
                                 "n_queries": 5, "sha256": qm.orders_digest(entry["orders"], entry["pooled"]),
                                 "kmeans_seed": entry.get("kmeans_seed"),
                                 "centroids": json.dumps(entry["centroids"]) if "centroids" in entry else None})
        np.savez_compressed(score_dir / f"outer{outer}.npz", **arrays)
        frozen[str(score_dir / f"outer{outer}.npz")] = sha256(score_dir / f"outer{outer}.npz")
        checks += [{**c, "cohort": cohort} for c in fold["checks"]]
        print(json.dumps({"cohort": cohort, "outer": outer, "s": round(time.time() - started)}), flush=True)
    pd.DataFrame(ranking_rows).assign(cohort=cohort).to_csv(out / "frozen_rankings.csv", index=False)
    frozen["frozen_rankings.csv"] = sha256(out / "frozen_rankings.csv")
    pd.DataFrame(checks).to_csv(out / "reproduction_check.csv", index=False)

    # ---- labels: hashed, then joined (evaluation only)
    label_path = ablation / cohort / "chunk_labels.parquet"
    frozen["labels"] = {str(label_path): sha256(label_path)}
    (out / "frozen_hashes.json").write_text(json.dumps(frozen, indent=1))
    labels = pd.read_parquet(label_path)
    modifiers = [c[2:] for c in labels.columns if c.startswith("L_") and c != "L_any"]
    enr_rows, ap_rows, assign_rows, bank_rows, dom_rows = [], [], [], [], []
    for outer, fold in folds.items():
        L = label_matrix(labels, modifiers, fold["ids"], fold["owner"])
        any_check = labels.set_index("chunk_id").reindex(fold["ids"])["L_any"].to_numpy(bool)
        if not np.array_equal(any_check, L.any(axis=1)):
            raise RuntimeError("L_any is not the union of the modifier labels")
        entries = [((b, v, r, -1), e) for (b, v, r), e in fold["real"].items()]
        entries += [((null, "all", -1, d), e) for (null, d), e in fold["nulls"].items()]
        for (bank, variant, repeat, draw), entry in entries:
            metrics, summary = score_bank(entry, L, fold["owner"])
            tag = {"cohort": cohort, "outer_fold": outer, "bank": bank, "variant": variant, "repeat": repeat,
                   "draw": draw}
            bank_rows.append({**tag, **{k: v for k, v in summary.items() if np.isscalar(v)},
                              "n_heldout_eligible": len(L), "budget": metrics["budget"],
                              "excluded_modifiers": ",".join(m for m, p in zip(modifiers, metrics["positives"]) if p == 0),
                              **{f"pooled_enrichment_{m}": summary["pooled_enrichment"][j]
                                 for j, m in enumerate(modifiers)},
                              **{f"matched_enrichment_{m}": next((metrics["enrichment"][k, j] for k, jj in summary["pairs"]
                                                                  if jj == j), 0.0) for j, m in enumerate(modifiers)},
                              **{f"best_query_enrichment_{m}": (float(np.nanmax(metrics["enrichment"][:, j]))
                                                                if metrics["enrichment"].shape[0] else np.nan)
                                 for j, m in enumerate(modifiers)}})
            if bank in NULLS:
                continue
            qids = entry["query_ids"]
            e, ap = metrics["enrichment"], metrics["ap"]
            dom = qm.dominant_modifiers(e)
            for k in range(e.shape[0]):
                dom_rows.append({**tag, "query_id": int(qids[k]), "dominant_modifier": modifiers[dom[k]],
                                 "dominant_enrichment": float(e[k, dom[k]]), "dominant_enriched": bool(e[k, dom[k]] > 1),
                                 "top50_any_positive": float(L[entry["orders"][:50, k]].any(axis=1).mean())})
                for j, m in enumerate(modifiers):
                    enr_rows.append({**tag, "query_id": int(qids[k]), "modifier": m, "n_heldout_eligible": len(L),
                                     "budget": metrics["budget"], "hits": int(metrics["hits"][k, j]),
                                     "P@50": metrics["precision"][k, j], "prevalence": metrics["prevalence"][j],
                                     "enrichment": e[k, j],
                                     "balanced_P@50": metrics["balanced_hits"][k, j] / metrics["balanced_budget"][k],
                                     "balanced_enrichment": metrics["balanced_enrichment"][k, j]})
                    ap_rows.append({**tag, "query_id": int(qids[k]), "modifier": m,
                                    "positives": int(metrics["positives"][j]), "prevalence": metrics["prevalence"][j],
                                    "AP": ap[k, j], "AP_lift": ap[k, j] / metrics["prevalence"][j]})
            matched = dict((m, k) for k, m in summary["pairs"])
            bmatched = dict((m, k) for k, m in summary["balanced_pairs"])
            for j, m in enumerate(modifiers):
                k = matched.get(j)
                best_e = float(np.nanmax(e[:, j])) if e.shape[0] else np.nan
                assign_rows.append({
                    **tag, "modifier": m, "n_queries": e.shape[0], "prevalence": metrics["prevalence"][j],
                    "matched_query_id": int(qids[k]) if k is not None else None, "matched": k is not None,
                    "matched_enrichment": e[k, j] if k is not None else 0.0,
                    "matched_AP": ap[k, j] if k is not None else 0.0,
                    "matched_AP_lift": ap[k, j] / metrics["prevalence"][j] if k is not None else np.nan,
                    "oracle_best_query_enrichment": best_e,
                    "oracle_best_AP": summary["oracle_best_ap"][j],
                    "balanced_matched_query_id": int(qids[bmatched[j]]) if j in bmatched else None,
                    "balanced_matched_enrichment": metrics["balanced_enrichment"][bmatched[j], j] if j in bmatched else 0.0,
                })
        print(json.dumps({"cohort": cohort, "scored_outer": outer, "s": round(time.time() - started)}), flush=True)
    for name, rows in (("query_modifier_enrichment", enr_rows), ("query_modifier_ap", ap_rows),
                       ("query_modifier_assignment", assign_rows), ("bank_summary", bank_rows),
                       ("query_dominant", dom_rows)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    (out / "run_record.json").write_text(json.dumps({
        "cohort": cohort, "ablation_dir": str(ablation), "run_dir": str(run_dir), "folds": list(args.folds),
        "null_draws": args.null_draws, "base_seed": qm.BASE_SEED, "budget": qm.BUDGET, "modifiers": modifiers,
        "weight_resolution": qm.WEIGHT_RESOLUTION, "witness_kmeans": {k: witness[k] for k in (
            "initial_pool_size", "kmeans_iterations", "kmeans_sample_chunks")},
        "code_sha256": code,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "oci_module": __import__("oci").__file__, "seconds": round(time.time() - started)}, indent=1))


# ----------------------------------------------------------------------------- combine
def null_distribution_rows(bank: pd.DataFrame) -> list:
    rows = []
    nulls = bank[bank.bank.isin(NULLS)]
    for (cohort, null), g in nulls.groupby(["cohort", "bank"]):
        for fold, gf in [(f, x) for f, x in g.groupby("outer_fold")] + [("all", g)]:
            for metric in SUMMARY_METRICS:
                v = gf[metric].dropna().to_numpy(float)
                if not len(v):
                    continue
                row = {"cohort": cohort, "null": null, "outer_fold": fold, "metric": metric, "banks": len(v),
                       "mean": v.mean(), "sd": v.std(ddof=1), "q05": np.quantile(v, 0.05),
                       "q50": np.quantile(v, 0.5), "q95": np.quantile(v, 0.95), "q99": np.quantile(v, 0.99),
                       "max": v.max()}
                if metric.endswith("n_enriched_modifiers"):
                    row.update({f"frac_eq_{j}": float(np.mean(v == j)) for j in range(int(v.max()) + 1)})
                rows.append(row)
    return rows


def bank_vs_null_rows(bank: pd.DataFrame) -> list:
    """Each real bank against its own fold's null distribution (a conditional algorithmic
    baseline, not an independent-patient test)."""
    rows = []
    real = bank[~bank.bank.isin(NULLS)]
    for (cohort, name, variant), g in real.groupby(["cohort", "bank", "variant"]):
        for null in NULLS:
            for metric in NULL_COMPARE:
                p, above, null_means = [], [], []
                for r in g.itertuples():
                    ref = bank[(bank.cohort == cohort) & (bank.bank == null) & (bank.outer_fold == r.outer_fold)][metric]
                    ref = ref.to_numpy(float)
                    value = getattr(r, metric)
                    p.append((1 + np.sum(ref >= value - 1e-12)) / (1 + len(ref)))
                    above.append(value > np.quantile(ref, 0.95))
                    null_means.append(ref.mean())
                rows.append({"cohort": cohort, "bank": name, "variant": variant, "null": null, "metric": metric,
                             "runs": len(g), "mean_bank": float(g[metric].mean()), "mean_null": float(np.mean(null_means)),
                             "mean_exceedance_p": float(np.mean(p)), "runs_above_null_q95": int(np.sum(above))})
    return rows


def _fmt(x, d=3):
    return "" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def summary_tables(bank: pd.DataFrame, assign: pd.DataFrame, vs: pd.DataFrame, checks: pd.DataFrame) -> str:
    lines = ["# Summary tables (generated by `reevaluate.py combine`)", ""]
    for cohort, cb in bank.groupby("cohort", sort=False):
        mods = list(assign[assign.cohort == cohort].modifier.drop_duplicates())
        lines += [f"## {cohort} (M = {len(mods)})", "",
                  "### Bank metrics: mean over runs (fold SD of fold means in parentheses); nulls: mean [q95]", "",
                  "| bank | variant | runs | empty | matched macro E | distinct enriched | assigned macro AP | "
                  "oracle macro best AP | balanced matched macro E | pooled macro E@50 | pooled P@50 | "
                  "top-50 Jaccard | distinct dominant (E>1) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in BANK_ORDER:
            for variant, g in cb[cb.bank == name].groupby("variant", sort=False):
                if name in NULLS:
                    cell = lambda c: f"{_fmt(g[c].mean())} [{_fmt(g[c].quantile(0.95))}]"
                else:
                    def cell(c, g=g):
                        fm = g.groupby("outer_fold")[c].mean()
                        sd = fm.std(ddof=1) if len(fm) > 1 else np.nan
                        return f"{_fmt(g[c].mean())} ({_fmt(sd)})" if np.isfinite(sd) else _fmt(g[c].mean())
                lines.append(f"| {name} | {variant} | {len(g)} | {int(g.empty_bank.sum())} | " + " | ".join(
                    cell(c) for c in ("matched_macro_enrichment", "n_enriched_modifiers", "assigned_macro_ap",
                                      "oracle_macro_best_ap", "balanced_matched_macro_enrichment",
                                      "pooled_macro_enrichment", "pooled_P@50_any", "mean_pairwise_top_jaccard",
                                      "distinct_dominant_enriched")) + " |")
        lines += ["", "### Selected-only LASSO banks (empty bank = zero hits)", "",
                  "| bank | runs | empty fraction | matched macro E (all runs) | distinct enriched (all runs) | "
                  "assigned macro AP (all runs) | matched macro E (non-empty) |", "|---|---|---|---|---|---|---|"]
        for name in SELECTED_BANKS:
            g = cb[(cb.bank == name) & (cb.variant == "selected")]
            ne = g[~g.empty_bank]
            lines.append(f"| {name} | {len(g)} | {_fmt(g.empty_bank.mean(), 2)} | {_fmt(g.matched_macro_enrichment.mean())} | "
                         f"{_fmt(g.n_enriched_modifiers.mean())} | {_fmt(g.assigned_macro_ap.mean())} | "
                         f"{_fmt(ne.matched_macro_enrichment.mean()) if len(ne) else 'n/a'} ({len(ne)} runs) |")
        ca = assign[assign.cohort == cohort]
        if len(mods) > 1:
            lines += ["", "### Per modifier, null banks: fraction matched / mean matched E / mean best-query E", "",
                      "| null | " + " | ".join(mods) + " |", "|---|" + "---|" * len(mods)]
            for name in NULLS:
                g = cb[cb.bank == name]
                lines.append(f"| {name} | " + " | ".join(
                    f"{_fmt((g[f'matched_enrichment_{m}'] > 0).mean(), 2)} / {_fmt(g[f'matched_enrichment_{m}'].mean(), 2)}"
                    f" / {_fmt(g[f'best_query_enrichment_{m}'].mean(), 2)}" for m in mods) + " |")
            lines += ["", "### Per modifier: fraction of runs matched / mean matched E (unmatched = 0) / "
                      "mean oracle best-query E", "",
                      "| bank | variant | " + " | ".join(mods) + " |", "|---|---|" + "---|" * len(mods)]
            for name in BANK_ORDER:
                for variant, g in ca[ca.bank == name].groupby("variant", sort=False):
                    lines.append(f"| {name} | {variant} | " + " | ".join(
                        f"{_fmt(g[g.modifier == m].matched.mean(), 2)} / {_fmt(g[g.modifier == m].matched_enrichment.mean(), 2)}"
                        f" / {_fmt(g[g.modifier == m].oracle_best_query_enrichment.mean(), 2)}" for m in mods) + " |")
        else:
            lines += ["", "### PD-L1: matched (best-of-five) query", "",
                      "| bank | variant | fraction matched | mean matched E | mean matched AP | mean oracle best AP | "
                      "prevalence |", "|---|---|---|---|---|---|---|"]
            for name in BANK_ORDER:
                for variant, g in ca[ca.bank == name].groupby("variant", sort=False):
                    lines.append(f"| {name} | {variant} | {_fmt(g.matched.mean(), 2)} | {_fmt(g.matched_enrichment.mean())} | "
                                 f"{_fmt(g.matched_AP.mean())} | {_fmt(g.oracle_best_AP.mean())} | {_fmt(g.prevalence.mean())} |")
        cv = vs[vs.cohort == cohort]
        lines += ["", "### Real banks vs fold-matched null banks: mean exceedance p "
                  "[(1 + #null >= bank)/(1 + nulls)] / runs above the null q95", "",
                  "| bank | variant | metric | " + " | ".join(NULLS) + " |", "|---|---|---|" + "---|" * len(NULLS)]
        for name in BANK_ORDER:
            for (variant, metric), g in cv[cv.bank == name].groupby(["variant", "metric"], sort=False):
                lines.append(f"| {name} | {variant} | {metric} | " + " | ".join(
                    (lambda r: f"{_fmt(r.mean_exceedance_p, 2)} / {r.runs_above_null_q95}/{r.runs}")(
                        g[g.null == n].iloc[0]) for n in NULLS) + " |")
        cc = checks[checks.cohort == cohort]
        sr = cc[cc.check == "stored_ranking"]
        qt = cc[cc.check == "stored_query_top50"]
        q0 = cc[cc.check == "q0_primary_vs_nolasso_max_abs_diff"]
        lines += ["", "### Reproduction of stored rankings (label-free)", "",
                  f"- Stored lists compared: {len(sr)}; same held-out chunk set: {int(sr.same_chunk_set.sum())}/{len(sr)}; "
                  f"max |cosine diff| {sr.max_abs_cosine_diff.max():.2e}; min k* agreement {sr.k_star_agreement.min():.4f}; "
                  f"min pooled top-50 Jaccard {sr.pooled_top50_jaccard.min():.3f}.",
                  f"- Stored per-query top-50 (no-LASSO arms): {len(qt)} banks, min mean Jaccard "
                  f"{qt.query_top50_jaccard.min():.3f}." if len(qt) else "- No stored per-query top-50 lists.",
                  f"- Q0 primary vs no-LASSO directory: max |diff| {q0.value.max():.2e}.", ""]
    return "\n".join(lines)


def combine(args) -> None:
    out = Path(args.out_dir)
    parts = sorted((out / "per_cohort").iterdir())
    read = lambda name: pd.concat([pd.read_csv(p / f"{name}.csv") for p in parts if (p / f"{name}.csv").exists()],
                                  ignore_index=True)
    bank, assign = read("bank_summary"), read("query_modifier_assignment")
    for name in ("query_modifier_enrichment", "query_modifier_ap", "query_dominant", "reproduction_check"):
        read(name).to_csv(out / f"{name}.csv", index=False)
    assign.to_csv(out / "query_modifier_assignment.csv", index=False)
    bank.to_csv(out / "bank_summary.csv", index=False)
    pd.DataFrame(null_distribution_rows(bank)).to_csv(out / "random_baseline_summary.csv", index=False)
    vs = pd.DataFrame(bank_vs_null_rows(bank))
    vs.to_csv(out / "bank_vs_null.csv", index=False)
    (out / "summary_tables.md").write_text(summary_tables(bank, assign, vs, read("reproduction_check")))
    print((out / "summary_tables.md").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--cohort", required=True, choices=["five_conf_five_mod", "one_conf_one_mod"])
    run.add_argument("--ablation-dir", default=str(DEFAULT_ABLATION))
    run.add_argument("--out-dir", default=str(ROOT / "artifacts/method10_metric_reevaluation"))
    run.add_argument("--null-draws", type=int, default=200)
    run.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    run.add_argument("--threads", type=int, default=16)
    comb = sub.add_parser("combine")
    comb.add_argument("--out-dir", default=str(ROOT / "artifacts/method10_metric_reevaluation"))
    args = parser.parse_args()
    run_cohort(args) if args.command == "run" else combine(args)


if __name__ == "__main__":
    main()
