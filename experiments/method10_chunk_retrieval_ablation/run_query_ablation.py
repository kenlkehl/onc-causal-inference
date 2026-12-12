"""Method 10 chunk-retrieval ablation: DINA + LASSO effect queries, Max vs Smooth-Max.

One job = one cohort, one outer fold, one repeat seed. Every arm in the job shares
the frozen embeddings, informative-chunk filter, outer split, Method 10 inner
subfolds, cross-fitted nuisances, and the same initial queries Q0, so arms differ
only in how chunk cosines are pooled into the patient feature z_ik.

Reused from the repository: ``dina`` (nuisances, proximal-gradient lasso fit,
torch loss), Method 10's witness config, AdamW contract, spherical k-means pool,
DINA-score standardized moments and greedy diverse initialization, chunk
eligibility rule, chunkless imputation, and the query regularizers / drift
projection of ``fit_soft_contrast_queries``.

Chunk labels are never read here. Outputs are held-out cosine rankings and
fitted parameters; ``evaluate.py`` hashes them before joining labels.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from oci.inference.neural_cohort_witness import (
    _adamw_parameters,
    _greedy_diverse_indices,
    _impute_chunkless,
    _torch_spherical_kmeans,
    _torch_standardized_moments,
)
from oci.inference.neural_query_agentic_forest import (
    NeuralQueryAgenticForestConfig,
    informative_chunk_mask,
)
from oci.inference.neural_query_discovery_runtime import _witness_config
from oci.models import dina

from fit_nuisances import build  # same schema-drift-tolerant config constructor

ZERO_TOL = 1e-7  # dina.DinaModel.selected_groups default
DEFAULT_ARMS = ("max", "lme_0.02", "lme_0.05", "lme_0.10")
LOSS_TIE_TOL = 1e-8  # inner-CV losses closer than this are ties
NULL = "null"  # lambda-grid candidate with every beta_k = 0 (constant effect, no query selected)
HERE = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")  # set from --device in main()


def code_fingerprint() -> dict:
    """sha256 of the experiment scripts and the reused repository modules, plus git HEAD."""
    root = HERE.parents[1]
    files = sorted(HERE.glob("*.py")) + [root / "oci/models/dina.py", root / "oci/inference/neural_cohort_witness.py",
                                         root / "oci/inference/neural_query_agentic_forest.py",
                                         root / "oci/inference/neural_query_discovery_runtime.py",
                                         root / "oci/inference/tfidf_topic_discovery.py"]
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root).stdout.strip()
    return {"git_head": git, "torch": torch.__version__, "device_type": DEVICE.type, "sha256": {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                                        for f in files}}


# ----------------------------------------------------------------------------- data
class Cohort:
    """Frozen chunk embeddings, eligibility, split, and treatment/outcome."""

    def __init__(self, run_dir: Path, dataset: str):
        self.run_dir = run_dir
        run_config = json.loads((run_dir / "run_config.json").read_text())
        (cache,) = sorted((run_dir / "components/embedding_cache/cache").glob("cecnn_*"))
        self.cache = cache
        self.offsets = np.load(cache / "offsets.npy")
        self.embeddings = np.load(cache / "chunk_embeddings.npy")  # one sequential read (network filesystem)
        texts = [json.loads(line)["chunks"] for line in open(cache / "chunk_texts.jsonl")]
        self.eligible = np.concatenate([informative_chunk_mask(t) for t in texts])
        frame = pd.read_parquet(  # never reads oracle columns
            dataset,
            columns=[run_config["text_column"], run_config["treatment_column"], run_config["outcome_column"]],
        )
        _verify_alignment(frame.iloc[:, 0].fillna("").tolist(), texts)
        self.t = frame.iloc[:, 1].to_numpy(float)
        self.y = frame.iloc[:, 2].to_numpy(float)
        self.splits = {
            int(s["outer_fold"]): s
            for s in map(json.loads, (run_dir / "components/tfidf/split_provenance.jsonl").read_text().splitlines())
        }
        self.dropped_config_keys: dict = {}
        self.query_config = build(
            NeuralQueryAgenticForestConfig,
            json.loads((run_dir / "resolved_neural_query_config.json").read_text()),
            self.dropped_config_keys,
        )
        self.witness = _witness_config(self.query_config, "effect", final_refit=False)

    def chunks(self, rows):
        """Flat eligible chunks of ``rows`` plus their patient position and global chunk id."""
        ids, owner = [], []
        for position, row in enumerate(rows):
            start, stop = int(self.offsets[row]), int(self.offsets[row + 1])
            keep = np.flatnonzero(self.eligible[start:stop]) + start
            ids.append(keep)
            owner.append(np.full(len(keep), position))
        ids, owner = np.concatenate(ids), np.concatenate(owner)
        matrix = np.asarray(self.embeddings[ids], dtype=np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix, owner, ids


def _verify_alignment(texts, chunk_texts):
    for row, (text, chunks) in enumerate(zip(texts, chunk_texts)):
        if chunks and chunks[0][:200] not in " ".join(str(text).split()):
            raise ValueError(f"embedding cache row {row} does not match dataset row {row}")


class Patients:
    """Tensors for one patient set: flat chunks, padded index, DINA nuisances."""

    def __init__(self, cohort: Cohort, rows, nuisance: pd.DataFrame | None):
        self.rows = np.asarray(rows, dtype=int)
        matrix, owner, self.chunk_ids = cohort.chunks(self.rows)
        self.owner = owner
        self.H = torch.from_numpy(matrix).to(DEVICE)
        counts = np.bincount(owner, minlength=len(self.rows))
        width = max(int(counts.max()), 1)
        index = np.zeros((len(self.rows), width), dtype=np.int64)
        mask = np.zeros((len(self.rows), width), dtype=bool)
        cursor = np.zeros(len(self.rows), dtype=int)
        for flat, position in enumerate(owner):
            index[position, cursor[position]] = flat
            mask[position, cursor[position]] = True
            cursor[position] += 1
        self.index, self.mask = torch.from_numpy(index).to(DEVICE), torch.from_numpy(mask).to(DEVICE)
        self.has_chunks = torch.from_numpy(counts > 0).to(DEVICE)
        self.y_np, self.t_np = cohort.y[self.rows], cohort.t[self.rows]
        if nuisance is not None:
            n = nuisance.set_index("row_id").loc[self.rows]
            self.dn = dina.nuisances(n["treatment"], n["mu0"], n["mu1"])
            self.y, self.t, self.a, self.nu = (
                torch.tensor(np.asarray(v), dtype=torch.float32, device=DEVICE)
                for v in (self.y_np, self.t_np, self.dn["a"], self.dn["nu"])
            )

    def pooled(self, queries, pooling: str, temperature: float):
        """Patient features z_ik: hard max or log-mean-exp of eligible chunk cosines."""
        sims = (self.H @ queries.T)[self.index]  # (patients, width, K)
        valid = self.mask[:, :, None]
        # Finite fill (not -inf) keeps gradients finite for a patient with no eligible chunk,
        # whose value is replaced by the mean of the others below.
        if pooling == "max":
            z = sims.masked_fill(~valid, -1e9).max(dim=1).values
        else:
            counts = torch.clamp(self.mask.sum(dim=1, keepdim=True), min=1).to(sims.dtype)
            scaled = (sims / temperature).masked_fill(~valid, -1e9)
            z = temperature * (torch.logsumexp(scaled, dim=1) - torch.log(counts))
        z = torch.where(self.has_chunks[:, None], z, torch.zeros_like(z))
        return _impute_chunkless(z, self.has_chunks)


def arm_pooling(arm: str):
    """Pooling of an arm label. A prefix before the last '-' only names the experiment
    (e.g. ``l0-max`` = max pooling fitted with lambda = 0)."""
    base = arm.rsplit("-", 1)[-1]
    return ("max", None) if base == "max" else ("lme", float(base.split("_")[1]))


# ------------------------------------------------------------------- initialization
def initial_queries(train: Patients, cfg, seed: int) -> torch.Tensor:
    """Method 10's effect-bank start: k-means pool ranked by |DINA score z|, diverse top K.

    The ranking uses Method 10's configured log-mean-exp activations (T=cfg.temperature)
    for every arm, so Q0 is one arm-independent tensor.
    """
    pool = _torch_spherical_kmeans(
        train.H,
        n_clusters=min(int(cfg.initial_pool_size), len(train.H)),
        iterations=int(cfg.kmeans_iterations),
        max_samples=int(cfg.kmeans_sample_chunks),
        seed=int(seed),
    )
    contribution, weights, _ = dina.score(train.y_np, train.t_np, train.dn["a"], train.dn["nu"])
    weights_t = torch.tensor(np.asarray(weights), dtype=torch.float32, device=train.H.device)
    with torch.no_grad():
        z = _torch_standardized_moments(
            train.pooled(pool, "lme", float(cfg.temperature)),
            torch.tensor(np.asarray(contribution), dtype=torch.float32, device=train.H.device),
            weights_t,
            torch.clamp(weights_t.sum(), min=float(cfg.epsilon)),
            epsilon=float(cfg.epsilon),
        )
    chosen = _greedy_diverse_indices(
        pool.cpu().numpy(), np.abs(z.cpu().numpy()), count=int(cfg.n_prototypes),
        max_cosine=float(cfg.initialization_max_cosine)
    )
    return pool[chosen].clone()


# ------------------------------------------------------------------------- fitting
def _standardize(z, center=None, scale=None):
    center = z.mean(dim=0) if center is None else center
    scale = torch.clamp(z.std(dim=0, unbiased=False), min=1e-8) if scale is None else scale
    return (z - center) / scale, center, scale


def lambda_max(x, patients: Patients) -> float:
    """Smallest L1 weight that keeps every beta_k at zero at these features (here: at Q0).

    The Q-steps move the queries, so lambda_max(Q0) does not keep beta at zero after
    training; the lambda grid therefore also carries an explicit null candidate.
    """
    p = patients
    c = dina.constant_effect(p.y_np, p.t_np, p.dn["a"], p.dn["nu"])
    u = p.t_np - p.dn["a"]
    residual = 1.0 / (1.0 + np.exp(-(p.dn["nu"] + u * c))) - p.y_np
    return float(np.max(np.abs((x * (u * residual)[:, None]).mean(axis=0))))


def beta_step(x, patients: Patients, lam: float, warm):
    p = patients
    kwargs = dict(regularization=float(lam), group_ratio=1.0, max_iter=20000)
    try:
        return dina.fit(x, p.y_np, p.t_np, p.dn["a"], p.dn["nu"], initial=warm, **kwargs)
    except (dina.DinaConvergenceError, ValueError):
        return dina.fit(x, p.y_np, p.t_np, p.dn["a"], p.dn["nu"], **kwargs)


def query_regularizer(queries, activations, anchor_queries, cfg):
    """The shared R(Q) of ``fit_soft_contrast_queries`` (diversity, anchor, activation scale)."""
    gram = queries @ queries.T
    query_diversity = (gram - torch.diag_embed(torch.diagonal(gram))).square().mean()
    centered = activations - activations.mean(dim=0, keepdim=True)
    normalized = centered / torch.sqrt(centered.square().sum(dim=0, keepdim=True) + float(cfg.epsilon))
    act_gram = normalized.T @ normalized
    activation_diversity = (act_gram - torch.diag_embed(torch.diagonal(act_gram))).square().mean()
    anchor = (1.0 - torch.sum(queries * anchor_queries, dim=1)).mean()
    scale_penalty = torch.relu(float(cfg.min_activation_sd) - activations.std(dim=0, unbiased=False)).square().mean()
    return (
        float(cfg.query_diversity_weight) * query_diversity
        + float(cfg.activation_diversity_weight) * activation_diversity
        + float(cfg.anchor_weight) * anchor
        + float(cfg.activation_scale_weight) * scale_penalty
    )


def fit_arm(train: Patients, q0, lam_fraction: float, arm: str, cfg, seed: int):
    """Alternate an exact lasso beta-step (dina.fit) with an AdamW Q-step on the DINA loss."""
    pooling, temperature = arm_pooling(arm)
    torch.manual_seed(int(seed))
    with torch.no_grad():
        x0, _, _ = _standardize(train.pooled(q0, pooling, temperature))
    lam_max = lambda_max(x0.cpu().numpy(), train)
    lam = lam_fraction * lam_max
    queries = torch.nn.Parameter(q0.clone())
    optimizer = torch.optim.AdamW([queries], **_adamw_parameters(cfg))
    model, history, diagnostics = None, [], []
    for _ in range(int(cfg.epochs)):
        optimizer.zero_grad(set_to_none=True)
        normalized = F.normalize(queries, dim=1)
        z = train.pooled(normalized, pooling, temperature)
        x, _, _ = _standardize(z)
        # beta-step on the current queries (exact lasso), then a Q-step with beta fixed.
        model = beta_step(x.detach().cpu().numpy(), train, lam, model)
        beta = torch.tensor(model.coefficients, dtype=torch.float32, device=x.device)
        dina_loss = dina.torch_loss(train.y, train.t, train.a, train.nu, model.intercept + x @ beta)
        loss = dina_loss + query_regularizer(normalized, z, q0, cfg)
        # Diagnostics only (no effect on the update): per-query gradient norms of the DINA
        # data term (exactly 0 for a query with beta_k = 0) and of the full objective.
        dina_grad = torch.autograd.grad(dina_loss, queries, retain_graph=True)[0]
        loss.backward()
        diagnostics.append(np.concatenate([
            [float(np.linalg.norm(model.coefficients))],
            torch.linalg.vector_norm(dina_grad, dim=1).detach().cpu().numpy(),
            torch.linalg.vector_norm(queries.grad, dim=1).detach().cpu().numpy(),
        ]))
        torch.nn.utils.clip_grad_norm_([queries], max_norm=float(cfg.gradient_clip_norm))
        optimizer.step()
        with torch.no_grad():  # unit norm and bounded drift from Q0, as in Method 10
            queries.copy_(F.normalize(queries, dim=1))
            difference = queries - q0
            multiplier = torch.clamp(
                float(cfg.max_query_drift)
                / torch.clamp(torch.linalg.vector_norm(difference, dim=1, keepdim=True), min=float(cfg.epsilon)),
                max=1.0,
            )
            queries.copy_(F.normalize(q0 + difference * multiplier, dim=1))
        history.append((float(dina_loss.detach()), float(loss.detach()), int(np.sum(np.abs(model.coefficients) > ZERO_TOL))))
    with torch.no_grad():
        final = F.normalize(queries, dim=1).detach().clone()
        x, center, scale = _standardize(train.pooled(final, pooling, temperature))
    model = beta_step(x.cpu().numpy(), train, lam, model)
    train_loss = dina.loss(train.y_np, train.t_np, train.dn["a"], train.dn["nu"],
                           model.intercept + x.cpu().numpy() @ np.asarray(model.coefficients, float)).mean()
    return {
        "queries": final.cpu(), "q0": q0, "beta0": float(model.intercept),
        "beta": np.asarray(model.coefficients, float), "center": center.cpu(), "scale": scale.cpu(),
        "lambda": float(lam), "lambda_max": float(lam_max), "lambda_fraction": float(lam_fraction),
        "history": np.asarray(history, float), "arm": arm, "train_dina_loss": float(train_loss),
        # columns: ||beta||_2, then K per-query DINA-term gradient norms, then K full-objective norms
        "diagnostics": np.asarray(diagnostics, float).reshape(len(diagnostics), 1 + 2 * len(q0)),
        "drift": torch.linalg.vector_norm(final - q0, dim=1).cpu().numpy(),
    }


def heldout_dina_loss(fit, patients: Patients) -> float:
    pooling, temperature = arm_pooling(fit["arm"])
    with torch.no_grad():
        z = patients.pooled(fit["queries"].to(patients.H.device), pooling, temperature).cpu()
    x = ((z - fit["center"]) / fit["scale"]).numpy()
    x[~patients.has_chunks.cpu().numpy()] = 0.0  # chunkless patients take the training mean, not this set's
    delta = fit["beta0"] + x @ fit["beta"]
    return float(dina.loss(patients.y_np, patients.t_np, patients.dn["a"], patients.dn["nu"], delta).mean())


def constant_dina_loss(train: Patients, patients: Patients) -> float:
    c = dina.constant_effect(train.y_np, train.t_np, train.dn["a"], train.dn["nu"])
    return float(dina.loss(patients.y_np, patients.t_np, patients.dn["a"], patients.dn["nu"], c).mean())


# ----------------------------------------------------------------------- retrieval
def ranking_rows(heldout: Patients, queries: np.ndarray, query_ids=None, **labels) -> pd.DataFrame:
    """Raw-cosine chunk scores R_ij = max_k cos(q_k, h_ij) and the responsible query k*.

    ``query_ids`` maps rows of ``queries`` to their index in the full bank (default: identity),
    so a selected-query list records the original query id.
    """
    if len(queries) == 0:
        return pd.DataFrame()
    query_ids = np.arange(len(queries)) if query_ids is None else np.asarray(query_ids)
    with torch.no_grad():
        q = torch.as_tensor(np.asarray(queries, np.float32), device=heldout.H.device)
        cos = (heldout.H @ q.T).cpu().numpy()
    best = cos.argmax(axis=1)
    frame = pd.DataFrame(
        {
            "patient_row": heldout.rows[heldout.owner],
            "chunk_id": heldout.chunk_ids,
            "query_index": query_ids[best],
            "cosine_score": cos[np.arange(len(cos)), best],
        }
    )
    for key, value in labels.items():
        frame.insert(0, key, value)
    return frame


def query_top_rows(heldout: Patients, queries: np.ndarray, top: int = 50, **labels) -> pd.DataFrame:
    """Each query's own top held-out chunks by raw cosine (per-query identity profile)."""
    with torch.no_grad():
        q = torch.as_tensor(np.asarray(queries, np.float32), device=heldout.H.device)
        cos = (heldout.H @ q.T).cpu().numpy()
    frames = []
    for k in range(cos.shape[1]):
        order = np.lexsort((heldout.chunk_ids, -cos[:, k]))[:top]
        frames.append(pd.DataFrame({"query_id": k, "rank": np.arange(1, len(order) + 1),
                                    "patient_row": heldout.rows[heldout.owner[order]],
                                    "chunk_id": heldout.chunk_ids[order], "cosine_score": cos[order, k]}))
    frame = pd.concat(frames, ignore_index=True)
    for key, value in labels.items():
        frame.insert(0, key, value)
    return frame


# ---------------------------------------------------------------------------- main
def arm_rankings(heldout: Patients, fit: dict, **tag) -> list:
    """The arm's two held-out lists: queries with beta_k != 0 ("selected"; empty when none
    is active) and all K trained queries ("all"). Query ids index the full bank."""
    selected = np.abs(np.asarray(fit["beta"])) > ZERO_TOL
    queries = np.asarray(fit["queries"])
    return [ranking_rows(heldout, queries[selected], np.flatnonzero(selected), **tag, arm=fit["arm"], variant="selected"),
            ranking_rows(heldout, queries, **tag, arm=fit["arm"], variant="all")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cohort-name", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--nuisance-dir", required=True)
    parser.add_argument("--outer", type=int, required=True)
    parser.add_argument("--seed", required=True, help="repeat index, or a comma list run in one process")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--lambda-fractions", default="null,1.0,0.5,0.25,0.1,0.03",
                        help="fractions of lambda_max(Q0); 'null' = all beta_k = 0 (constant effect)")
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override Method 10's query epochs (0 = LASSO on the untrained Q0 features)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    global DEVICE
    DEVICE = torch.device(args.device)
    arms = args.arms.split(",")
    seeds = [int(v) for v in str(args.seed).split(",")]
    fractions = [v if v == NULL else float(v) for v in args.lambda_fractions.split(",")]
    fitted_fractions = [f for f in fractions if f != NULL]
    fingerprint = code_fingerprint()
    cohort = Cohort(Path(args.run_dir), args.dataset)
    cfg = cohort.witness if args.epochs is None else dataclasses.replace(cohort.witness, epochs=args.epochs)
    nuisance_dir = Path(args.nuisance_dir)
    split = cohort.splits[args.outer]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Patient sets and nuisances do not depend on the repeat seed: build them once.
    inner_sets = []
    for j in range(1, args.inner_folds + 1):
        frame = pd.read_parquet(nuisance_dir / f"outer{args.outer}_inner{j}.parquet")
        inner_sets.append((
            Patients(cohort, frame.loc[frame.role == "train_oof", "row_id"], frame[frame.role == "train_oof"]),
            Patients(cohort, frame.loc[frame.role == "inner_validation", "row_id"],
                     frame[frame.role == "inner_validation"]),
        ))
    frame = pd.read_parquet(nuisance_dir / f"outer{args.outer}_full.parquet")
    train_full = Patients(cohort, split["fit_row_ids"], frame[frame.role == "train_oof"])
    heldout = Patients(cohort, split["heldout_row_ids"], frame[frame.role == "outer_heldout"])
    if set(train_full.rows) & set(heldout.rows):
        raise RuntimeError("outer-training and held-out patients overlap")

    for seed in seeds:
        stem = f"{args.cohort_name}_outer{args.outer}_seed{seed}"
        if (out / f"{stem}_summary.json").exists():
            continue
        run_repeat(seed, args, arms, fractions, fitted_fractions, fingerprint, cohort, cfg, inner_sets,
                   train_full, heldout, out / stem)


def run_repeat(seed, args, arms, fractions, fitted_fractions, fingerprint, cohort, cfg, inner_sets, train, heldout,
               stem: Path) -> None:
    """One repeat: inner CV for lambda per arm on shared starts, refit, held-out rankings."""
    started = time.time()
    tag = dict(cohort=args.cohort_name, outer_fold=args.outer, repeat=seed)
    base_seed = 1000 * seed + 10 * args.outer

    # Inner CV over Method 10's query subfolds: choose lambda per arm by held-out DINA loss.
    inner_loss = {arm: np.zeros((args.inner_folds, len(fractions))) for arm in arms}
    seconds = {arm: {"inner_cv": 0.0, "refit": 0.0} for arm in arms}
    inner_constant = np.zeros(args.inner_folds)
    for j, (inner_train, valid) in enumerate(inner_sets, start=1):
        q0 = initial_queries(inner_train, cfg, base_seed + j)
        null_loss = constant_dina_loss(inner_train, valid)
        inner_constant[j - 1] = null_loss
        for arm in arms:
            for f, fraction in enumerate(fractions):
                if fraction == NULL:
                    inner_loss[arm][j - 1, f] = null_loss
                    continue
                tick = time.perf_counter()
                fit = fit_arm(inner_train, q0, fraction, arm, cfg, base_seed + j)
                seconds[arm]["inner_cv"] += time.perf_counter() - tick
                inner_loss[arm][j - 1, f] = heldout_dina_loss(fit, valid)
        print(json.dumps({**tag, "inner_fold": j, "elapsed_s": round(time.time() - started)}), flush=True)

    # Refit on all outer-training rows with each arm's selected lambda; score outer held-out rows.
    q0 = initial_queries(train, cfg, base_seed)
    rankings = [ranking_rows(heldout, q0.cpu().numpy(), **tag, arm="init", variant="all")]
    query_top = [query_top_rows(heldout, q0.cpu().numpy(), **tag, arm="init")]
    params, summary = {"q0": q0.cpu().numpy()}, []
    for arm in arms:
        mean_loss = inner_loss[arm].mean(axis=0)
        # Grid runs from most to least regularized; numerical ties go to the sparser candidate.
        chosen = int(np.flatnonzero(mean_loss <= mean_loss.min() + LOSS_TIE_TOL)[0])
        null_chosen = fractions[chosen] == NULL
        # The null model selects no query; the "all" list then uses queries trained at the
        # largest fitted lambda so the all-query ablation still exists for this job.
        refit_fraction = max(fitted_fractions) if null_chosen else fractions[chosen]
        tick = time.perf_counter()
        fit = fit_arm(train, q0, refit_fraction, arm, cfg, base_seed)
        seconds[arm]["refit"] = time.perf_counter() - tick
        if null_chosen:
            fit["beta"] = np.zeros_like(fit["beta"])
            fit["beta0"] = float(dina.constant_effect(train.y_np, train.t_np, train.dn["a"], train.dn["nu"]))
        selected, queries = np.abs(fit["beta"]) > ZERO_TOL, fit["queries"].numpy()
        rankings.extend(arm_rankings(heldout, fit, **tag))
        query_top.append(query_top_rows(heldout, queries, **tag, arm=arm))
        for key in ("queries", "beta", "drift", "history", "diagnostics"):
            params[f"{arm}__{key}"] = np.asarray(fit[key])
        params[f"{arm}__beta0"] = np.asarray(fit["beta0"])
        params[f"{arm}__selected"] = selected
        params[f"{arm}__inner_loss"] = inner_loss[arm]
        summary.append({
            **tag, "arm": arm, "lambda_fraction": fractions[chosen], "null_chosen": null_chosen,
            "refit_lambda_fraction": refit_fraction, "lambda": fit["lambda"],
            "lambda_max": fit["lambda_max"], "inner_cv_loss": float(mean_loss[chosen]),
            "inner_cv_loss_by_fraction": dict(zip(map(str, fractions), map(float, mean_loss))),
            "n_active": int(selected.sum()), "zero_active_queries": bool(selected.sum() == 0),
            "beta": fit["beta"].tolist(), "beta0": fit["beta0"],
            "mean_drift": float(fit["drift"].mean()),
            "heldout_dina_loss": heldout_dina_loss(fit, heldout),
            "heldout_constant_dina_loss": constant_dina_loss(train, heldout),
            "train_dina_loss_first_last": ([float(fit["history"][0, 0]), float(fit["history"][-1, 0])]
                                           if len(fit["history"]) else None),
            "train_dina_loss": fit["train_dina_loss"],
            "train_constant_dina_loss": constant_dina_loss(train, train),
            "inner_cv_constant_loss": float(inner_constant.mean()),
            "beta_l2": float(np.linalg.norm(fit["beta"])), "beta_max_abs": float(np.max(np.abs(fit["beta"]))),
            "dina_grad_norm_first_last": ([float(fit["diagnostics"][0, 1:1 + len(queries)].mean()),
                                           float(fit["diagnostics"][-1, 1:1 + len(queries)].mean())]
                                          if len(fit["diagnostics"]) else None),
            "total_grad_norm_first_last": ([float(fit["diagnostics"][0, 1 + len(queries):].mean()),
                                            float(fit["diagnostics"][-1, 1 + len(queries):].mean())]
                                           if len(fit["diagnostics"]) else None),
            "max_query_cosine": float(np.max(np.triu(queries @ queries.T, 1))),
            "inner_cv_seconds": round(seconds[arm]["inner_cv"], 1), "refit_seconds": round(seconds[arm]["refit"], 1),
        })
    if seed == 0:  # frozen production Method 10 effect bank (no refit), same held-out rows
        stored = np.load(cohort.run_dir / f"components/neural_queries/outer_{args.outer:03d}_full/queries.npz")
        rankings.append(ranking_rows(heldout, stored["effect_queries"], **tag, arm="original_m10", variant="all"))

    pd.concat([r for r in rankings if len(r)], ignore_index=True).to_parquet(f"{stem}_rankings.parquet", index=False)
    pd.concat(query_top, ignore_index=True).to_parquet(f"{stem}_query_top.parquet", index=False)
    np.savez_compressed(f"{stem}_params.npz", **params)
    # The summary is written last: its presence marks the repeat complete.
    Path(f"{stem}_summary.json").write_text(json.dumps(
        {"job": tag, "arms": arms, "lambda_fractions": fractions, "seconds": round(time.time() - started, 1),
         "heldout_patients": int(len(heldout.rows)), "heldout_eligible_chunks": int(len(heldout.chunk_ids)),
         "witness_config": cfg.to_dict(), "dropped_query_config_keys": cohort.dropped_config_keys,
         "code": fingerprint,
         "fits": summary}, indent=1, default=str))
    print(json.dumps({**tag, "done_s": round(time.time() - started)}), flush=True)

if __name__ == "__main__":
    main()
