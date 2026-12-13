#!/usr/bin/env python
"""Peak GPU memory, time, and host memory of the round presets at large context sizes.

Run on the training GPU before a launch that raises the context ceiling::

    python scripts/profile_pfn_context_scaling.py tabular --out OUT_DIR
    python scripts/profile_pfn_context_scaling.py multimodal --out OUT_DIR

``tabular`` builds a randomly initialized SparseTabularCausalPFN from the preset's model settings
and, per context size N and feature count P, times one study's synthesis (CPU, the preset's
prior without the program library so P is the requested count), one training forward and
backward pass (the training loss, in train mode, with the model's gradient checkpointing), and
one sealed-style inference (full-context prediction plus the 5-fold cross-fitted nuisances).
``multimodal`` measures a connected Stage 3 warmup pass through the temporal encoder and
the hybrid head, including the preset's auxiliary learned-column loss. It also times the
encoder and tabular head separately. Synthetic notes have a heavy-tailed mention count per
note. The explicit columns are simulated, so timings exclude record assembly, structured
events, and optimizer state. Each cell records peak GPU allocation, seconds and host RSS. A cell that runs
out of GPU memory is recorded as ``oom`` and the later, larger cells of that P are skipped.

The projection fits seconds per training episode as ``a + b N + c N^2`` over the measured sizes
for each P and integrates it over the preset's log-uniform context distribution: GPU seconds
per optimizer step (``grad_accum_steps`` episodes), and the wall time of the preset's steps.
Synthesis runs in ``--num-workers`` processes one step ahead, so a step takes the larger of the
GPU time and the synthesis time divided by the workers. Evaluation passes are not included.

Writes ``OUT_DIR/profile_{kind}.json`` and ``.md``. Nothing here reads data or oracle files.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def host_rss_gib() -> float:
    """Current resident set size of this process (GiB)."""

    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, IndexError):
        return float("nan")


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _sync(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_gib(torch, device) -> float | None:
    return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None


def fit_quadratic(sizes: list[int], seconds: list[float]) -> tuple[float, float, float] | None:
    """Least-squares ``a + b N + c N^2`` with nonnegative curvature. Return ``None`` with fewer than two points."""

    if len(sizes) < 2:
        return None
    n = np.asarray(sizes, dtype=np.float64)
    t = np.asarray(seconds, dtype=np.float64)
    cols = [np.ones_like(n), n, n**2] if len(sizes) >= 3 else [np.ones_like(n), n**2]
    coef, *_ = np.linalg.lstsq(np.stack(cols, axis=1), t, rcond=None)
    if coef[-1] < 0:
        linear, *_ = np.linalg.lstsq(np.stack([np.ones_like(n), n], axis=1), t, rcond=None)
        return float(linear[0]), float(linear[1]), 0.0
    if len(sizes) >= 3:
        return float(coef[0]), float(coef[1]), float(coef[2])
    return float(coef[0]), 0.0, float(coef[1])


def log_uniform_mean(fn, lo: float, hi: float, points: int = 4001) -> float:
    """Mean of ``fn(N)`` for ``log N`` uniform on ``[log lo, log hi]``."""

    grid = np.exp(np.linspace(math.log(lo), math.log(hi), points))
    return float(np.mean([fn(x) for x in grid]))


def project(cells: list[dict], *, lo: int, hi: int, grad_accum: int, steps: int, workers: int,
            time_key: str = "train_s", synth_key: str = "synth_s") -> dict[str, Any]:
    """Per P: the fitted cost curve, mean seconds per episode under log-uniform N, and the
    projected seconds per step and wall time."""

    out: dict[str, Any] = {}
    for p in sorted({c["p"] for c in cells}):
        ok = [c for c in cells if c["p"] == p and isinstance(c.get(time_key), float)]
        fit = fit_quadratic([c["n"] for c in ok], [c[time_key] for c in ok])
        sfit = fit_quadratic([c["n"] for c in ok if isinstance(c.get(synth_key), float)],
                             [c[synth_key] for c in ok if isinstance(c.get(synth_key), float)])
        if fit is None:
            out[str(p)] = {"fit": None, "note": "fewer than two measured sizes"}
            continue
        a, b, c = fit
        gpu_ep = log_uniform_mean(lambda x, a=a, b=b, c=c: max(a + b * x + c * x * x, 0.0), lo, hi)
        entry: dict[str, Any] = {"fit_seconds": {"a": a, "b": b, "c": c}, "gpu_s_per_episode": gpu_ep,
                                 "gpu_s_per_step": gpu_ep * grad_accum}
        step_s = gpu_ep * grad_accum
        if sfit is not None:
            sa, sb, sc = sfit
            synth_ep = log_uniform_mean(lambda x, sa=sa, sb=sb, sc=sc: max(sa + sb * x + sc * x * x, 0.0), lo, hi)
            entry["synth_s_per_episode"] = synth_ep
            entry["synth_s_per_step_with_workers"] = synth_ep * grad_accum / max(workers, 1)
            step_s = max(step_s, entry["synth_s_per_step_with_workers"])
        entry["s_per_step"] = step_s
        entry["wall_hours"] = step_s * steps / 3600.0
        out[str(p)] = entry
    return out


def _markdown(report: dict[str, Any]) -> str:
    lines = [f"# Context-scaling profile: {report['kind']} ({report['preset']})", "",
             f"Device: {report['device_name']}; torch {report['torch']}; host {report['host']}.", "",
             "| N | P | synth s | train s | train peak GiB | infer s | infer peak GiB | RSS GiB | status |",
             "|---|---|---|---|---|---|---|---|---|"]

    def f(v, fmt="{:.2f}"):
        return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else "—"

    for c in report["cells"]:
        p_label = f"{c['p']} (units {c['units']})" if "units" in c else c["p"]
        lines.append(f"| {c['n']} | {p_label} | {f(c.get('synth_s'))} | {f(c.get('train_s'))} | "
                     f"{f(c.get('train_peak_gib'))} | {f(c.get('infer_s'))} | {f(c.get('infer_peak_gib'))} | "
                     f"{f(c.get('rss_gib'))} | {c.get('status', 'ok')} |")
    run = report["run"]
    lines += ["", (f"Projection: N log-uniform on [{run['min_context_size']}, {run['context_size']}], "
                   f"{run['grad_accum_steps']} episodes per step, {run['steps']} steps, {report['num_workers']} "
                   "synthesis workers (evaluation passes not included)."), "",
              "| P or units | GPU s/episode | GPU s/step | synth s/step (workers) | s/step | wall h |",
              "|---|---|---|---|---|---|"]
    for p, e in report["projection"].items():
        if e.get("fit_seconds") is None:
            lines.append(f"| {p} | — | — | — | — | — |")
            continue
        lines.append(f"| {p} | {f(e['gpu_s_per_episode'])} | {f(e['gpu_s_per_step'])} | "
                     f"{f(e.get('synth_s_per_step_with_workers'))} | {f(e['s_per_step'])} | "
                     f"{f(e['wall_hours'], '{:.1f}')} |")
    return "\n".join(lines) + "\n"


def _write(out_dir: Path, kind: str, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"profile_{kind}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"profile_{kind}.md").write_text(_markdown(report), encoding="utf-8")
    print(_markdown(report), flush=True)


def _base_report(kind: str, preset_name: str, torch, device, num_workers: int) -> dict[str, Any]:
    return {"kind": kind, "preset": preset_name, "torch": torch.__version__, "host": platform.node(),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "num_workers": num_workers, "cells": []}


def _tabular_cell(cell, model, predictor, prior, n: int, p: int, query: int, device, repeats: int) -> bool:
    """Synthesis, training-pass, and inference measurements of one (N, P) cell; True on OOM."""

    import torch

    from oci.evaluation.pfn_inference import pfn_cohort_prediction
    from oci.tabular_pfn.prior import sample_tabular_study

    t0 = time.perf_counter()
    ep = sample_tabular_study(2 * (1000 + n), n + query, num_features=p, prior=prior)
    cell["synth_s"] = time.perf_counter() - t0
    cell["p_realized"] = int(ep["meta"]["p"])
    tensors = {k: torch.from_numpy(np.ascontiguousarray(ep[k])) for k in ("X", "M", "t", "y")}
    try:
        for rep in range(repeats):
            model.train()
            model.zero_grad(set_to_none=True)
            _reset_peak(torch, device)
            _sync(torch, device)
            t0 = time.perf_counter()
            X = tensors["X"].to(device)
            M = tensors["M"].to(device)
            t = tensors["t"].to(device)
            y = tensors["y"].to(device)
            oracle = torch.from_numpy(np.stack([ep["true_y0"][n:], ep["true_y1"][n:]], axis=1)).to(device)
            out_logits, prop_logits, scale, mem = model(X[:n], t[:n], y[:n], X[n:], M_ctx=M[:n], M_q=M[n:])
            loss, _ = model.loss_components(
                out_logits, prop_logits, scale, oracle, torch.from_numpy(ep["true_propensity"][n:]).to(device),
                role_logits=mem.role_logits, nuis_screen_logits=mem.nuis_screen_logits,
                mod_screen_logits=mem.mod_screen_logits, true_roles=torch.from_numpy(ep["roles"]).to(device))
            loss.backward()
            _sync(torch, device)
            if rep == repeats - 1:
                cell["train_s"] = time.perf_counter() - t0
                cell["train_peak_gib"] = _peak_gib(torch, device)
            del out_logits, prop_logits, scale, mem, loss, X, M, t, y, oracle
        model.zero_grad(set_to_none=True)
        model.eval()
        _reset_peak(torch, device)
        _sync(torch, device)
        t0 = time.perf_counter()
        pfn_cohort_prediction(predictor, ep["X"][:n], ep["t"][:n], ep["y"][:n], ep["X"][n:],
                              M_ctx=ep["M"][:n], M_q=ep["M"][n:], cohort_id="profile", method="profile",
                              crossfit_folds=5)
        _sync(torch, device)
        cell["infer_s"] = time.perf_counter() - t0
        cell["infer_peak_gib"] = _peak_gib(torch, device)
        return False
    except torch.cuda.OutOfMemoryError:
        cell["status"] = "oom"
        model.zero_grad(set_to_none=True)
        return True


# ---------------------------------------------------------------------------
# Tabular


def profile_tabular(args) -> dict[str, Any]:
    from dataclasses import replace

    import torch

    from oci.evaluation.pfn_inference import tabular_pfn_predictor
    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
    from oci.tabular_pfn.presets import get_preset
    from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
    from oci.tabular_pfn.training import disable_cudnn_attention

    disable_cudnn_attention()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    preset = get_preset(args.preset)
    run = dict(preset["run"])
    query = int(run["query_size"])
    prior = replace(PriorConfig(**{**preset["prior"], "library_path": None}), design_split="train")
    torch.manual_seed(0)
    model = SparseTabularCausalPFN(TabularModelConfig(**preset["model"])).to(device)
    predictor = tabular_pfn_predictor(model, device)
    report = _base_report("tabular", args.preset, torch, device, args.num_workers)
    report["run"] = {k: run[k] for k in ("min_context_size", "context_size", "grad_accum_steps", "steps", "query_size")}
    sample_tabular_study(1, 64 + query, num_features=min(args.features), prior=prior)  # warm caches and imports
    for p in args.features:
        oom = False
        for n in args.sizes:
            cell: dict[str, Any] = {"n": n, "p": p}
            report["cells"].append(cell)
            if oom:
                cell["status"] = "skipped after oom"
                continue
            oom = _tabular_cell(cell, model, predictor, prior, n, p, query, device, args.repeats)
            cell["rss_gib"] = host_rss_gib()
            cell["peak_rss_gib"] = peak_rss_gib()
            gc.collect()
            print(json.dumps(cell), flush=True)
    report["projection"] = project(report["cells"], lo=run["min_context_size"], hi=run["context_size"],
                                   grad_accum=run["grad_accum_steps"], steps=run["steps"], workers=args.num_workers)
    return report


# ---------------------------------------------------------------------------
# Multimodal


def synthetic_note_stream(n_patients: int, *, notes: int, units: int, mentions: int, dim: int, seed: int):
    """A host-resident note stream as Streams A and C build it (float16 chunk and mention
    embeddings), with the same notes, units, and mentions for every patient."""

    import torch

    from oci.longitudinal.note_numbers import NoteNumericStreamData, days_to_event_times

    rng = np.random.default_rng(seed)
    days = sorted(-float(d) for d in rng.integers(1, 366, size=notes))
    total = n_patients * notes
    base = np.repeat(np.arange(n_patients, dtype=np.int64) * notes, 1)

    def note_index(per_patient: int) -> torch.Tensor:
        local = (np.arange(per_patient, dtype=np.int64) * notes) // max(per_patient, 1)
        return torch.from_numpy((base[:, None] + local[None, :]).reshape(-1))

    # Keep a fixed patient total while concentrating mentions in a few long notes.
    # Group by note as in the real caches, without materializing a patient x mention x note matrix.
    weights = rng.pareto(1.5, size=(n_patients, notes)) + 1
    counts = rng.multinomial(mentions, weights / weights.sum(axis=1, keepdims=True))
    mention_ids = np.repeat(np.arange(total, dtype=np.int64), counts.ravel())
    gen = torch.Generator().manual_seed(seed)
    return NoteNumericStreamData(
        note_embs=torch.randn(total, dim, generator=gen),
        note_times=torch.tensor(days_to_event_times(days), dtype=torch.float32).repeat(n_patients, 1),
        note_days=[days] * n_patients,
        note_lengths=[notes] * n_patients,
        mention_ctx=torch.randn(n_patients * mentions, dim, generator=gen).half(),
        mention_vals=torch.randn(n_patients * mentions, generator=gen),
        mention_note_idx=torch.from_numpy(mention_ids),
        chunk_embs=torch.randn(n_patients * units, dim, generator=gen).half(),
        chunk_note_idx=note_index(units),
        note_type_ids=torch.from_numpy(rng.integers(0, 15, size=total)),
    )


def stream_host_gib(n_patients: int, *, notes: int, units: int, mentions: int, dim: int) -> float:
    return n_patients * (notes * (dim * 4 + 12 + 8) + units * (dim * 2 + 8) + mentions * (dim * 2 + 12)) / 2**30


def _connected_pass(model, stream, ep, n, device, precision, grad_patients, aux_weight, floor, seed, screen):
    """Time one real training graph with simulated explicit columns and cached notes."""
    import torch

    from oci.longitudinal.multimodal_pfn import _backward_study, _SequentialAux

    def tensor(key):
        return torch.as_tensor(ep[key], device=device, dtype=torch.float32)

    x = tensor("X").masked_fill(tensor("M").bool(), float("nan"))
    oracle = torch.stack([tensor("true_y0")[n:], tensor("true_y1")[n:]], dim=1)
    prop = tensor("true_propensity")[n:]
    aux = _SequentialAux() if aux_weight else None
    ol, pl, sc, memory = model.forward_notes_only_from_explicit(
        x[:n], x[n:], stream.slice_patients(0, n), stream.slice_patients(n, len(x)),
        tensor("t")[:n], tensor("y")[:n], precision=precision, aux_z_collector=aux,
        encoder_grad_patients=grad_patients, encoder_grad_seed=seed, learned_gate_floor=floor,
        always_screen_learned_cols=screen,
    )
    del memory
    loss, _ = model.tabular_head.loss_components(ol, pl, sc, oracle, prop, true_roles=None)
    logged = []
    if not _backward_study(model, loss, aux, oracle, prop, aux_weight, 1, logged) or (aux_weight and not logged):
        raise RuntimeError("Connected profile did not complete a finite training pass")
    return logged[0] if logged else None


def profile_multimodal(args) -> dict[str, Any]:
    from dataclasses import replace
    from types import SimpleNamespace

    import torch

    from oci.evaluation.pfn_inference import tabular_pfn_predictor
    from oci.longitudinal.multimodal_pfn import (
        MultimodalTabularPFN,
        _temporary_freeze_tabular_head,
        model_config_from_args,
        parse_train_args,
    )
    from oci.longitudinal.multimodal_pfn_presets import get_preset as get_mm_preset
    from oci.longitudinal.training import _autocast
    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
    from oci.tabular_pfn.presets import get_preset as get_tab_preset
    from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
    from oci.tabular_pfn.training import disable_cudnn_attention

    disable_cudnn_attention()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    train = get_mm_preset(args.preset)["train"]
    parsed, _ = parse_train_args(["train", "--preset", args.preset, "--run-dir", str(args.out / "unused_run")])
    cfg = model_config_from_args(parsed)
    grad_patients = train.get("encoder_grad_patients") if args.encoder_grad_patients is None else (
        args.encoder_grad_patients or None)
    query = int(train.get("rich_query_size", train["query_size"]))
    torch.manual_seed(0)
    explicit = args.head_features - cfg.learned_temporal_dim
    if explicit < 1:
        raise ValueError("--head-features must exceed the learned temporal width")
    tab = get_tab_preset(args.tabular_preset)
    prior = replace(PriorConfig(**{**tab["prior"], "library_path": None}), design_split="train")
    head = SparseTabularCausalPFN(TabularModelConfig(**tab["model"])).to(device)
    # Precomputed features bypass the text backbone in this pass.
    model = MultimodalTabularPFN(torch.nn.Identity(), SimpleNamespace(pad_token="[PAD]"), head, cfg).to(device)
    encoder = model.temporal_encoder
    aux_weight = float(train.get("aux_z_loss_weight", 0.0))
    floor = float(train.get("learned_gate_floor", 0.0))
    freeze = cfg.freeze_tabular_head or int(train.get("tabular_freeze_steps", 0)) > 0
    screen = True if train.get("screen_learned_during_warmup_only") and train.get("temporal_warmup_steps") else None
    predictor = tabular_pfn_predictor(head, device)
    report = _base_report("multimodal", args.preset, torch, device, args.num_workers)
    report["run"] = {"min_context_size": train["min_context_size"], "context_size": train["context_size"],
                     "grad_accum_steps": train["grad_accum_steps"], "steps": train["steps"], "query_size": query}
    report["encoder"] = {"encoder_grad_patients": grad_patients, "temporal_chunk_size": cfg.temporal_chunk_size,
                         "notes": args.notes, "mentions_per_unit": args.mentions_per_unit,
                         "head_features": args.head_features, "precision": args.precision}
    sample_tabular_study(1, 64 + query, num_features=args.head_features, prior=prior)
    for units in args.units:
        mentions = round(units * args.mentions_per_unit)
        oom = False
        for n in args.sizes:
            cell: dict[str, Any] = {"n": n, "p": args.head_features, "units": units, "mentions": mentions}
            report["cells"].append(cell)
            need = stream_host_gib(n + query, notes=args.notes, units=units, mentions=mentions, dim=cfg.note_hidden_dim)
            cell["stream_host_gib"] = need
            if oom or need > args.max_host_gib:
                cell["status"] = "skipped after oom" if oom else f"skipped: stream needs {need:.1f} GiB of host memory"
                continue
            stream = synthetic_note_stream(n + query, notes=args.notes, units=units, mentions=mentions,
                                           dim=cfg.note_hidden_dim, seed=n + units)
            cell["max_mentions_per_note"] = int(torch.bincount(stream.mention_note_idx, minlength=1).max())
            cell["aux_z_weight"] = aux_weight
            cell["warmup_head_frozen"] = freeze
            phase = "connected"
            try:
                ep = sample_tabular_study(2 * (1000 + n), n + query, num_features=explicit, prior=prior)
                for rep in range(args.repeats):
                    model.train()
                    model.zero_grad(set_to_none=True)
                    _reset_peak(torch, device)
                    _sync(torch, device)
                    t0 = time.perf_counter()
                    with _temporary_freeze_tabular_head(model, freeze):
                        cell["aux_z_loss"] = _connected_pass(
                            model, stream, ep, n, device, args.precision, grad_patients, aux_weight, floor,
                            1000 + rep, screen,
                        )
                    _sync(torch, device)
                    cell["train_s"] = time.perf_counter() - t0
                    cell["train_peak_gib"] = _peak_gib(torch, device)
                del ep
                model.zero_grad(set_to_none=True)
                phase = "encoder"
                for rep in range(args.repeats):
                    encoder.train()
                    encoder.zero_grad(set_to_none=True)
                    _reset_peak(torch, device)
                    _sync(torch, device)
                    t0 = time.perf_counter()
                    kw = {} if grad_patients is None else {"context_count": n, "grad_patients": int(grad_patients),
                                                           "grad_seed": 1000 + rep}
                    with _autocast(device, args.precision):
                        z = encoder(None, note_stream=stream, **kw)
                    z.float().pow(2).mean().backward()
                    _sync(torch, device)
                    if rep == args.repeats - 1:
                        cell["encoder_train_s"] = time.perf_counter() - t0
                        cell["encoder_train_peak_gib"] = _peak_gib(torch, device)
                    del z
                encoder.zero_grad(set_to_none=True)
                encoder.eval()
                _reset_peak(torch, device)
                _sync(torch, device)
                t0 = time.perf_counter()
                with torch.inference_mode(), _autocast(device, args.precision):
                    encoder(None, note_stream=stream)
                _sync(torch, device)
                cell["encoder_infer_s"] = time.perf_counter() - t0
                cell["encoder_infer_peak_gib"] = _peak_gib(torch, device)
            except torch.cuda.OutOfMemoryError:
                cell["status"] = f"oom ({phase})"
                model.zero_grad(set_to_none=True)
                oom = True
            cell["rss_gib"] = host_rss_gib()
            del stream
            gc.collect()
            if not oom:
                head_cell: dict[str, Any] = {}
                # The isolated baseline always measures trainable tabular parameters.
                if cfg.freeze_tabular_head:
                    head.requires_grad_(True)
                oom = _tabular_cell(head_cell, head, predictor, prior, n, args.head_features, query, device, args.repeats)
                if cfg.freeze_tabular_head:
                    head.requires_grad_(False)
                cell.update({f"head_{k}": v for k, v in head_cell.items() if k != "status"})
                if oom:
                    cell["status"] = "oom (head)"
                else:
                    cell["synth_s"] = head_cell["synth_s"]
                    cell["infer_s"] = cell["encoder_infer_s"] + head_cell["infer_s"]
                    cell["infer_peak_gib"] = max(cell["encoder_infer_peak_gib"] or 0.0, head_cell["infer_peak_gib"] or 0.0) \
                        if device.type == "cuda" else None
            cell["peak_rss_gib"] = peak_rss_gib()
            print(json.dumps(cell), flush=True)
    by_units: dict[str, Any] = {}
    for units in args.units:
        cells = [dict(c, p=units) for c in report["cells"] if c.get("units") == units]
        by_units[f"units={units}"] = project(cells, lo=train["min_context_size"], hi=train["context_size"],
                                             grad_accum=train["grad_accum_steps"], steps=train["steps"],
                                             workers=args.num_workers, synth_key="no_synth")[str(units)]
    report["projection"] = by_units
    return report


# ---------------------------------------------------------------------------


def _int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind, preset in (("tabular", "SparseTabularCausalPFN_programs_round01"),
                         ("multimodal", "MultimodalTabularPFN_programs_round01")):
        p = sub.add_parser(kind)
        p.add_argument("--preset", default=preset)
        p.add_argument("--sizes", default="2000,5000,10000,20000", type=_int_list, help="context sizes N (ascending)")
        p.add_argument("--repeats", type=int, default=2, help="training passes per cell (the last is timed)")
        p.add_argument("--num-workers", type=int, default=12, help="synthesis workers assumed by the projection")
        p.add_argument("--device", default="cuda")
        p.add_argument("--out", type=Path, required=True)
        if kind == "tabular":
            p.add_argument("--features", default="500,3500", type=_int_list, help="feature counts P")
        else:
            p.add_argument("--tabular-preset", default="SparseTabularCausalPFN_programs_round01",
                           help="tabular preset whose model settings the Stage-3 head shares")
            p.add_argument("--head-features", type=int, default=940,
                           help="head columns: explicit features (908 for the rich preset with structured "
                           "modalities) plus the learned ones")
            p.add_argument("--units", default="400,650", type=_int_list,
                           help="chunk embeddings per patient (rich-records median ~350, p90 ~650; cap 2,048)")
            p.add_argument("--notes", type=int, default=44, help="notes per patient")
            p.add_argument("--mentions-per-unit", type=float, default=1.4, help="numeric mentions per chunk")
            p.add_argument("--max-host-gib", type=float, default=60.0,
                           help="skip cells whose synthetic note stream needs more host memory")
            p.add_argument("--precision", default="auto", help="encoder autocast precision (as in training)")
            p.add_argument("--encoder-grad-patients", type=int, default=None,
                           help="context patients with encoder gradients (default: the preset's; 0: every patient)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.sizes != sorted(args.sizes):
        raise SystemExit("--sizes must be ascending")
    report = profile_tabular(args) if args.kind == "tabular" else profile_multimodal(args)
    _write(args.out, args.kind, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
