"""Benchmark exact PFN ridge implementations with a trusted mixed checkpoint.

One process uses one CUDA device. No optimizer steps or clinical records.
The two variants share weights and observations. The training measurement
backpropagates the ordinary model loss through detached memory leaves first,
then times just the resulting vector-Jacobian product through condition().
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from oci.tabular_pfn import model as tabular
from oci.tabular_pfn import ridge
from oci.tabular_pfn import training as tr
from oci.tabular_pfn.prior import sample_tabular_study


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _episode(prior, size, p, kind, seed, nq=64):
    prior = dataclasses.replace(
        prior, design_split="train",
        continuous_outcome_prob=float(kind == "continuous"),
        survival_outcome_prob=float(kind == "rmst"),
    )
    ep = sample_tabular_study(seed, size + nq, num_features=p, prior=prior)
    if ep["X"].shape != (size + nq, p) or ep["meta"].get("outcome_type", "binary") != kind:
        raise ValueError("Simulator did not produce the requested benchmark case")
    return ep


def _detach_tree(value, pairs):
    # Query and the role losses read several tensors more than once.
    # Keep identity so autograd accumulates all paths into a single VJP.
    if isinstance(value, torch.Tensor):
        if not value.requires_grad:
            return value
        if id(value) not in pairs:
            pairs[id(value)] = (value, value.detach().requires_grad_())
        return pairs[id(value)][1]
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(value, **{
            field.name: _detach_tree(getattr(value, field.name), pairs)
            for field in dataclasses.fields(value)
        })
    if isinstance(value, list):
        return [_detach_tree(x, pairs) for x in value]
    if isinstance(value, tuple):
        return tuple(_detach_tree(x, pairs) for x in value)
    return value


@contextmanager
def _sections():
    # A checkpoint retains its bound method even after the class patch is
    # undone. Only the original condition() forward pass owns these events.
    events = {}
    active = set()
    collecting = True

    def timed(f, key):
        def call(*args, **kwargs):
            if not collecting or key in active:
                return f(*args, **kwargs)
            active.add(key)
            try:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                ret = f(*args, **kwargs)
                end.record()
                events.setdefault(key, []).append((start, end))
                return ret
            finally:
                active.remove(key)
        return call

    layer = tabular._TabularTwoWayLayer
    with patch.object(tabular, "_fit_ard_loo_cv_ridge", timed(tabular._fit_ard_loo_cv_ridge, "ridge")), \
        patch.object(layer, "slot_mix", timed(layer.slot_mix, "slot")), \
        patch.object(layer, "sample_mix", timed(layer.sample_mix, "sample")):
        try:
            yield events
        finally:
            collecting = False


def _query(net, data, n, mem, scale):
    logits, prop = net.query(data["X"][n:], mem, scale, M_q=data["M"][n:])
    means = net.risk_stats(logits, scale)[0]
    preds = torch.cat([means, means.diff(dim=-1), prop.sigmoid().reshape(-1, 1)], -1)
    return logits, prop, preds


def _train_loss(net, data, n, mem, scale, logits, prop):
    target = torch.stack([data["true_y0"][n:], data["true_y1"][n:]], dim=1)
    loss, _ = net.loss_components(
        logits, prop, scale, target, data["true_propensity"][n:],
        role_logits=mem.role_logits, nuis_screen_logits=mem.nuis_screen_logits,
        mod_screen_logits=mem.mod_screen_logits, true_roles=data["roles"],
        ard_tau=mem.last_ard_tau,
    )
    return loss


def _vjp(pairs, loss):
    originals, leaves = zip(*pairs.values(), strict=True)
    grads = torch.autograd.grad(loss, leaves, allow_unused=True)
    return [(x, g) for x, g in zip(originals, grads, strict=True) if g is not None]


def _measure(net, data, n, kind, train, precision, attention):
    net.train(train)
    net.zero_grad(set_to_none=True)
    net.cfg = dataclasses.replace(net.cfg, ridge_precision=precision, attention_precision=attention)
    torch.manual_seed(1994)
    torch.cuda.synchronize()
    with torch.set_grad_enabled(train), torch.inference_mode(not train):
        with _sections() as events:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            mem, scale = net.condition(
                data["X"][:n], data["t"][:n], data["y"][:n],
                M_ctx=data["M"][:n], outcome_type=kind,
                event_ctx=data["event"][:n] if kind == "rmst" else None,
            )
            torch.cuda.synchronize()
            forward = time.perf_counter() - start
            peak = forward_peak = torch.cuda.max_memory_allocated()
        backward = 0.0
        if train:
            pairs = {}
            mem, scale = _detach_tree((mem, scale), pairs)
        out, prop, preds = _query(net, data, n, mem, scale)
        if train:
            loss = _train_loss(net, data, n, mem, scale, out, prop)
            vjp = _vjp(pairs, loss)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            del loss, pairs, mem, scale, out, prop
            torch.cuda.synchronize()
            with_query = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            torch.autograd.backward(*zip(*vjp, strict=True))
            torch.cuda.synchronize()
            backward = time.perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated())
        else:
            with_query = torch.cuda.max_memory_allocated()
    if not torch.isfinite(preds).all():
        raise ValueError("Nonfinite prediction")
    grad = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]) if train else None
    if train and not torch.isfinite(grad).all():
        raise ValueError("Nonfinite gradients")
    metrics = {
        "seconds": forward + backward,
        "forward": forward,
        "backward": backward,
        "peak_GiB": peak / 2**30,
        "forward_peak_GiB": forward_peak / 2**30,
        "including_query_peak_GiB": max(peak, with_query) / 2**30,
        **{k: sum(a.elapsed_time(b) for a, b in pairs) / 1000 for k, pairs in events.items()},
    }
    return metrics, preds.detach(), None if grad is None else grad.cpu()


def _errors(reference, optimized):
    err = (reference - optimized).abs().amax(0)
    return dict(arm=float(err[:2].max()), cate=float(err[2]), propensity=float(err[3]))


def benchmark(net, ep, n, kind, args):
    warmups, repeats = args.warmup, args.repeats
    data = {
        key: torch.from_numpy(np.ascontiguousarray(ep[key])).cuda()
        for key in ("X", "M", "t", "y", "true_y0", "true_y1", "true_propensity", "roles", "event")
        if key in ep and ep[key] is not None
    }
    rows = {}
    baseline = None
    # Keep the attention setting fixed to isolate the ridge comparison.
    # Also score the checkpoint under its original attention setting so the
    # effect of changing both is visible without contaminating timed passes.
    saved = net.cfg
    if args.attention_precision != saved.attention_precision:
        _, baseline, _ = _measure(
            net, data, n, kind, False, saved.ridge_precision, saved.attention_precision
        )
    for mode in args.modes:
        train = mode == "train"
        paired = []
        for rep in range(warmups + repeats):
            records, predictions, gradients = {}, {}, {}
            order = ("original", "optimized")
            for k in order if rep % 2 == 0 else reversed(order):
                precision = "original" if k == "original" else "mixed"
                records[k], predictions[k], gradients[k] = _measure(
                    net, data, n, kind, train, precision, args.attention_precision
                )
            records.update(_errors(predictions["original"], predictions["optimized"]))
            if not train and baseline is not None:
                for key, val in _errors(baseline, predictions["optimized"]).items():
                    records["checkpoint_" + key] = val
            if train:
                base, now = gradients["original"], gradients["optimized"]
                records["relative_grad"] = float((base - now).norm() / base.norm().clamp_min(1e-12))
                del base, now
            del predictions, gradients
            if rep >= warmups:
                paired.append(records)
            print(n, kind, mode, rep - warmups + 1, *(round(records[k]["seconds"], 3) for k in order), flush=True)
        median = {
            key: {
                name: statistics.median(r[key][name] for r in paired)
                for name in paired[0][key]
            }
            for key in ("original", "optimized")
        }
        med = median["optimized"]
        rows[mode] = dict(
            repeats=paired, medians=median,
            speedup=median["original"]["seconds"]/med["seconds"],
            slot_and_sample_fraction=(med["slot"] + med["sample"]) / med["forward"],
            ridge_fraction=med["ridge"]/med["forward"],
            max_error={k:max(r[k] for r in paired) for k in paired[0] if k not in median},
        )
    net.cfg = saved
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[400, 1200, 4000, 20000])
    parser.add_argument("--p", type=int, default=500)
    parser.add_argument("--modes", nargs="+", choices=("inference", "train"), default=("inference", "train"))
    parser.add_argument("--kinds", nargs="+", choices=["binary", "rmst", "continuous"], default=["binary"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--memory", type=float, default=.95)
    parser.add_argument("--attention-precision", choices=tabular.ATTENTION_PRECISIONS, default="fp32")
    args = parser.parse_args()
    if (min(args.sizes) < 2 or args.p < 1 or args.repeats < 1 or args.warmup < 0
            or not 0 < args.memory <= 1):
        parser.error("Invalid sizes or repeat counts")
    if args.out.exists():
        parser.error("Select an unused output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.memory)
    tr.disable_cudnn_attention()
    state = torch.load(args.checkpoint, mmap=True, weights_only=False, map_location="cpu")
    net = tabular.SparseTabularCausalPFN.from_checkpoint(state, "cuda")
    if net.cfg.loo_mode != "exact" or not ridge._ieee_matmul(torch.device("cuda")):
        raise ValueError("Expected format-2 exact ridge and strict float32 matmul")
    prior = tr.saved_prior_config(state)
    if prior.library_path and tr._prior_library_sha256(prior) != state["prior_library_sha256"]:
        raise ValueError("Expected the checkpoint's own library")
    dtypes = {}
    for mode in args.modes:
        use_bf16 = torch.cuda.is_bf16_supported() and (
            args.attention_precision == "auto"
            or (args.attention_precision == "fp32_eval" and mode == "train")
        )
        dtypes[mode] = "bf16" if use_bf16 else "fp32"
    report = dict(
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), step=state["step"],
        checkpoint_sha256=_sha(args.checkpoint), model_sha256=_sha(tabular.__file__),
        solver_sha256=_sha(ridge.__file__), benchmark_sha256=_sha(__file__),
        attention_precision=args.attention_precision, mode_dtypes=dtypes,
        dtype=next(iter(dtypes.values())) if len(set(dtypes.values())) == 1 else "by_mode",
        checkpoint_ridge=net.cfg.ridge_precision, checkpoint_attention=net.cfg.attention_precision,
        warmups=args.warmup, repeats=args.repeats, cells=[],
    )
    for n in args.sizes:
        for kind in args.kinds:
            seed = args.seed + 2*n
            ep = _episode(prior, n, args.p, kind, seed)
            info = benchmark(net, ep, n, kind, args)
            result = dict(n=n, p=args.p, outcome=kind, seed=seed, **info)
            report["cells"].append(result)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)
            print(n, kind, {k:(v["speedup"],v["max_error"]) for k,v in info.items()}, flush=True)
            del ep
            gc.collect()


if __name__ == "__main__":
    main()
