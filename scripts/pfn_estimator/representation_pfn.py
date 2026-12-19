"""Replay the simulated representations through the hybrid PFN input path."""

import argparse
import fcntl
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from oci.longitudinal.multimodal_pfn import MultimodalPFNConfig, MultimodalTabularPFN
from scripts.pfn_v5_pilot import disable_cudnn_attention

from . import representation as rep
from .analyze import read
from .classical import measures
from .evaluate import fingerprint
from .run import SEEDS, digest_file, model_for


def hybrid(head, device):
    # No tokenizer or encoder is run. Supply precomputed Z at the integration point.
    cfg = MultimodalPFNConfig(learned_temporal_dim=32, always_screen_learned_cols=True)
    return (
        MultimodalTabularPFN(
            nn.Identity(), SimpleNamespace(pad_token="pad"), head, model_cfg=cfg
        )
        .to(device)
        .eval()
    )


@torch.no_grad()
def predict(model, x, t, y):
    n = len(t)
    device = model.centers.device
    values, assignment, obs = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, t, y)
    ]
    logits, _, scale, _ = model._condition_and_query_hybrid(
        values[:n, :1], values[:n, 1:], assignment, obs, values[n:, :1], values[n:, 1:]
    )
    return model.risk_stats(logits, scale)[0].cpu().double().numpy()


def score(root, seeds, device):
    for seed in seeds:
        folder = root / str(seed) / "base"
        out = folder / "representation.jsonl"
        with (folder / ".representation.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            start = time.monotonic()
            path = folder / "research.pt"
            weights = digest_file(path)
            if (
                weights
                != json.loads((folder / "evaluation.json").read_text())["weights"]
            ):
                raise ValueError("wrong weights")
            head = model_for(
                torch.load(path, map_location="cpu", weights_only=False), "base", device
            )
            net = hybrid(head, device)
            tmp = out.with_suffix(".tmp")
            previous = []
            if tmp.exists():
                previous = [json.loads(r) for r in tmp.read_text().split("\n")[:-1]]
                # Recompute the last pair if interrupted between its two encodings.
                previous = previous[: len(previous) // 2 * 2]
                tmp.write_text("".join(json.dumps(r) + "\n" for r in previous))
            count = 0
            with tmp.open("a") as f:
                for b in range(rep.BLOCKS):
                    ref = read(root / "representation" / f"score_{b}.jsonl")
                    ref = [r for r in ref if r["n"] < 20000]
                    for (meta, data), standalone in zip(
                        rep.populations(b, rep.SIZES[:2]), ref, strict=True
                    ):
                        count += 1
                        ident = dict(
                            **meta, sha=fingerprint(data), weights=weights, train=seed
                        )
                        if any(ident[k] != standalone[k] for k in [*meta, "sha"]):
                            raise ValueError("changed input")
                        if count <= len(previous):
                            if any(
                                v != previous[count - 1][k] for k, v in ident.items()
                            ):
                                raise ValueError("wrong recovery record")
                            continue
                        x, t, y, _, mu, tau, unit = data
                        means = predict(net, x, t, y)
                        effect = means[:, 1] - means[:, 0]
                        values = measures(means, mu, tau, unit)
                        if meta["coding"] == "aligned":
                            baseline = effect
                        else:
                            values["rotation_mse"] = np.mean((effect - baseline) ** 2)
                        f.write(
                            json.dumps(dict(**ident, **values), allow_nan=False) + "\n"
                        )
                    f.flush()
                    print(
                        seed, b, count, round(time.monotonic() - start, 1), flush=True
                    )
            if count != rep.BLOCKS * 28 or count < len(previous):
                raise ValueError("wrong case count")
            tmp.replace(out)
            del head, net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    disable_cudnn_attention()
    torch.set_num_threads(1)
    score(args.root, args.seeds, args.device)
