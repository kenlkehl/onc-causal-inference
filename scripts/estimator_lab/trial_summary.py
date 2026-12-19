"""Cache aggregate response moments for alternative learned bases."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.orient import residualize, whitening
from oci.note_learning.directions import covariance
from oci.note_learning.events import EventStore
from oci.note_learning.full_text import (
    Architecture,
    FullReader,
    segment_sum,
    statistics,
)

from .confirm_models import digest
from .event_train import groups, trials


@torch.no_grad()
def pool(model, source, *, batch=64, mixed=False):
    """Complete the original history encoder starting at its cached note states."""
    if model.training or batch < 1 or (source.n < 1).any():
        raise ValueError("frozen encoder and complete records required")
    results = []
    with torch.autocast(source.device.type, dtype=torch.bfloat16, enabled=mixed):
        for start in range(0, len(source.n), batch):
            ids = np.arange(start, min(start + batch, len(source.n)))
            x, days, owner, n = source.select(ids)
            clock = torch.log1p(-days)[:, None]
            a, v = model.notes(torch.cat([x, clock], 1)).float().chunk(2, -1)
            w = a.clamp(-9.0, 9.0).exp()
            z = segment_sum(torch.cat([w, w * v], 1), owner, n)
            results.append(model.patient(statistics(z)).float().cpu().numpy())
    return np.concatenate(results)


def run(a):
    torch.set_num_threads(1)
    device = torch.device(a.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.18)
    spec, source, obs, all_ids, individuals, site, r, _, _ = groups(a)
    other = digest(a.other)
    if spec["trials"] == other:
        raise ValueError("use independent factual studies")
    frozen = torch.load(a.net, map_location="cpu", weights_only=True)
    net = FullReader(Architecture(**frozen["config"]))
    net.load_state_dict(frozen["reader"], strict=True)
    net.to(device).eval()
    values = pool(net, EventStore(obs, device), mixed=gpu)
    print("patients", values.shape, flush=True)
    observed, y = trials(a.other, all_ids, individuals)
    held = np.zeros(len(values), bool)
    held[r] = True
    center = values[~held].mean(0, dtype=np.float64)
    x = residualize(values[~held], site[~held])
    transform = whitening(x)
    z = np.zeros((len(values), transform.shape[1]))
    z[~held] = x @ transform
    associations = covariance(z, observed, y, site, held)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        np.savez(
            f,
            reader=source,
            n=(~held).sum(),
            mixed=gpu,
            trials=other,
            center=center,
            transform=transform,
            associations=associations,
        )
    print("task summary", associations.shape, digest(a.out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--outcomes", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
