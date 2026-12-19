"""Project context and new histories with an auxiliary similarity model."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.similarity import Similarity, SimilarityConfig
from oci.note_learning.study_space import StudySpace

from .raw_histories import split


def run(a):
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30)
    file = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = Similarity(SimilarityConfig(**file["info"]["config"]))
    model.load_state_dict(file["weights"], strict=True)
    model.to(device).eval()
    if model.config.novelty != (a.background is not None):
        raise ValueError("supply exactly the required background")
    if a.empirical:
        if not model.config.novelty:
            raise ValueError("missing language reference")
        with torch.no_grad():
            model.block[-1].weight.zero_()
            model.block[-1].bias.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0], device=device))
    if model.config.novelty:
        from .population_prior import load as read_reference

        meta = file["info"]
        prior, version = read_reference(a.background, meta["controls"]["fit"], meta["tokenizer"])
        if version != meta["background_sha"]:
            raise ValueError("wrong language reference")
    version = hashlib.sha256(
        a.weights.read_bytes() + str(a.rank).encode() + (b"empirical" if a.empirical else b"")
    ).hexdigest()
    for group in a.groups:
        cohorts = split(a.root, group)
        out = a.out / group
        out.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            key, rows = cohorts[i]
            name = key + ".npz"
            with np.load(a.data / group / name) as f:
                if (
                    str(f["group"]) != group
                    or str(f["sha"]) != file["info"]["tokenizer"]
                    or int(f["n"]) != 4096
                    or int(f["vocab"]) != model.config.vocab
                ):
                    raise ValueError("wrong study file or language model")
                np.testing.assert_array_equal(rows, f["ids"])
                values = torch.as_tensor(f["values"], device=device)
                parts = torch.as_tensor(f["units"].astype(np.int64), device=device)
            declared = version
            if a.shared:
                with np.load(a.shared / group / name, allow_pickle=False) as f:
                    np.testing.assert_array_equal(rows, f["rows"])
                    if str(f["group"]) != group:
                        raise ValueError("different language condition")
                    x = f["learned_basis"]
                    declared += str(f["model"])
            dst = out / name
            if dst.exists():
                with np.load(dst) as f:
                    if str(f["model"]) != declared or str(f["group"]) != group:
                        raise ValueError("changed reader settings")
                    np.testing.assert_array_equal(f["rows"], rows)
                continue
            ref = None
            if model.config.novelty:
                ref = torch.as_tensor(prior.stats(parts.cpu().numpy()), device=device)
            fit = StudySpace.fit(model, values[:4096], parts, rank=a.rank, reference=ref)
            features = fit.apply(values).cpu().numpy()
            plain = fit.apply(values, rotated=False).cpu().numpy()
            data = {"learned_similarity": features, "learned_plain": plain}
            if a.shared:
                data["learned_shared"] = np.column_stack((x, features))
            if not all(np.isfinite(t).all() for t in data.values()):
                raise ValueError("missing histories")
            temp = dst.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(f, group=group, rows=rows, model=declared, **data)
            temp.replace(dst)
            print(key, group, features.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--shared", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--background", type=Path)
    p.add_argument("--empirical", action="store_true")
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    run(p.parse_args())
