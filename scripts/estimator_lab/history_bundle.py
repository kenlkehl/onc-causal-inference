"""Export a portable trained reader and the factual study-level regression."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from oci.note_learning.inference import ARTIFACTS, load

from .confirm_models import digest


def build(out, files, *, power=2.0, rank=64, local_method="rotation"):
    if set(files) != ARTIFACTS:
        raise ValueError("incomplete release")
    out.mkdir(parents=True, exist_ok=False)
    for name, source in files.items():
        copyfile(source, out / name)
    identity = {
        "format": "learned_history_v1",
        "local_rank": rank,
        "power": power,
        "sha256": {name: digest(out / name) for name in sorted(files)},
    }
    if local_method != "rotation":
        identity["local_method"] = local_method
    key = out / "model.json"
    key.write_text(json.dumps(identity, sort_keys=True, indent=2, allow_nan=False) + "\n")
    load(out)
    return digest(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--sequence", type=Path, default=Path("lab/neural/relative/best.pt"))
    p.add_argument("--utility", type=Path, default=Path("lab/neural/additive/best.pt"))
    p.add_argument("--basis", type=Path, default=Path("lab/neural/axesrelative/basis.npz"))
    p.add_argument("--tokenizer", type=Path, default=Path("lab/raw_notes/tokenizer.json"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--reference", type=Path, default=Path("lab/similarity/other/all.npz"))
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--local-method", choices=["rotation", "volume"], default="rotation")
    a = p.parse_args()
    sources = {name: getattr(a, Path(name).stem) for name in ARTIFACTS}
    print(build(a.out, sources, power=a.power, rank=a.rank, local_method=a.local_method))
