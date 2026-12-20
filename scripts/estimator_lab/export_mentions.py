"""Export only the frozen historical tagger for the optional numeric study reader."""

import argparse
import json
from pathlib import Path

import torch

from oci.representation_lab import pairing, study_time

from .confirm_models import digest


def export(source, numbers, out):
    ref = json.loads((numbers / "model.json").read_text())
    state = torch.load(source, map_location="cpu", weights_only=True)
    labels = tuple(state["labels"])
    meta = state["meta"]
    if (
        tuple(sorted(set(labels))) != labels
        or not meta.get("sources")
        or meta["tagger"] != digest(Path(pairing.__file__))
        or any(
            words["group"] != "auxiliary"
            or words["codec"] != ref["history_codec"]
            or words["vocab"] != ref["backbone"]["tokenizer.json"]
            or words["encoder"] != ref["backbone"]["model.safetensors"]
            for words in (s["words"] for s in meta["sources"].values())
        )
    ):
        raise ValueError(
            "need matched historical encoder and ordered channel identifiers"
        )
    spec = {
        "format": study_time.VERSION,
        "threshold": study_time.MIN_PROBABILITY,
        "source": digest(source),
        "channels": len(labels),
        "width": state["width"],
        "backbone": ref["backbone"],
        "history_codec": ref["history_codec"],
        "sha256": {"mentions.pt": ""},
    }
    study_time.validate(spec, ref)
    net = pairing.Tagger(labels, spec["width"])
    net.load_state_dict(state["state"], strict=True)
    if not all(torch.isfinite(x).all() for x in net.parameters()):
        raise ValueError("invalid measurement tagger")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "mentions.pt"
    torch.save(net.state_dict(), path)
    spec["sha256"][path.name] = digest(path)
    (out / "model.json").write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("numbers", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(export(args.source, args.numbers, args.out))
