"""Cache two frozen representations of each distinct development note.

The optional batch limit is a timing pilot and leaves an explicitly
incomplete cache. Rerunning with the same configuration will resume.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.pretrained import batches, last_mean, prepare, verify

from .confirm_models import digest
from .history import DEVELOP


def run(a):
    from transformers import AutoModel

    torch.set_num_threads(1)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.22)
    dtype = torch.bfloat16 if cuda else torch.float32
    net = (
        AutoModel.from_pretrained(
            a.model, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        )
        .to(device)
        .eval()
    )
    if net.config.model_type != "qwen3" or net.config.hidden_size != 1024:
        raise ValueError("need the supported local Qwen3 embedding checkpoint")
    sha = digest(a.model / "model.safetensors")
    token = digest(a.model / "tokenizer.json")
    for i in a.indices:
        name = DEVELOP[i]
        root = a.data / name
        data = root / "input.npz"
        settings = {
            "sha": sha,
            "tokenizer": token,
            "config": digest(a.model / "config.json"),
            "inputs": digest(data),
            "dtype": str(dtype),
            "budget": a.budget,
            "implementation": digest(Path(__file__)),
            "reader": digest(Path(__file__).parents[2] / "oci/note_learning/pretrained.py"),
        }
        idx = root / "progress.json"
        file = root / "frozen.npy"
        with np.load(data, allow_pickle=False) as f:
            offsets = f["offsets"]
            if str(f["vocabulary"]) != token or digest(root / "text.bin") != str(f["tokens"]):
                raise ValueError("token mismatch")
        lengths = np.diff(offsets)
        shape = (len(lengths), 2, net.config.hidden_size)
        if idx.exists():
            info = json.loads(idx.read_text())
            if info["settings"] != settings:
                raise ValueError("changed extraction settings")
            if info.get("complete"):
                if digest(file) != info["output"]:
                    raise ValueError("cache checksum mismatch")
                continue
            first = info["next"]
            result = np.load(file, mmap_mode="r+")
            if result.shape != shape:
                raise ValueError("corrupt partial file")
        else:
            first = 0
            if file.exists():
                raise FileExistsError("untracked output")
            result = np.lib.format.open_memmap(file, mode="w+", dtype="float16", shape=shape)
            idx.write_text(json.dumps({"settings": settings, "next": 0}) + "\n")
        array = np.fromfile(root / "text.bin", dtype="<u4")
        if (
            len(array) != offsets[-1]
            or offsets[0] != 0
            or max(lengths) > net.config.max_position_embeddings
            or array.max() >= net.config.vocab_size
        ):
            raise ValueError("invalid token stream")
        buffer = torch.as_tensor(array.astype(np.int32), device=device)
        plan = list(batches(lengths, a.budget))
        start = time.monotonic()
        total = 0
        used = 0
        print(
            name,
            len(plan),
            "notes",
            len(result),
            "tokens",
            offsets[-1],
            "resume",
            first,
            flush=True,
        )
        for j in range(first, len(plan)):
            subset = plan[j]
            ids, valid, size = prepare(buffer, offsets, subset, device)
            output = (verify if j == first or j == first + 20 else last_mean)(net, ids, valid, size)
            value = output.cpu().numpy()
            if not np.isfinite(value).all() or not np.allclose(
                (value * value).sum(-1), 1.0, rtol=1.0e-4
            ):
                raise ValueError("invalid state")
            result[subset] = value
            total += lengths[subset].sum()
            used += ids.numel()
            pilot = a.pilot and (j + 1 - first) >= a.pilot
            if j == first or (j + 1) % a.every == 0 or pilot or j + 1 == len(plan):
                result.flush()
                entry = {"settings": settings, "next": j + 1, "complete": j + 1 == len(plan)}
                if entry["complete"]:
                    entry["output"] = digest(file)
                tmp = idx.with_suffix(".partial")
                tmp.write_text(json.dumps(entry, indent=2) + "\n")
                tmp.replace(idx)
                elapsed = time.monotonic() - start
                print(
                    name,
                    j + 1,
                    len(plan),
                    total,
                    "ktok/s",
                    round(0.001 * total / elapsed, 2),
                    "eff",
                    round(total / used, 3),
                    "sec",
                    round(elapsed, 1),
                    "peak",
                    round(torch.cuda.max_memory_allocated() / 1.0e9, 2) if cuda else 0,
                    flush=True,
                )
            if pilot:
                return
        del buffer, result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--device", default="cuda")
    p.add_argument("--data", type=Path, default=Path("lab/note_lm"))
    p.add_argument("--budget", type=int, default=16384)
    p.add_argument("--every", type=int, default=125)
    p.add_argument("--pilot", type=int, default=0)
    a = p.parse_args()
    if min(a.every, a.budget) < 1 or a.pilot < 0:
        p.error("invalid budgets")
    run(a)
