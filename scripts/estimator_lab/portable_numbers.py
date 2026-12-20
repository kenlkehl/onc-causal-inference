"""Package optional numeric pooling with the standalone history estimator.

Include the original inference declarations from larger source modules
so the exported reader uses exactly the same tensor operations without
importing a PFN trainer, a generator, or any evaluation routines.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from . import portable

ROOT = portable.ROOT
MODEL = ROOT / "research_models"
HEAD = {"pooling.pt", "axes.npz"}
BACKBONE = {
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors",
}


def declaration(path, *names, member=None):
    # Preserve the source (including decorators) of each requested symbol.
    # A missing or duplicate declaration is an error, never an invitation to
    # add the much larger provider module or to silently reuse a stale copy.
    lines = path.read_text().splitlines(keepends=True)
    body = ast.parse("".join(lines)).body
    if member:
        parents = [d for d in body if isinstance(d, ast.ClassDef) and d.name == member]
        if len(parents) != 1:
            raise ValueError(f"expected one class {member}")
        body = parents[0].body
    selected = []
    for key in names:
        blocks = []
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == key:
                first = min(
                    (dec.lineno for dec in node.decorator_list), default=node.lineno
                )
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == key
            ):
                first = node.lineno
            else:
                continue
            blocks.append("".join(lines[first - 1 : node.end_lineno]))
        if len(blocks) != 1:
            raise ValueError(f"expected one declaration of {key}")
        selected.append(blocks[0])
    return "\n\n".join(selected)


def inference_sources():
    base = ROOT / "oci"
    long = base / "longitudinal"
    reads = base / "representation_lab"
    files = {}
    for package in ("models", "representation_lab", "longitudinal"):
        files[f"oci/{package}/__init__.py"] = b""
    for src in (
        "models/htr_number_summary",
        "longitudinal/note_chunks",
        "longitudinal/note_types",
        "longitudinal/note_numbers",
        "representation_lab/number_inference",
        "representation_lab/study_time",
        "representation_lab/curve_mixer",
        "representation_lab/time_blend",
        "representation_lab/local_support",
        "representation_lab/host_local",
        "representation_lab/irregular_basis",
        "representation_lab/random_curves",
    ):
        files["oci/" + src + ".py"] = (base / (src + ".py")).read_bytes()
    files["oci/longitudinal/events.py"] = (
        "import re\n\n" + declaration(long / "events.py", "_SENTENCE_SPLIT_RE")
    ).encode()
    files["oci/longitudinal/model.py"] = (
        """from dataclasses import dataclass
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

"""
        + declaration(
            long / "model.py",
            "_BIDIRECTIONAL_MODELS",
            "ModelConfig",
            "EventTransformer",
            "SentenceBatch",
            "MAXSIM_BLOCK",
        )
    ).encode()
    files["oci/longitudinal/multimodal_pfn.py"] = (
        """from __future__ import annotations
import torch
from torch.nn import functional as F
from .note_numbers import NoteNumericStreamData


class StructuredTemporalEncoder:
"""
        + declaration(
            long / "multimodal_pfn.py",
            "_pool_note_chunks",
            member="StructuredTemporalEncoder",
        )
    ).encode()
    files["oci/representation_lab/streams.py"] = (
        """from dataclasses import dataclass
import numpy as np
import torch

"""
        + declaration(reads / "streams.py", "Batch")
    ).encode()
    files["oci/representation_lab/readers.py"] = (
        """from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from oci.longitudinal.model import EventTransformer, ModelConfig
from oci.longitudinal.multimodal_pfn import StructuredTemporalEncoder
from oci.models.htr_number_summary import ChunkNumberSummary

"""
        + declaration(reads / "readers.py", "Config", "times", "PFNReader")
    ).encode()
    files["oci/representation_lab/pairing.py"] = (
        "from torch import nn\n\n" + declaration(reads / "pairing.py", "Tagger")
    ).encode()
    files["run_numbers.py"] = Path(__file__).with_name("numeric_driver.py").read_bytes()
    for name, body in files.items():
        compile(body, name, "exec")
    return files


def checked(folder, files, expected):
    if set(files) != expected:
        raise ValueError("unexpected files in manifest")
    for name, sha in files.items():
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"different model content for {name}")
        yield name, data


def export(
    out,
    numbers,
    *,
    history=MODEL / "learned_history_large",
    backbone=None,
    tagger=None,
    with_examples=False,
):
    files = dict(portable.contents(history))
    code = inference_sources()
    if files.keys() & code.keys():
        raise ValueError("ambiguous archive path")
    files.update(code)
    if with_examples:
        from .stability_example import examples

        files.update(examples())
    manifest = (numbers / "model.json").read_bytes()
    spec = json.loads(manifest)
    ref = json.loads(files["learned_history/model.json"])
    if (
        spec.get("format") != "research_note_numbers_v1"
        or spec.get("config", {}).get("kind") != "pfn"
        or spec.get("history_codec") != ref["sha256"]["tokenizer.json"]
        or set(spec.get("backbone", {})) != BACKBONE
    ):
        raise ValueError("mismatched language encoder")
    files["learned_numbers/model.json"] = manifest
    for name, b in checked(numbers, spec["sha256"], HEAD):
        files["learned_numbers/" + name] = b
    if tagger is not None:
        from oci.representation_lab.study_time import validate

        tag = (tagger / "model.json").read_bytes()
        instructions = json.loads(tag)
        validate(instructions, spec)
        files["learned_mentions/model.json"] = tag
        for name, b in checked(tagger, instructions["sha256"], {"mentions.pt"}):
            files["learned_mentions/" + name] = b
    if backbone is not None:
        for name, b in checked(backbone, spec["backbone"], BACKBONE):
            files["backbone/" + name] = b
    files["NUMBERS.md"] = (
        ROOT / "docs" / "pfn_numeric_archive_2026-12-20.md"
    ).read_bytes()
    return portable.write_archive(out, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--numbers", type=Path, default=MODEL / "learned_numbers")
    parser.add_argument("--history", type=Path, default=MODEL / "learned_history_large")
    parser.add_argument(
        "--backbone",
        type=Path,
        help="also include the four files of the matching local TinyOncBERT model",
    )
    parser.add_argument(
        "--tagger",
        type=Path,
        help="also include the time feature classifier from research_models/learned_mentions",
    )
    parser.add_argument(
        "--with-examples",
        action="store_true",
        help="include fictional input examples for all three outcomes",
    )
    a = parser.parse_args()
    print(
        export(
            a.out,
            a.numbers,
            history=a.history,
            backbone=a.backbone,
            tagger=a.tagger,
            with_examples=a.with_examples,
        )
    )
