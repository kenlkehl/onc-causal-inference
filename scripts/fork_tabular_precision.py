"""Continue a trusted format-2 tabular checkpoint under explicit numerical settings.

Creates a new run directory. The original best checkpoint retains its own
arithmetic and score. Only future training uses the new settings.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

import torch

from oci.tabular_pfn.cli import _code_provenance
from oci.tabular_pfn.model import (
    ATTENTION_PRECISIONS,
    RIDGE_PRECISIONS,
    SparseTabularCausalPFN,
    TabularModelConfig,
    checkpoint_format_version,
)
from oci.tabular_pfn.presets import RUN_KEYS, RUN_KEY_DEFAULTS, get_preset, preset_sha256
from oci.tabular_pfn.training import file_sha256


def fork(source, dest, *, ridge_precision, attention_precision):
    """Copy one consistent recovery snapshot and retain optimizer state and history."""
    source = Path(source).resolve(strict=True)
    dest = Path(dest).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if source in dest.resolve().parents:
        raise ValueError("Choose an output outside the source run")
    names = ["train_args.json", "checkpoint.pt", "metrics.jsonl"]
    if (source / "best_checkpoint.pt").is_file():
        names.append("best_checkpoint.pt")
    hashes = {name: file_sha256(source / name) for name in names}
    record = json.loads((source / "train_args.json").read_text())
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    step, settings = state["step"], state["settings"]
    if not (state.get("optimizer") or {}).get("state"):
        raise ValueError("A populated optimizer is required")
    run = record["run"]
    if type(step) is not int or not 0 < step < run["steps"]:
        raise ValueError("Expected a checkpoint from an unfinished training run")
    for k in RUN_KEYS:
        if k in settings and settings[k] != run.get(k, RUN_KEY_DEFAULTS.get(k)):
            raise ValueError(f"Checkpoint schedule differs from train_args.json ({k})")
    orig = TabularModelConfig(**state["model"])
    library_hash = state.get("prior_library_sha256", settings.get("prior_library_sha256"))
    if (
        state.get("format_version") != 2
        or orig.loo_mode != "exact"
        or orig != TabularModelConfig(**record["model"])
        or json.loads(json.dumps(state["prior"])) != record["prior"]
        or library_hash != record.get("prior_library_sha256")
        or settings.get("prior_library_sha256", library_hash) != library_hash
    ):
        raise ValueError("Expected consistent exact-ridge format-2 settings")
    changes = {"attention_precision": attention_precision, "ridge_precision": ridge_precision}
    cfg = TabularModelConfig(**{**asdict(orig), **changes})
    if cfg == orig or checkpoint_format_version(cfg) != 2:
        raise ValueError("Choose a different valid format-2 precision setting")
    SparseTabularCausalPFN(cfg).load_state_dict(state["weights"], strict=True)

    lines = (source / "metrics.jsonl").read_bytes()
    if (
        not lines.endswith(b"\n")
        or len(lines.splitlines()) != step
        or any(json.loads(line)["step"] != i for i, line in enumerate(lines.splitlines(), 1))
    ):
        raise ValueError("Use a saved snapshot with one metric row per completed step")
    previous = record.get("precision_changes", [])
    if previous != settings.get("precision_changes", []):
        raise ValueError("Inconsistent numerical history")
    provenance = _code_provenance()
    history = [*previous, {
        "after_step": step,
        "source_sha256": hashes,
        "previous": {k: getattr(orig, k) for k in changes},
        "new": changes,
        "previous_code": record.get("tabular_pfn_sources_sha256"),
        "new_code": provenance["tabular_pfn_sources_sha256"],
    }]
    for key in ("git_commit", "git_tabular_pfn_dirty"):
        record.pop(key, None)
    record.update(provenance, model=asdict(cfg), precision_changes=history)
    if record.get("preset"):
        base = get_preset(record["preset"])
        if preset_sha256(base) != record.get("preset_sha256"):
            raise ValueError("Preset changed since the original run")
        diff = record.setdefault("differences_from_preset", {})
        for k, v in changes.items():
            p = base["model"][k]
            diff.pop("model." + k, None)
            if v != p:
                diff["model." + k] = {"preset": p, "used": v}
    state["model"] = asdict(cfg)
    settings["precision_changes"] = history

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "run"
        work.mkdir(mode=0o700)
        (work / "train_args.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        (work / "metrics.jsonl").write_bytes(lines)
        torch.save(state, work / "checkpoint.pt")
        if "best_checkpoint.pt" in names:
            shutil.copyfile(source / "best_checkpoint.pt", work / "best_checkpoint.pt")
            if file_sha256(work / "best_checkpoint.pt") != hashes["best_checkpoint.pt"]:
                raise ValueError("Invalid best checkpoint copy")
            # The best model may have been selected before a precision change.
            # It must still belong to the completed portion of this run.
            best_step = torch.load(
                work / "best_checkpoint.pt", map_location="cpu", weights_only=False,
            ).get("step")
            if type(best_step) is not int or not 0 < best_step <= step:
                raise ValueError("Invalid best_checkpoint.pt step for this recovery snapshot")
        if any(file_sha256(source / name) != hashes[name] for name in names):
            raise ValueError("Source changed during copy. Use a stable recovery snapshot.")
        # Reserve the final name exclusively even if a competing run appeared.
        dest.mkdir(mode=0o700)
        try:
            work.replace(dest)
        except BaseException:
            dest.rmdir()
            raise
    return history[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Trusted, stationary run snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ridge-precision", choices=RIDGE_PRECISIONS, required=True)
    parser.add_argument("--attention-precision", choices=ATTENTION_PRECISIONS, required=True)
    args = parser.parse_args()
    result = fork(
        args.source, args.out, ridge_precision=args.ridge_precision,
        attention_precision=args.attention_precision,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
