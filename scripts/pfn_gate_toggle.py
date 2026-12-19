"""Post-hoc toggle on the independent continuous zero/constant-effect cases."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.unified_challenge import clinical_studies
from scripts.evaluate_pfn_v5_pilot import evaluate
from scripts.pfn_v5_pilot import PilotPFN, disable_cudnn_attention


class DiagnosticPFN(PilotPFN):
    def _pair_multiplier(self, inputs, width):
        weights = super()._pair_multiplier(inputs, width)
        score = inputs[:, -4].abs() * 5
        cutoff = math.sqrt(2 * math.log(width * (width - 1) / 0.05))
        self.probe = {
            "above": int((score >= cutoff).sum()),
            "max_z": float(score.max()),
            "opened": int((weights > 0.5).sum()),
        }
        return weights


def swap(folder, weight, device):
    ck = torch.load(
        folder / weight / "pilot.pt", map_location="cpu", weights_only=False
    )
    m = DiagnosticPFN.from_checkpoint(ck, device).eval()
    del ck
    for j in range(12):
        seed = 891646 + j
        for obs in [0, 1]:
            for s in clinical_studies(
                seed,
                1280,
                128,
                randomized=not obs,
                sign=(-1) ** j,
                widths=(32 if j % 4 in (0, 3) else 500,),
            ):
                if s["endpoint"] != "continuous" or s["law"] not in (
                    "constant",
                    "zero",
                ):
                    continue
                for gate in ("v5", "gate"):
                    m.variant = gate
                    meta = {
                        "seed": seed,
                        "panel": "clinical",
                        "obs": obs,
                        "ot": "continuous",
                        "law": s["law"],
                        "weights": weight,
                        "readout": gate,
                    }
                    row = evaluate(
                        m,
                        meta,
                        s["X"],
                        s["t"][:1280],
                        s["y"][:1280],
                        None,
                        s["true_y0"][1280:],
                        s["true_ite"][1280:],
                        1.0,
                    )
                    yield {**row, **m.probe}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("weights", choices=["v5", "gate"])
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    disable_cudnn_attention()
    torch.set_num_threads(1)
    rows = list(swap(args.folder, args.weights, args.device))
    with (args.folder / ("toggle_" + args.weights + ".csv")).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for k in ("v5", "gate"):
        print(
            args.weights,
            k,
            np.sqrt(np.mean([r["mse"] for r in rows if r["readout"] == k])),
        )
