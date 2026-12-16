"""Writer-free continuous-outcome validation on completed unsealed baseline records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from causal_programs.continuous import DEFAULT_DESIGN, designs as _designs
from .export import ExportError
from .validation_outcomes import relabel as _relabel


def designs(config, index=0, *, generator_code=0):
    """Permute a full factorial block. Rotate draws across independent worlds and generators."""
    try:
        return _designs(config, index=index, generator_code=generator_code)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc


def relabel(source_root, output_root, *, arm="validation", config_path=DEFAULT_DESIGN, n_simulated=200_000,
            jobs=1, resume=False):
    return _relabel(source_root, output_root, endpoint="continuous", designs=designs, arm=arm,
                    config_path=config_path, n_simulated=n_simulated, jobs=jobs, resume=resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--arm", choices=("pilot", "validation"), default="validation")
    parser.add_argument("--config-path", default=DEFAULT_DESIGN, type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent patient worlds")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed corpora")
    print(json.dumps(relabel(**vars(parser.parse_args()))))
