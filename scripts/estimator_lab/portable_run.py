"""Entry point shipped at the root of the independent archive."""

import argparse
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if not (root / "learned_history" / "model.json").is_file():
        raise RuntimeError("run this entry point in the extracted prediction archive")
    sys.path.insert(0, str(root))
    from predict import study

    p = argparse.ArgumentParser(description="Estimate arm means and their difference for research.")
    p.add_argument("context", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--endpoint", required=True, choices=("binary", "continuous", "rmst"))
    p.add_argument("--horizon", type=float)
    p.add_argument(
        "--series", action="store_true", help="use the supplied series channel definitions"
    )
    p.add_argument("--embedded", type=int, default=0)
    p.add_argument("--embedding-rank")
    p.add_argument("--device", default="cpu")
    p.add_argument("--order-repeats", type=int)
    p.add_argument("--summaries", nargs="+", choices=["last", "mean", "change"], default=["last"])
    a = p.parse_args()
    a.language_model = None
    a.model = root / "learned_history"
    a.series_model = root / "learned_series" if a.series else None
    study(a)


if __name__ == "__main__":
    main()
