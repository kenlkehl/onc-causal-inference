"""Read-only replay of the original Round 7 Git record with no new fits.

Run this script in the lab checkout. The pinned verification code and the
generator are read from Git into an empty directory. The current evidence,
results, published supplements and report must match their pinned versions.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from hashlib import sha256
from pathlib import Path

SOURCE = "0872ac6f65cf579aa603ccf45171236d7bb8dfaa"
PREDICTIONS = "af2cefd2b434381a45489356504b51ae95a0b97f"
SCORES = "03a665c1b33052a906937efbd1d982e38721e6f7"
PUBLICATION = "b2c242987201f4433df6446e5d7e92816b245153"
SUPPLEMENTS = ("independent.json", "manual_columns.csv", "error_breakdown.csv", "compare.html")
# None requires the original Git blob. On revision, pin the sole accepted report
# here without changing PUBLICATION or any of the supplemental records.
REVISED_REPORT_SHA256 = "5d6da35fcacdb78e2532f1696bd833a1adcb01f327dfe89225faefb2d8d8c97b"
DOC = "docs/swarm/round7"
SCOPE = ("oci", "benchmarks", "scripts", "tests", DOC, "pyproject.toml")


def verify_publication(repo, env):
    """Compare published bytes only. Return the original independent recount."""
    original = {}
    for name in (*SUPPLEMENTS, "report.md"):
        path = repo / DOC / name
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked Round 7 publication file: {name}")
        original[name] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", f"{PUBLICATION}:{DOC}/{name}"],
            stdout=subprocess.PIPE,
            env=env,
            check=True,
        ).stdout
        data = path.read_bytes()
        if name == "report.md" and REVISED_REPORT_SHA256 is not None:
            matches = sha256(data).hexdigest() == REVISED_REPORT_SHA256
        else:
            matches = data == original[name]
        if not matches:
            raise ValueError(f"Changed Round 7 publication file: {name}")
    return original["independent.json"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--also-public",
        action="store_true",
        help="Also replay the development and width panels. This needs the frozen model files.",
    )
    parser.add_argument(
        "--recount",
        action="store_true",
        help="Recompute the reviewer decisions and match the published independent.json bytes.",
    )
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_NO_REPLACE_OBJECTS="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    published_recount = verify_publication(repo, env)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "verified"
        root.mkdir()
        archive = base / "source.tar"
        with archive.open("xb") as f:
            subprocess.run(
                ["git", "-C", str(repo), "archive", SOURCE, "--", *SCOPE],
                stdout=f,
                env=env,
                check=True,
            )
        with tarfile.open(archive) as tf:
            if any(not (m.isreg() or m.isdir()) for m in tf.getmembers()):
                raise ValueError("Unexpected link or object in the committed source")
            tf.extractall(root, filter="data")

        def replay(path, *options, stdout=None):
            subprocess.run(
                [sys.executable, "-I", "-B", str(root / path), *options],
                cwd=root,
                env=env,
                check=True,
                stdout=stdout,
            )

        replay(
            "scripts/swarm/round7_trial.py",
            "--repo",
            str(repo),
            "verify",
            PREDICTIONS,
            SCORES,
        )
        if args.recount:
            audit = base / "audit.json"
            with audit.open("xb") as g:
                replay(
                    f"{DOC}/recount/recount.py",
                    "--source",
                    str(root),
                    "--repo",
                    str(repo),
                    "--after-scoring",
                    stdout=g,
                )
            replay(f"{DOC}/recount/compare.py", str(repo / DOC / "results"), str(audit))
            if audit.read_bytes() != published_recount:
                raise ValueError("Regenerated recount differs from the published independent.json")
        if args.also_public:
            for panel in ("development", "width_check"):
                replay(f"{DOC}/public_replay.py", panel)


if __name__ == "__main__":
    main()
