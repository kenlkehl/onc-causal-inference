"""Read the published Round 8 Git record without invoking an estimator.

The original launch, source, inputs, predictions and official scores are checked
using the frozen reader in an empty directory. Optional additional checks replay
the independent recount and predeclared numerical diagnostics from the archive.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SOURCE = "07361f5b793c7f2d29420a1b5e7015b7234d27e7"
PREDICTIONS = "4322f63a55a61d2570b17659784bd69d7c4bfad7"
SCORES = "1ab4bd16e38baf6e39527e4ac585fdd32ec2577d"
PUBLICATION = "60952f12242ccdd784ff9af12c0233cfb24508dd"
DOC = "docs/swarm/round8"
SCOPE = ("oci", "benchmarks", "scripts", "tests", DOC, "pyproject.toml")


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_NO_REPLACE_OBJECTS="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        LANG="C.UTF-8",
        TZ="UTC",
    )
    return env


def export(repo, revision, dest, paths, env):
    dest.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", revision, "--", *paths],
            check=True,
            env=env,
            stdout=archive,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tf:
            seen = set()
            for member in tf.getmembers():
                p = Path(member.name)
                if (
                    not (member.isreg() or member.isdir())
                    or p.is_absolute()
                    or ".." in p.parts
                    or p in seen
                ):
                    raise ValueError("Unexpected archive member")
                seen.add(p)
            tf.extractall(dest, filter="data")


def check_published(repo, expected):
    """Compare every publication file, without executing the worktree copy."""
    for p in (expected / DOC).rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(expected)
        current = repo / rel
        if (
            not current.is_file()
            or current.resolve() != current
            or current.read_bytes() != p.read_bytes()
        ):
            raise ValueError(
                f"Missing, linked or changed Round 8 publication file {rel}"
            )


def same_bytes(generated, published):
    if generated.read_bytes() != published.read_bytes():
        raise ValueError(f"Reproduction differs for {published.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recount",
        action="store_true",
        help="Independently recompute effects and safety from the pre-score prediction snapshot.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include the recount, public and supplemental checks, weight diagnostics and offline comparison.",
    )
    args = parser.parse_args(argv)
    env = environment()
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        pub = base / "publication"
        source = base / "source"
        export(repo, PUBLICATION, pub, [DOC], env)
        check_published(repo, pub)
        export(repo, SOURCE, source, SCOPE, env)

        def replay(path, *options, output=None, tree=source):
            command = [
                sys.executable,
                "-I",
                "-B",
                str(tree / path),
                *map(str, options),
            ]
            if output is not None:
                with output.open("xb") as out:
                    subprocess.run(command, cwd=tree, env=env, check=True, stdout=out)
            else:
                subprocess.run(command, cwd=tree, env=env, check=True)

        replay(
            "scripts/swarm/round8_trial.py",
            "--repo",
            repo,
            "verify",
            PREDICTIONS,
            SCORES,
        )
        if args.recount or args.full:
            locked = base / "predictions"
            export(repo, PREDICTIONS, locked, SCOPE, env)
            if (locked / DOC / "results").exists():
                raise ValueError("Scores in prediction snapshot")
            independent = base / "independent.json"
            replay(f"{DOC}/recount/recount.py", locked, independent)
            replay(f"{DOC}/recount/compare.py", pub / DOC / "results", independent)
            same_bytes(independent, pub / DOC / "independent.json")
        if args.full:
            replay(f"{DOC}/check_public.py", output=base / "tables")
            same_bytes(base / "tables", pub / DOC / "public_tables.md")
            replay(
                f"{DOC}/weight_diagnostics.py",
                repo,
                PREDICTIONS,
                SCORES,
                output=base / "weights",
            )
            same_bytes(base / "weights", pub / DOC / "weights.json")
            replay(
                f"{DOC}/contrast_view.py", pub / DOC / "results", output=base / "view"
            )
            same_bytes(base / "view", pub / DOC / "compare.html")
            replay(
                f"{DOC}/diagnostic_tables.py",
                pub / DOC / "results",
                base / "weights",
                output=base / "diagnostics",
                tree=pub,
            )
            same_bytes(base / "diagnostics", pub / DOC / "diagnostics.md")
            replay(f"{DOC}/check_closure.py", tree=pub)

            # Use the post-disclosure calculation code from the publication
            # with a separate copy of the locked generator and predictor map.
            # Neither evidence nor official scores are in this export.
            supplemental = base / "supplemental"
            export(repo, SOURCE, supplemental, ["oci", "benchmarks"], env)
            (supplemental / DOC).mkdir(parents=True)
            for name, report in (
                ("review_identification", "review_identification.txt"),
                ("information", "information_tables.md"),
                ("verify_information", "verification.txt"),
            ):
                path = f"{DOC}/{name}.py"
                shutil.copyfile(pub / path, supplemental / path)
                replay(path, output=base / report, tree=supplemental)
                same_bytes(base / report, pub / DOC / report)
            audit = f"{DOC}/support_readout.py"
            shutil.copyfile(pub / audit, supplemental / audit)
            replay(audit, pub / DOC, output=base / "support", tree=supplemental)
            same_bytes(base / "support", pub / DOC / "support.md")
        print("Verified Round 8 publication. No new fits.")


if __name__ == "__main__":
    main()
