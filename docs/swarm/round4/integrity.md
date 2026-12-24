# Checking the retired Round 4 publication

From a trusted checkout of the swarm lab, run the read-only publication check.

```bash
"$HOME/thisenv/bin/python" -m scripts.swarm.round4_trial verify docs/swarm/round4
```

The current driver permanently rejects preparation, fitting and writing new scores, even if the original seal is absent or a caller supplies a different revision. Its verification command compares the published bytes against SHA-256 values derived from Git revision `10552928055e68db22fbffc604148e861848fb8a`. These checks cover the original seal and job records, the 32 prediction files and their index, scores, all four exported summaries, the complete pilot and corrected directories, all five published probes, their driver, the two independent inspection scripts, the plan and protocol. They need no external model files.

To authenticate the source export too, start at the swarm lab root and use a fresh directory.

```bash
set -euo pipefail
archive="$(mktemp -d)"
git archive 82949bab7955645065e5b016f7f3b068d9c0ab8a \
    oci benchmarks scripts tests docs/swarm/round4 pyproject.toml |
    tar -xf - -C "$archive"
"$HOME/thisenv/bin/python" -m scripts.swarm.round4_trial verify docs/swarm/round4 \
    --archive "$archive"
```

This checks all 595 files in the original export, including the tests and package configuration. Use the original [numerical replay](verify.md) with the archived code and local model files to independently recompute scores and summaries. Set `OCI_ROUND4_ARCHIVE` to the clean export path to include the archived scorer in `tests/test_audit_r4_integrity.py`.

The updated summary script verifies the publication before exporting into an empty directory. It checks the regenerated summaries against the same historical digests. Development records are bound to their complete original JSON and NPZ bytes. The original nested `prediction_sha256` excluded diagnostic arrays. New development runs also store the whole-file digest in `artifact.sha256`. The summary independently checks ATE intervals and coverage, propensity R² and applicable residual products using regenerated public development draws. Keep later probe or development outputs in a separate directory.

Directory commitments hash a compact JSON map of sorted relative POSIX paths to lowercase file SHA-256 digests. Extra files and symlinks in a committed directory fail verification. These commitments were derived after publication. They cannot establish an external timestamp, prevent other code from running, or authenticate the verifier itself. The original frozen sources and published trial artifacts remain unchanged.
