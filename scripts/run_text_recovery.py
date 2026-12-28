#!/usr/bin/env python
"""Can causal information be recovered from clinical text? See docs/text_recovery.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oci.text_recovery.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
