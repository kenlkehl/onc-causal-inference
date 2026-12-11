"""Independent held-out benchmark generator for causal foundation models.

A top-level package outside the wheel. Generation code imports only the
standard library, numpy, scipy, pandas, pyarrow, scikit-learn, and
``causal_programs``; it never imports ``oci`` or ``synthetic_data``, and
neither of those imports it. Notes are written by any allowed model behind an
OpenAI-compatible server or the Databricks AI Gateway (``writer_guard.py``). The
specification is ``docs/design_notes/heldout_benchmark_spec_2026-12-09.md``.
"""

__version__ = "1"
