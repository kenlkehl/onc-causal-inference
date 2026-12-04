"""Independent held-out benchmark generator for causal foundation models.

A top-level package outside the wheel. Generation code imports only the
standard library, numpy, scipy, pandas, pyarrow, and scikit-learn; it never
imports ``oci`` or ``synthetic_data``, and neither of those imports it. The
specification is ``docs/design_notes/heldout_benchmark_spec.md``.
"""

__version__ = "1"
