"""Use the public follow-up controls with the full pipeline and all support paths."""

from __future__ import annotations

import json

import numpy as np
from direct_support import covariates

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from scripts.swarm.round7_factual import SETTINGS


def cases():
    i = np.arange(48)
    a = (i < 24).astype(np.int8)
    t = np.where(i < 10, 0.4, 1.0)
    for kind in ("rmst", "rmst_na"):
        x = covariates(48, kind)
        for reverse in (False, True):
            z = (x[:, ::-1].copy() if kind == "rmst" else 1 - x) if reverse else x
            study = FactualStudy(
                "toy",
                "rmst",
                "tabular_only",
                a,
                t,
                3,
                z,
                z[[0, 12, 10]],
                event_time_ctx=t,
                event_indicator_ctx=np.zeros_like(a),
                rmst_horizon=1.0,
            )
            for method, settings in SETTINGS.items():
                p = u.UnifiedCausalPipelineV35(**settings).fit_predict(study, seed=0)
                p.validate(study.n_q, "rmst", horizon=1.0)
                yield {
                    "kind": kind,
                    "reverse": reverse,
                    "method": method,
                    "held": p.extra["point_estimate_withheld"],
                    "reason": p.extra.get("abstention_reason"),
                    "warnings": p.extra.get("followup_unsupported_query_mask"),
                    "ate": None if p.extra["point_estimate_withheld"] else p.ate,
                }


if __name__ == "__main__":
    print(json.dumps(list(cases()), allow_nan=False, indent=2, sort_keys=True))
