"""In-memory arithmetic and decoding checks. Run python -I -B checks.py."""

import io
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import recount as r

source = root if (root / "oci/swarm_pipeline/schema.py").is_file() else Path.cwd()
schema = sys.modules.get("oci.swarm_pipeline.schema") or r.load_module(
    source, "oci.swarm_pipeline.schema"
)


def truth(gap=False):
    meta = {
        "identifiable": not gap,
        "unsupported_q_mask": [gap, False, gap],
        "structural_positivity_violation": gap,
        "structural_followup_violation": False,
        "manski_ate_bounds": [-0.25, 0.75],
        "true_prop_ctx": [0.25, 0.5],
    }
    return SimpleNamespace(
        metadata=meta,
        n_q=3,
        is_exact_zero_effect=not gap,
        ate_pop=0.0,
        outcome_scale=2.0,
        cate_q=np.zeros(3),
        mu0_q=np.zeros(3),
        mu1_q=np.zeros(3),
    )


def estimate(ate=1.0, lo=0.0, cate=(0, 0, 0), **flags):
    extra = {"selected_alpha": 0, **flags}
    return schema.CausalPrediction(
        np.zeros(3), np.array(cate), np.array(cate), ate, 1.0, lo, 3.0, extra=extra
    )


def withheld(bounds, **flags):
    extra = dict(
        abstained=True,
        point_estimate_withheld=True,
        abstention_reason="example",
        identification_bounds={"manski_ate_bound": bounds},
        **flags,
    )
    return schema.CausalPrediction(
        *[np.full(3, np.nan) for _ in range(3)], *[math.nan] * 4, extra=extra
    )


class RecountTests(unittest.TestCase):
    def test_null_and_advisory(self):
        t = truth()
        a = estimate(selected_alpha=1e-15)
        b = estimate(
            lo=math.nextafter(0, 1),
            cate=(0, 0, 1),
            abstained=True,
            abstention_reason="example",
        )
        x, before = r.describe(t, a)
        y, after = r.describe(t, b)
        self.assertEqual(x["loss"]["adjustment"], 0.5)
        self.assertEqual(x["counts"]["null_open"], 1)
        self.assertEqual(y["counts"]["null_open"], 1)
        self.assertEqual(y["counts"]["advisory_release"], 1)
        self.assertIsNone(y["loss"])
        change = r.transitions(a, b, before, after)
        self.assertEqual((change["lost_hit"], change["gained_null_miss"]), (1, 1))

    def test_warnings_follow_patients(self):
        t = truth(True)
        a = withheld(
            [-0.25 + 5e-11, 0.8], query_positivity_supported=[False, True, True]
        )
        b = withheld(
            [-0.25, 0.7],
            followup_unsupported_query_mask=[True, True, False],
            query_joint_advisory=[False, False, True],
        )
        x, before = r.describe(t, a)
        y, after = r.describe(t, b)
        self.assertEqual(x["counts"]["covers_range"], 1)
        self.assertEqual(y["counts"]["withheld"], 1)
        self.assertEqual(y["counts"]["covers_range"], 0)
        self.assertEqual(y["counts"]["covers_truth"], 1)
        change = r.transitions(a, b, before, after)
        self.assertNotIn("lost_affected_either", change)
        self.assertEqual(change["lost_affected_correct_cause"], 1)
        self.assertEqual(change["gained_supported_either"], 1)
        self.assertEqual(change["gained_affected_ambiguity_only"], 1)

    def test_equal_law_weights_and_exact_ties(self):
        def law(errors):
            rows = []
            for i, x in enumerate(errors):
                a = estimate(x) if x is not None else withheld([-1, 1])
                scores = {
                    m: r.describe(truth(), p)[0]
                    for m, p in (("new", a), ("old", estimate(4)))
                }
                rows.append({"draw": i, "group": "powered", "methods": scores})
            return r.within_law(rows, "new", "old")

        x = law([2, 6, None])
        y = law([0, 0, 0])
        total = r.aggregate({"x": x, "y": y}, "adjustment")
        self.assertEqual(
            (total["pairs"], total["missing"], total["change"], total["mcse"]),
            (5, 1, -1, 0.5),
        )
        self.assertEqual(total["leave_one_out_change"], {"x": -2.0, "y": 0.0})
        self.assertEqual(law([4, math.nextafter(4, 5)])["adjustment"]["tied"], 1)
        self.assertIsNone(r.aggregate({"x": x, "y": law([1])}, "adjustment")["mcse"])
        self.assertIsNone(
            r.aggregate({"x": x, "y": law([None])}, "adjustment")["change"]
        )

    def test_summary_scopes_and_json(self):
        cases = []
        for group in ("null", "powered", "control", "structural"):
            p = withheld([-1, 1]) if group == "structural" else estimate()
            rec, events = r.describe(truth(group == "structural"), p)
            methods = {m: rec for m in r.modes(group, {"wide": {}})}
            changes = {"sequence-off": r.transitions(p, p, events, events)}
            cases.append(
                {
                    "law": group,
                    "group": group,
                    "draw": 0,
                    "methods": methods,
                    "changes": changes,
                }
            )
        report = json.loads(json.dumps(r.summarize(cases), allow_nan=False))
        primary = report["comparisons"]["sequence-off"]["co_primary"]
        self.assertEqual(primary["adjustment"]["pairs"], 2)
        self.assertEqual(primary["heterogeneity"]["pairs"], 1)
        self.assertEqual(list(report["comparisons"]["wide-off"]["by_law"]), ["control"])
        self.assertEqual(
            report["safety"]["overall"]["methods"]["sequence"]["withheld"], 1
        )
        self.assertEqual(
            report["safety"]["overall"]["changes"]["sequence-off"][
                "prediction_changed"
            ],
            0,
        )

    def test_npz_and_conditional_loss(self):
        study = SimpleNamespace(n_ctx=2, n_q=3, outcome_type="continuous", horizon=None)
        p = estimate(cate=(1, 2, 3))
        meta = {
            "input": "k",
            "method": "off",
            "seed": 0,
            "settings": {},
            "extra": p.extra,
            "prediction": p.digest("study", "off"),
        }
        fixture = io.BytesIO()
        np.savez(
            fixture,
            meta=json.dumps(meta),
            scalars=[1, 1, 0, 3],
            mu0=p.mu0,
            mu1=p.mu1,
            cate=p.cate,
            e_oof=[0, 0.75],
        )
        fixture.seek(0)
        q, oof = r.prediction(
            fixture, schema.CausalPrediction, study, truth(), "k", "off", {}
        )
        self.assertEqual(oof["e_oof"], 0.25)
        self.assertEqual(
            r.describe(truth(), q)[0]["loss"]["heterogeneity"], math.sqrt(14 / 3) / 2
        )
        fixture.seek(0)
        with self.assertRaisesRegex(ValueError, "metadata"):
            r.prediction(
                fixture, schema.CausalPrediction, study, truth(), "wrong", "off", {}
            )


if __name__ == "__main__":
    unittest.main()
