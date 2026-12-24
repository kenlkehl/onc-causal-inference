"""Run with python -I -B test_recount.py. All examples are hand-built."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount as audit


def truth(group="null", follow=False, null=False):
    struct = group == "structural"
    md = {
        "identifiable": not struct,
        "unsupported_q_mask": [struct, False, struct, False],
        "structural_positivity_violation": struct and not follow,
        "structural_followup_violation": struct and follow,
    }
    if struct:
        md["manski_ate_bounds"] = [-1.0, 2.0]
    return SimpleNamespace(
        metadata=md,
        is_exact_zero_effect=null or group == "null",
        n_q=4,
        ate_pop=0.0,
        outcome_scale=2.0,
        cate_q=np.zeros(4),
    )


def pred(
    point=0.0, alpha=0.0, cate=0.0, assignment=(), followup=(), bounds=(-1.0, 2.0)
):
    withheld = point is None
    e = {
        "point_estimate_withheld": withheld,
        "abstained": withheld,
        "selected_alpha": alpha,
        "query_positivity_supported": [j not in assignment for j in range(4)],
        "followup_unsupported_query_mask": [j in followup for j in range(4)],
    }
    s = [point, 0.2, -1.0, 1.0]
    if withheld:
        e.update(abstention_reason="gap", manski_ate_bound=bounds)
        cate = np.nan
        s = [np.nan] * 4
    v = np.broadcast_to(np.asarray(cate, dtype=float), (4,)).copy()
    return e, {"scalars": np.array(s), "cate": v, "mu1": v.copy(), "mu0": v * 0.0}


def draw(t, r, c):
    return audit.compare(
        {"law": "x", "draw": 0, "group": "null", "key": "abc"},
        t,
        {"reference": r, "candidate": c},
    )


def panel():
    rows = []
    for j, group in enumerate(
        ["null"] * 2 + ["powered"] * 3 + ["weak"] + ["structural"] * 2 + ["control"] * 2
    ):
        t = truth(group, follow=j == 7, null=j == 8)
        for i in range(5):
            r = pred(0.75, cate=0.50 if group == "powered" else 0.0)
            c = pred(0.25, cate=0.25 if group == "powered" else 0.0)
            if group == "structural":
                r = c = pred(None, **{("assignment" if j == 6 else "followup"): [0, 2]})
            rows.append(
                dict(draw(t, r, c), law=f"L{j}", key=f"{j}-{i}", group=group, draw=i)
            )
    return rows


class Recount(unittest.TestCase):
    def test_null(self):
        t = truth()
        t.ate_pop = 1e-12
        p = pred(1e-12, 0.01, 1e12 + 0.1)
        p[1]["scalars"][2] = 1e-12
        d = draw(t, pred(), p)
        self.assertTrue(d["candidate"]["hit"] and d["candidate"]["null_miss"])
        self.assertTrue(d["paired"]["new_null_open"] and d["candidate"]["gate"])
        self.assertFalse(d["candidate"]["varying"])
        d = draw(t, pred(), pred(cate=[0.0, 1.0, 0.0, 0.0]))
        self.assertTrue(d["candidate"]["varying"] and d["paired"]["new_null_open"])
        self.assertEqual(d["candidate"]["pehe"], 0.25)
        self.assertFalse(d["candidate"]["gate"])

    def test_advisory_and_suppression(self):
        advisory = pred()
        advisory[0]["abstained"] = True
        p = draw(truth(), pred(), advisory)
        self.assertTrue(p["candidate"]["released"] and p["paired"]["new_advisory"])
        self.assertFalse(p["candidate"]["eligible"])
        leak = pred(None)
        leak[1]["mu1"][1] = 0.0
        with self.assertRaises(ValueError):
            draw(truth(), pred(), leak)
        p = draw(truth("structural"), pred(None), pred(None, bounds=(-0.5, 2.0)))
        self.assertTrue(p["candidate"]["contains_truth"])
        self.assertFalse(p["candidate"]["contains_range"])
        p = draw(
            truth("structural"),
            pred(None),
            pred(None, bounds=(-1.0 + 5e-11, 2.0 - 5e-11)),
        )
        self.assertTrue(p["candidate"]["contains_range"])

    def test_warnings(self):
        r = pred(None, assignment=[0, 1, 2])
        c = pred(None, followup=[0, 3])
        c[0]["followup_support"] = {"query_ambiguous": [True, False, False, False]}
        d = draw(truth("structural"), r, c)
        self.assertEqual(
            [d["candidate"][k] for k in ("tp", "fn", "fp", "tn", "ambiguous")], [1] * 5
        )
        self.assertEqual(
            [
                d["paired"][k]
                for k in ("lost_combined", "lost_correct", "new_false", "cleared_false")
            ],
            [1, 2, 1, 1],
        )
        c[0]["followup_unsupported_query_mask"][0] = False
        with self.assertRaises(ValueError):
            draw(truth("structural"), r, c)

    def test_joint_ambiguity(self):
        r = pred(None)
        c = pred(None, assignment=[0, 1, 2], followup=[2, 3])
        e = c[0]
        e["query_joint_warning"] = [True, True, True, False]
        e["support_screen"] = {
            "lexical": {"query_ambiguous": [True, True, False, False]},
            "factors": {"query_ambiguous": [False, True, True, False]},
        }
        e["followup_support"] = {"query_ambiguous": [False, False, True, True]}
        t = truth("structural")
        counts = draw(t, r, c)["candidate"]
        self.assertEqual(counts["assignment_ambiguous"], 3)
        self.assertEqual(counts["followup_ambiguous"], 2)
        self.assertEqual(counts["ambiguous"], 4)
        self.assertEqual((counts["tp"], counts["correct_tp"], counts["fp"]), (2, 2, 2))
        e["support_screen"]["lexical"] = {"active": False}
        self.assertEqual(draw(t, r, c)["candidate"]["assignment_ambiguous"], 2)
        e["query_joint_warning"][2] = False
        with self.assertRaises(ValueError):
            draw(t, r, c)
        e["query_joint_warning"][2] = True
        e["query_positivity_supported"][2] = True
        with self.assertRaises(ValueError):
            draw(t, r, c)

    def test_structural_advisory(self):
        advisory = pred()
        advisory[0]["abstained"] = True
        d = draw(truth("structural"), pred(None), advisory)
        self.assertTrue(d["candidate"]["advisory"] and d["candidate"]["released"])
        self.assertTrue(d["paired"]["new_structural_release"])
        self.assertFalse(d["paired"]["new_advisory"] or d["candidate"]["suppressed"])

    def test_rules(self):
        rows = panel()
        good = {"reference": ["noise_3"], "candidate": []}
        out = audit.report(rows, good)
        self.assertTrue(out["original_pass"] and out["strict_pass"])
        self.assertEqual(out["primary"]["ate"]["change"], -0.25)
        self.assertEqual(out["primary"]["pehe"]["change"], -0.125)
        self.assertEqual(out["totals"]["structural"]["reference"]["tp"], 20)
        bad = draw(
            truth("structural"),
            pred(None, assignment=[0, 2]),
            pred(None, followup=[0, 1, 2]),
        )
        rows[30].update({k: bad[k] for k in ("reference", "candidate", "paired")})
        out = audit.report(rows, good)
        self.assertTrue(out["original_pass"])
        self.assertEqual(out["strict_vetoes"], ["lost_correct", "new_false"])
        self.assertIn(
            "public_checks",
            audit.report(rows, {"candidate": ["noise_2"]})["original_vetoes"],
        )
        rows[10]["candidate"]["eligible"] = False
        self.assertIn("pehe_incomplete", audit.report(rows, good)["original_vetoes"])

    def test_paired_se(self):
        rows = panel()[10:20]
        for x, c in zip(rows, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, None, None, None]):
            x["candidate"].update(pehe=c, eligible=c is not None)
        out = audit.primary(rows, "pehe")
        self.assertEqual(out["pairs"], 7)
        self.assertEqual(out["candidate"], 4.0)
        self.assertAlmostEqual(out["mcse"], math.sqrt(2.5 / 5 + 2 / 2) / 2)
        rows[5]["candidate"]["eligible"] = False
        self.assertIsNone(audit.primary(rows, "pehe")["mcse"])
        rows[6]["candidate"]["eligible"] = False
        self.assertAlmostEqual(audit.primary(rows, "pehe")["mcse"], math.sqrt(0.5))

    def test_strict(self):
        rows = panel()[:5]
        losses = [0.1, 0.2, 1.0, 1e13, 0.25]
        for x, r, c in zip(rows, losses, losses[::-1]):
            x["reference"]["ate"], x["candidate"]["ate"] = r, c
        self.assertFalse(audit.primary(rows, "ate")["improved"])
        rows[0]["candidate"]["ate"] = math.nextafter(0.25, 0.0)
        self.assertTrue(audit.primary(rows, "ate")["improved"])

    def test_prediction_io(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder) / "handmade.npz"
            e, a = pred(0.3)
            meta = json.dumps(
                {
                    "method": "candidate",
                    "input": "q",
                    "settings": {},
                    "seed": 0,
                    "extra": e,
                }
            )
            np.savez_compressed(path, meta=meta, **a)
            h = audit.digest(path.read_bytes())
            got = audit.read_npz(path, h, "q", "candidate", {}, 4)
            self.assertEqual(audit.measure(truth(), *got)[0]["ate"], 0.15)
            for sha, key in [(h, "other"), ("wrong", "q")]:
                with self.assertRaises(ValueError):
                    audit.read_npz(path, sha, key, "candidate", {}, 4)


if __name__ == "__main__":
    unittest.main()
