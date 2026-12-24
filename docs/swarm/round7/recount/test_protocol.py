"""Artificial records for hand-checking the publication and probe interfaces."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount as audit


class Records(unittest.TestCase):
    def test_matching(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder)
            manifest = {}

            def save(name, data):
                raw = json.dumps(data).encode()
                (root / name).write_bytes(raw)
                manifest[name] = audit.digest(raw)

            roster = [{"key": str(i), "payload": f"P{i}"} for i in range(50)]
            settings = {m: {"variant": i} for i, m in enumerate(audit.METHODS)}
            auth = [
                [str(i), m]
                for i in reversed(range(50))
                for m in audit.METHODS[:: (-1) ** i]
            ]
            jobs = []
            for i, (k, m) in enumerate(auth):
                h = f"dummydigest{i}"
                job = {"method": m, "key": k, "files": {"p.npz": h}, "status": 0}
                rec = {
                    "input": k,
                    "method": m,
                    "payload": f"P{k}",
                    "prediction": h,
                    "settings": settings[m],
                    "seed": 0,
                }
                jobs.append({"job": job, "receipt": rec})
                manifest[f"predictions/{i:03}_{m}.npz"] = h
            save("seal.json", {"roster": roster})
            save("authorization.json", {"jobs": auth})
            save("jobs.json", jobs)
            save("frozen.json", {"files": manifest})
            _, files = audit.evidence(root, settings)
            self.assertEqual(files["49", "candidate"][0].name, "000_candidate.npz")
            self.assertEqual(files["0", "candidate"][0].name, "099_candidate.npz")
            jobs[0]["receipt"]["input"] = "0"
            save("jobs.json", jobs)
            manifest.pop("frozen.json")
            save("frozen.json", {"files": manifest})
            with self.assertRaises(ValueError):
                audit.evidence(root, settings)

    def test_public(self):
        small = {"coh": 0.0, "ate_err": 0.0, "eif_se_n": 1.0}
        null = {"ate": 0.0, "false_het_sd": 0.06, "eif_se_n": 1.0}
        checks = {
            "swap": {"by_outcome": {"a": 0.001}},
            "affine": {"components": {"b": 0.002}},
            "coding": {"components": {"x": 0.002}},
            "batch": {"components": {"c": 0.000001}},
            "text": {"note_order_max_err": 0.0001, "boilerplate_shift": 0.05},
            "rmst": {"swap_norm_err": 0.002, "horizon_scale_norm_err": 0.002},
            "small": {"binary": small, "continuous": small},
            "null": {
                "conf_null_pos": null,
                "conf_null_rev": null,
                "prog_pair_null": null,
                "rct_null": null,
            },
        }
        for i in range(5):
            v = {
                "seed": i,
                "pehe_noisy": 1.25 if i < 4 else 1.251,
                "pehe_clean": 1.0,
                "eif_se_n": 1.0,
                "ate_err_noisy": 3.5,
                "ate_err_clean": 0.0,
            }
            checks[f"noise_{i}"] = {"per_seed": [v], "p_noise_added": 200}
        data = {
            "settings": {m: {} for m in audit.METHODS},
            "source": "stub",
            "results": [],
        }
        for m in audit.METHODS:
            for name, details in checks.items():
                data["results"].append(
                    {
                        "job": f"{m}.{name}",
                        "details": details,
                        "settings": {},
                        "source": "stub",
                        "passed": name != "noise_4",
                    }
                )
        self.assertEqual(
            audit.public_failures(data), {m: ["noise_4"] for m in audit.METHODS}
        )
        data["results"][-1]["passed"] = True
        with self.assertRaises(ValueError):
            audit.public_failures(data)
        data["results"].pop()
        with self.assertRaises(ValueError):
            audit.public_failures(data)


if __name__ == "__main__":
    unittest.main()
