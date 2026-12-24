"""Exercise only the recount's generator interface with inline dummy objects."""

import hashlib
import json
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount as audit


@dataclass
class Input:
    original: str
    study_id: str = "dummy"
    manual_feature_names: tuple = ("ignored",)
    d_manual: int = 1

    def input_digest(self):
        if self.study_id == "study" and self.manual_feature_names == ("column_0",):
            return "anonymous-" + self.original
        return self.original


@dataclass
class Truth:
    metadata: dict
    values: np.ndarray


class Interface(unittest.TestCase):
    def test_inline(self):
        laws, roster = [], []
        for j in range(10):
            md = {"law_id": f"l{j}", "evaluation_group": "test"}

            def sample(i, md=md):
                s = Input(md["law_id"] + str(i))
                return s, Truth(md, np.array([float(i), np.nan]))

            laws.append(SimpleNamespace(law_id=md["law_id"], sample_draw=sample))
            for i in range(5):
                orig = md["law_id"] + str(i)
                encoded = json.dumps(
                    {"metadata": md, "values": [float(i), {"$float": "nan"}]},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                roster.append(
                    {
                        "law": md["law_id"],
                        "draw": i,
                        "group": "test",
                        "key": "anonymous-" + orig,
                        "original": orig,
                        "target": hashlib.sha256(encoded).hexdigest(),
                    }
                )
        interface = SimpleNamespace(
            __file__=__file__,
            compute_r7_sealed_eval_manifest=lambda: {"manifest_sha256": "dummy"},
            get_adversarial_healthcare_r7_sealed_eval_laws=lambda: reversed(laws),
        )
        package = SimpleNamespace(adversarial_healthcare_r7_dgps=interface)
        seal = {"lock": {"manifest": "dummy"}, "roster": roster[::-1]}
        mock = {
            "benchmarks": SimpleNamespace(swarm_bench_v1=package),
            "benchmarks.swarm_bench_v1": package,
        }
        with patch.dict(sys.modules, mock), patch.object(sys, "path", list(sys.path)):
            reads = list(audit.targets(HERE, seal))
            self.assertEqual([x[0] for x in reads], roster)
            seal["roster"][0]["target"] = "changed"
            with self.assertRaises(ValueError):
                list(audit.targets(HERE, seal))


if __name__ == "__main__":
    unittest.main()
