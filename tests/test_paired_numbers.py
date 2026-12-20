"""Integration checks for training without auxiliary randomized questions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.representation_lab import readers
from scripts.estimator_lab import paired_numbers as paired


def sources(tmp_path):
    groups = [("first", np.arange(200)), ("next", np.arange(201, 500))]
    ids, site, ref, tr, va = paired.partitions(groups)
    metadata = {
        "order": paired.people(ids),
        "partitions": paired.people(np.r_[tr, va, site]),
        "ref_sha": paired.people(ids[ref]),
        "train_sha": paired.people(ids[tr]),
        "valid_sha": paired.people(ids[va]),
        "tokenizer": "vocab",
        "tags": [(str(i), "level") for i in range(128)],
        "min_people": 2,
        "variance": [1.0] * 128,
        "remove_dates": True,
        "algorithm": paired.digest(Path(paired.cross_records.__file__)),
        "inputs": {s: [] for s, _ in groups},
    }
    p = tmp_path / "pretreatment.npz"
    y = np.random.default_rng(47).standard_normal((len(ids), 128))
    return groups, ids, p, y, metadata


def test_no_trial_targets_mixed_into_history_training(tmp_path):
    groups, ids, p, y, meta = sources(tmp_path)

    def read(**update):
        np.savez(p, labels=y, meta=json.dumps({**meta, **update}), rows=ids)
        return paired.pre_index(p, groups, "vocab")

    np.testing.assert_array_equal(y, read()[0])
    for chg in (
        {"order": "bad"},
        {"tokenizer": "other"},
        {"partitions": "bad"},
        {"trials": "supplement"},
        {"tags": [("channel", "treatment")] * 128},
        {"remove_dates": False},
    ):
        with pytest.raises(ValueError):
            read(**chg)
    y[3, 5] = np.nan
    with pytest.raises(ValueError):
        read()


def test_source_roles_match_both_layers(tmp_path, monkeypatch):
    groups, ids, p, y, meta = sources(tmp_path)
    monkeypatch.setattr(paired, "split", lambda r, g: groups)
    for k in meta["inputs"]:
        aux = tmp_path / "auxiliary" / k
        aux.mkdir(parents=True)
        for path in (tmp_path / (k + ".npz"), aux / "records.npz", aux / "tokens.bin"):
            path.write_text(k)
            meta["inputs"][k].append(paired.digest(path))
    tok = tmp_path / "tokenizer.json"
    tok.write_text("terms")
    meta["tokenizer"] = paired.digest(tok)
    np.savez(p, labels=y, meta=json.dumps(meta), rows=ids)
    args = SimpleNamespace(
        root=tmp_path,
        pairs=p,
        raw=tmp_path,
        series=tmp_path,
        out=tmp_path / "run",
        device="cpu",
    )
    paired.prepare(args)
    paired.prepare(args)
    with np.load(args.out / "targets.npz") as f:
        assert json.loads(str(f["info"]))["trials"] is None
        np.testing.assert_array_equal(f["labels"], y)
    save = args.out / "pfn" / "best.pt"
    save.parent.mkdir()
    net = readers.Model(readers.Config("pfn", targets=128))
    cfg = {
        "trials": None,
        "targets": paired.digest(args.out / "targets.npz"),
        "sites": 21,
        "stride": 1,
    }

    def check(mod):
        torch.save(
            {
                "weights": net.state_dict(),
                "info": {"config": vars(net.cfg), "spec": {**cfg, **mod}},
            },
            save,
        )
        return paired.checked(args, save)[0]

    ok = check({})
    x = np.random.default_rng(22).normal(size=(19, 128)).astype("f")
    np.testing.assert_allclose(
        paired.head(ok, x),
        net.eval().head(torch.from_numpy(x)).detach().numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        paired.head(ok, x[:1]), paired.head(ok, x)[:1], atol=1e-6
    )
    for chg in ({"targets": "different"}, {"trials": "extra"}, {"stride": 4}):
        with pytest.raises(ValueError):
            check(chg)
    tok.write_text("new")
    with pytest.raises(ValueError):
        paired.prepare(args)
