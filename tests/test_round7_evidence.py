"""Public file and schedule falsification tests without a generator or fit."""

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from scripts.swarm import round7_evidence as ev
from scripts.swarm import round7_factual as f
from scripts.swarm import round7_probes as probes
from scripts.swarm import round7_trial as tr


def roster():
    rows = []
    for group, n in tr.GROUPS.items():
        for i in range(n):
            for j in tr.DRAWS:
                k = len(rows)
                rows.append(
                    {
                        "key": f.fingerprint(k),
                        "original": f.fingerprint([k]),
                        "target": f.fingerprint([-k - 2]),
                        "study_id": str(k),
                        "law": group + str(i),
                        "draw": j,
                        "group": group,
                        "family": group,
                    }
                )
    return sorted(rows, key=lambda r: (r["law"], r["draw"]))


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "target", "draw", "order", "group", "foreign"]
)
def test_complete_mandatory_schedule(bad):
    r = roster()
    schedule = tr.schedule(r)
    assert len(schedule) == 100
    assert [m for _, m in schedule[:4]] == [
        "reference",
        "candidate",
        "candidate",
        "reference",
    ]
    if bad == "missing":
        r.pop()
    elif bad == "duplicate":
        r[0]["key"] = r[-1]["key"]
    elif bad == "target":
        r[0]["target"] = r[1]["target"]
    elif bad == "draw":
        r[0]["draw"] = 1
    elif bad == "order":
        r.reverse()
    elif bad == "group":
        r[0]["group"] = "null"
    else:
        r[0]["key"] = "../arbitrary"
    with pytest.raises(ValueError):
        tr.schedule(r)


def test_no_launch_reentry(tmp_path):
    ev.dump(tmp_path / "authorization.json", tr.authorization({"roster": roster()}))
    tr.claim(tmp_path, "commit", 4)
    with pytest.raises(FileExistsError):
        tr.claim(tmp_path, "commit", 4)
    with pytest.raises(ValueError, match="Wrong attempt"):
        tr._start_matches(tmp_path, "another")
    (tmp_path / "authorization.json").write_text("{}")
    with pytest.raises(ValueError, match="Wrong attempt"):
        tr._start_matches(tmp_path, "commit")


def test_clean_export_bound_to_real_git(tmp_path):
    repo = tmp_path / "repository"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Local test",
                "-c",
                "user.email=probe@local.invalid",
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    export = tmp_path / "export"
    for path in (
        "oci/__init__.py",
        "scripts/driver.py",
        "tests/example.py",
        "benchmarks/schema.py",
        "pyproject.toml",
        ev.LOCK,
    ):
        source = repo / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("v1\n")
        target = export / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    git("add", "-f", ".")
    git("commit", "-qm", "initial")
    v1 = ev.live_head(repo)
    ev.validate_source(repo, v1, export)
    (export / "tests/extra.py").write_text("")
    with pytest.raises(ValueError, match="source export"):
        ev.validate_source(repo, v1, export)
    (export / "tests/extra.py").unlink()
    (export / "oci/__init__.py").write_text("replaced")
    with pytest.raises(ValueError, match="source export"):
        ev.validate_source(repo, v1, export)
    (export / "oci/__init__.py").unlink()
    (export / "oci/__init__.py").symlink_to(repo / "oci/__init__.py")
    with pytest.raises(ValueError, match="regular file"):
        ev.validate_source(repo, v1, export)
    (repo / "scripts/driver.py").write_text("modified")
    with pytest.raises(ValueError, match="modified"):
        ev.live_head(repo)
    (repo / "tests/addition.py").write_text("extra")
    git("add", "-f", ".")
    git("commit", "-qm", "unexpected")
    v2 = ev.live_head(repo)
    assert ev.parent(repo, v2) == v1
    with pytest.raises(ValueError, match="locked boundary"):
        ev.additions(repo, v2, {"tests/addition.py"})
    with pytest.raises(ValueError, match="locked boundary"):
        ev.additions(repo, v2, {"scripts/driver.py", "tests/addition.py"})

    table = repo / ev.DOC / "results/table.csv"
    table.parent.mkdir()
    table.write_text("toy")
    git("add", "-f", ".")
    git("commit", "-qm", "table")
    v3 = ev.live_head(repo)
    record = {"table.csv": f.sha(table)}
    tr.verify_score_commit(repo, v2, v3, record)
    with pytest.raises(ValueError, match="immediately"):
        tr.verify_score_commit(repo, v1, v3, record)
    with pytest.raises(ValueError, match="committed scores"):
        tr.verify_score_commit(repo, v2, v3, {"table.csv": "wrong"})
    git("commit", "--allow-empty", "-qm", "same bytes")
    with pytest.raises(ValueError, match="locked boundary"):
        tr.verify_score_commit(repo, v2, ev.live_head(repo), record)


def test_import_origin_and_stripped_export(tmp_path, monkeypatch):
    import sys

    assert ev.worker_files(
        {
            "oci/models/dina.py": "a",
            ev.WORKER: "b",
            "benchmarks/law": "c",
            "tests/exp": "d",
            "oci/evaluation/sealed.py": "e",
            "oci/swarm_pipeline/data.npz": "f",
            "oci/swarm_pipeline/unknown.py": "g",
        }
    ) == {"oci/models/dina.py": "a", ev.WORKER: "b"}
    assert all((f.ROOT / x).is_file() for x in ev.WORKER_PATHS)
    monkeypatch.setitem(
        sys.modules, "oci.stale", SimpleNamespace(__file__=str(tmp_path / "stale.py"))
    )
    with pytest.raises(ValueError, match="Foreign import"):
        ev.check_imports(f.ROOT)


def test_inventory_internal_binding_even_when_outer_hashes_updated(tmp_path):
    seal = {"roster": roster()}
    ev.dump(tmp_path / "seal.json", seal)
    ev.dump(tmp_path / "authorization.json", tr.authorization(seal))
    tr.claim(tmp_path, "a", 1)
    pred = tmp_path / "predictions"
    pred.mkdir()
    jobs = []
    for j, (key, m) in enumerate(tr.schedule(seal["roster"])):
        payload = pred / tr._filename(j, m)
        payload.write_bytes(f"toy {key} {m}".encode())
        receipt = {"input": key, "method": m, "prediction": f.sha(payload)}
        import hashlib

        jobs.append(
            {
                "receipt": receipt,
                "failed_first": None,
                "job": {
                    "log_hex": "",
                    "key": key,
                    "method": m,
                    "status": 0,
                    "files": {
                        "p.npz": f.sha(payload),
                        "process.log": hashlib.sha256(b"").hexdigest(),
                        "receipt.json": hashlib.sha256(
                            (f.canonical(receipt) + "\n").encode()
                        ).hexdigest(),
                    },
                },
            }
        )

    def freeze():
        (tmp_path / "jobs.json").unlink(missing_ok=True)
        ev.dump(tmp_path / "jobs.json", jobs)
        (tmp_path / "frozen.json").unlink(missing_ok=True)
        ev.dump(
            tmp_path / "frozen.json", {"launch": "a", "files": ev.inventory(tmp_path)}
        )

    freeze()
    tr.verify_inventory(tmp_path, seal, "a")
    data = payload.read_bytes()
    payload.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="publication"):
        tr.verify_inventory(tmp_path, seal, "a")
    freeze()
    with pytest.raises(ValueError, match="match jobs"):
        tr.verify_inventory(tmp_path, seal, "a")
    payload.write_bytes(data)
    jobs.reverse()
    freeze()
    with pytest.raises(ValueError, match="schedule"):
        tr.verify_inventory(tmp_path, seal, "a")
    jobs.reverse()
    jobs[-1]["failed_first"] = jobs[-1]["job"]
    freeze()
    with pytest.raises(ValueError, match="retry"):
        tr.verify_inventory(tmp_path, seal, "a")


def test_five_noise_decisions_cannot_be_relabelled():
    for i in range(5):
        result = {
            "seed": i,
            "study_seed": 61 + i,
            "pehe_clean": 0.2,
            "pehe_noisy": 0.3,
            "pehe_degradation_ratio": 1.5,
            "eif_se_n": 0.05,
            "ate_err_noisy": 0.02,
            "ate_err_clean": 0.02,
            "passed": False,
        }
        data = {
            "seeds": [i],
            "p_signal": 8,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "per_seed": [result],
            "n_seeds_passed": 0,
        }
        assert not probes.verdict(f"noise_{i}", data)
        result["passed"] = True
        with pytest.raises(ValueError, match="noise decision"):
            probes.verdict(f"noise_{i}", data)
        result["pehe_degradation_ratio"] = 1.2
        with pytest.raises(ValueError, match="ratio"):
            probes.verdict(f"noise_{i}", data)


@pytest.mark.parametrize(
    "other",
    [
        "oci/added.py",
        "scripts/swarm/new.py",
        "docs/swarm/round7/../other",
        "benchmarks/other.py",
        None,
    ],
)
def test_law_author_cannot_add_worker_code_or_substitute_files(other):
    private = dict.fromkeys(ev.PRIVATE_PATHS, "c" * 64)
    ev.validate_private(private, "d" * 64)
    private.pop(ev.GENERATOR)
    if other is not None:
        private[other] = "b" * 64
    with pytest.raises(ValueError, match="generator paths"):
        ev.validate_private(private, "d" * 64)


def test_io_failures_and_displaced_package_imports(tmp_path, monkeypatch):
    p = tmp_path / "oci" / "other.py"
    p.parent.mkdir()
    p.touch()
    m = SimpleNamespace(__file__=str(p))
    with pytest.raises(ValueError, match="Foreign import"):
        f.check_module_path("oci.expected", m, tmp_path)
    f.check_module_path("oci.other", m, tmp_path)
    with pytest.raises(ValueError, match="Foreign import"):
        f.check_module_path("oci.other", SimpleNamespace(__file__=None), tmp_path)

    def broken_tree(root, *, onerror):
        onerror(PermissionError("unreadable"))

    monkeypatch.setattr(ev.os, "walk", broken_tree)
    with pytest.raises(PermissionError, match="unreadable"):
        ev.inventory(tmp_path)
