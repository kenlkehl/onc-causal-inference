"""Tests for the prior-rounds information-barrier hook (.claude/hooks/barrier_guard.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / ".claude" / "hooks" / "barrier_guard.py"


def _load():
    spec = importlib.util.spec_from_file_location("barrier_guard", GUARD)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


@pytest.fixture()
def policy(tmp_path, monkeypatch):
    monkeypatch.setenv("OCI_ROUNDS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.delenv("OCI_HELDOUT_ORACLE_ROOT", raising=False)
    sealed = tmp_path / "sealed_root"
    sealed.mkdir()
    (sealed / "SEALED").write_text("")
    base = guard.load_policy(guard.POLICY_FILE, tmp_path / "missing.local.json")
    base["sealed_roots"] = [str(tmp_path / "other_sealed")]
    return base, tmp_path, sealed


def _call(role, policy, tool, cwd=REPO, agent_type=None, **tool_input):
    payload = {"tool_name": tool, "tool_input": tool_input, "cwd": str(cwd)}
    if agent_type is not None:
        payload["agent_type"] = agent_type
    guard.decide(role, payload, policy)


def _denied(role, policy, tool, **kw):
    with pytest.raises(guard.Denied):
        _call(role, policy, tool, **kw)


def test_policy_file_is_valid_and_covers_all_roles():
    policy = guard.load_policy(guard.POLICY_FILE, Path("/nonexistent.local.json"))
    assert set(policy["roles"]) == {"heldout-challenger", "reserve-author", "prior-designer"}
    for rules in policy["roles"].values():
        assert rules["mode"] in ("allowlist", "denylist")
        assert "Agent" in rules["deny_tools"]


def test_challenger_cannot_read_the_training_prior(policy):
    pol, _, _ = policy
    for path in ("oci/tabular_pfn/prior.py", str(REPO / "oci/tabular_pfn/program_prior.py"),
                 "benchmarks/prior_rounds/library/round_01.json", "synthetic_data/longitudinal.py",
                 "heldout_bench/mechanisms.py", "oci/longitudinal/multimodal_pfn.py",
                 "oci/evaluation/sealed.py", "README.md"):
        _denied("heldout-challenger", pol, "Read", file_path=path)
    _denied("heldout-challenger", pol, "Grep", path="oci", pattern="family")
    _denied("heldout-challenger", pol, "Grep", pattern="family")  # defaults to the repo root
    _denied("heldout-challenger", pol, "Glob", path=str(REPO), pattern="oci/tabular_pfn/*.py")


def test_challenger_allowed_paths(policy):
    pol, tmp, _ = policy
    ws = tmp / "ws" / "challenger" / "round_01"
    _call("heldout-challenger", pol, "Read", file_path="causal_programs/expr.py")
    _call("heldout-challenger", pol, "Read", file_path="benchmarks/prior_rounds/burned/round_01/x.json")
    _call("heldout-challenger", pol, "Read", file_path="docs/prior_rounds_challenger.md")
    _call("heldout-challenger", pol, "Write", file_path=str(ws / "spec_a.json"))
    _call("heldout-challenger", pol, "Read", file_path=str(ws / "spec_a.json"))
    _call("heldout-challenger", pol, "Glob", path="causal_programs", pattern="**/*.json")
    _denied("heldout-challenger", pol, "Write", file_path="causal_programs/expr.py")
    _denied("heldout-challenger", pol, "Write", file_path=str(tmp / "ws" / "reserve" / "x.json"))


def test_challenger_bash_allowlist(policy):
    pol, tmp, _ = policy
    ws = tmp / "ws" / "challenger"
    ok = [
        "~/thisenv/bin/python -m causal_programs catalog",
        f"cd {REPO} && PYTHONPATH={REPO} OPENBLAS_NUM_THREADS=1 ~/thisenv/bin/python -m causal_programs validate {ws}/a.json",
        f"{Path.home()}/thisenv/bin/python -m causal_programs validate {ws}/a.json --plugins {ws}/plugins",
        f"~/thisenv/bin/python -m oci.rounds heldout submit --round 1 --kind tabular --tag x {ws}/a.json",
        "~/thisenv/bin/python -m oci.rounds heldout remaining --round 1",
        f"mkdir -p {ws}/round_01",
        f"ls {ws}/round_01",
    ]
    for command in ok:
        _call("heldout-challenger", pol, "Bash", command=command)
    bad = [
        "cat oci/tabular_pfn/prior.py",
        "grep -r family .",
        "~/thisenv/bin/python -c 'print(open(\"x\").read())'",
        "~/thisenv/bin/python -m causal_programs dl x.json --grammar benchmarks/prior_rounds/library/round_01.json",
        "~/thisenv/bin/python -m oci.rounds library freeze --round 1",
        "~/thisenv/bin/python -m causal_programs catalog | head",
        f"~/thisenv/bin/python -m causal_programs catalog > {ws}/c.txt",
        f"ls {tmp / 'ws' / 'reserve'}",
        "git show HEAD:oci/tabular_pfn/prior.py",
        "echo $OCI_HELDOUT_ORACLE_ROOT",
        "ls ; cat README.md",
    ]
    for command in bad:
        _denied("heldout-challenger", pol, "Bash", command=command)


def test_challenger_bash_cannot_bypass_path_checks(policy):
    """Shell expansion, quoting, relative paths, and env prefixes cannot reach denied paths."""

    pol, tmp, _ = policy
    ws = tmp / "ws" / "challenger"
    dl = "~/thisenv/bin/python -m causal_programs dl x.json --grammar "
    bad = [
        dl + "benchmarks/prior_rounds/l*/round_01.json",
        dl + "benchmarks/prior_rounds/lib?ary/round_01.json",
        dl + 'benchmarks/prior_rounds/lib"rary"/round_01.json',
        dl + "benchmarks/prior_rounds/lib\\rary/round_01.json",
        dl + "benchmarks/prior_rounds/{library,x}/round_01.json",
        dl + "${HOME}/x.json",
        dl + "benchmarks/prior_rounds/burned/../library/round_01.json",
        dl + "causal_programs/examples/default_grammar.json",
        dl + "--grammar=benchmarks/prior_rounds/library/round_01.json",
        f"~/thisenv/bin/python -m causal_programs validate {REPO}/oci/rounds/cli.py",
        "~/thisenv/bin/python -m causal_programs validate oci/rounds/cli.py",
        f"~/thisenv/bin/python -m causal_programs validate ~/{ws.name}/a.json",
        (f"~/thisenv/bin/python -m oci.rounds heldout submit --round 1 --kind table --tag x {ws}/a.json"
         f" --plugins {REPO}/oci/tabular_pfn"),
        f"PYTHONPATH={ws} ~/thisenv/bin/python -m causal_programs catalog",
        "PYTHONSTARTUP=x.py ~/thisenv/bin/python -m causal_programs catalog",
        f"OCI_ROUNDS_WORKSPACE={tmp}/elsewhere ~/thisenv/bin/python -m causal_programs catalog",
        "OMP_NUM_THREADS=abc ~/thisenv/bin/python -m causal_programs catalog",
        f"{ws}/python -m causal_programs catalog",
        "cd oci/tabular_pfn && ls",
    ]
    for command in bad:
        _denied("heldout-challenger", pol, "Bash", command=command)
    # Relative paths resolve against the directory after `cd`.
    _denied("heldout-challenger", pol, "Bash", cwd=tmp,
            command=f"cd {REPO} && ~/thisenv/bin/python -m causal_programs validate oci/tabular_pfn/prior.py")


def test_plugin_source_allowlist(tmp_path):
    from causal_programs.plugins import check_plugin_source, load_plugins

    good = (
        "from __future__ import annotations\n"
        "import math\n"
        "import numpy as np\n"
        "from causal_programs.expr import OpSpec\n"
        "OPS_EXTRA = {'sq': OpSpec('sq', 1, (), lambda z: np.square(z) + math.pi * 0, 'square')}\n"
    )
    check_plugin_source(good, "good.py")
    bad = [
        "import os\n",
        "import numpy.lib\n",
        "from pathlib import Path\n",
        "x = open('/etc/passwd').read()\n",
        "import numpy as np\nx = np.load('a.npy')\n",
        "import numpy as np\nx = np.ctypeslib\n",
        "x = (1).__class__.__subclasses__()\n",
        "x = getattr(int, 'real')\n",
        "x = eval('1')\n",
        "x = __import__('os')\n",
        "from . import y\n",
        "def f():\n    global z\n",
        "x = '__globals__'\n",
    ]
    for source in bad:
        with pytest.raises(ValueError):
            check_plugin_source(source, "bad.py")
    d = tmp_path / "plugs"
    d.mkdir()
    (d / "evil.py").write_text("import os\nOPS_EXTRA = {}\n")
    with pytest.raises(ValueError, match="not allowed"):
        load_plugins(d)
    assert load_plugins(d, trusted=True) == []


def test_challenger_cannot_spawn_agents_or_browse(policy):
    pol, _, _ = policy
    for tool in ("Agent", "Skill", "WebFetch", "WebSearch"):
        _denied("heldout-challenger", pol, tool)


def test_reserve_author_is_isolated_from_rounds(policy):
    pol, tmp, _ = policy
    _denied("reserve-author", pol, "Read", file_path="benchmarks/prior_rounds/burned/round_01/x.json")
    _denied("reserve-author", pol, "Read", file_path="artifacts/prior_rounds/feedback/round_01.md")
    _denied("reserve-author", pol, "Read", file_path=str(tmp / "ws" / "challenger" / "a.json"))
    _call("reserve-author", pol, "Write", file_path=str(tmp / "ws" / "reserve" / "r.json"))
    _call("reserve-author", pol, "Bash",
          command=f"~/thisenv/bin/python -m oci.rounds reserve submit --kind tabular --tag t {tmp}/ws/reserve/r.json")
    _denied("reserve-author", pol, "Bash",
            command=f"~/thisenv/bin/python -m oci.rounds heldout submit --round 1 {tmp}/ws/reserve/r.json")


def test_prior_designer_denylist(policy):
    pol, tmp, _ = policy
    _call("prior-designer", pol, "Read", file_path="oci/tabular_pfn/prior.py")
    _call("prior-designer", pol, "Edit", file_path="benchmarks/prior_rounds/library/round_02.json")
    _call("prior-designer", pol, "Bash", command="grep -rn family oci/tabular_pfn | head")
    _denied("prior-designer", pol, "Read", file_path=str(tmp / "ws" / "challenger" / "a.json"))
    _denied("prior-designer", pol, "Read", file_path="artifacts/prior_rounds/round_01/test/inputs.parquet")
    _denied("prior-designer", pol, "Bash", command=f"cat {tmp}/ws/challenger/a.json")
    _denied("prior-designer", pol, "Read", file_path="artifacts/prior_rounds/reserve/tabular/manifest.json")
    _denied("prior-designer", pol, "Glob", path="artifacts/heldout_2026-12-09/test_shift", pattern="**/*")
    _denied("prior-designer", pol, "Bash", command="ls artifacts/heldout_2026-12-09/test_iid/notes_only")
    _call("prior-designer", pol, "Read", file_path="artifacts/prior_rounds/round_01/val/report.md")
    _call("prior-designer", pol, "Read", file_path="artifacts/heldout_2026-12-09/validation/manifest.json")
    _denied("prior-designer", pol, "Agent")


def test_sealed_roots_and_markers_refused_for_every_role(policy, monkeypatch):
    pol, tmp, sealed = policy
    for role in ("heldout-challenger", "reserve-author", "prior-designer"):
        _denied(role, pol, "Read", file_path=str(sealed / "anything.json"))
        _denied(role, pol, "Read", file_path=str(tmp / "other_sealed" / "x"))
    monkeypatch.setenv("OCI_HELDOUT_ORACLE_ROOT", str(tmp / "env_root"))
    _denied("prior-designer", pol, "Bash", command=f"ls {tmp}/env_root")
    _denied("prior-designer", pol, "Read", file_path=str(tmp / "env_root" / "x"))


def test_other_agents_calls_pass_through(policy):
    pol, _, _ = policy
    _call("heldout-challenger", pol, "Read", agent_type="prior-designer", file_path="oci/tabular_pfn/prior.py")
    _denied("heldout-challenger", pol, "Read", agent_type="heldout-challenger", file_path="oci/tabular_pfn/prior.py")


def test_unknown_role_fails_closed(policy):
    pol, _, _ = policy
    _denied("nobody", pol, "Read", file_path="causal_programs/expr.py")


def test_cli_exit_codes(tmp_path):
    env_payload = {"tool_name": "Read", "tool_input": {"file_path": "oci/tabular_pfn/prior.py"}, "cwd": str(REPO)}
    proc = subprocess.run([sys.executable, str(GUARD), "heldout-challenger"], input=json.dumps(env_payload),
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 2 and "barrier" in proc.stderr
    ok_payload = {"tool_name": "Read", "tool_input": {"file_path": "causal_programs/__init__.py"}, "cwd": str(REPO)}
    proc = subprocess.run([sys.executable, str(GUARD), "heldout-challenger"], input=json.dumps(ok_payload),
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run([sys.executable, str(GUARD), "heldout-challenger"], input="not json",
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 2
