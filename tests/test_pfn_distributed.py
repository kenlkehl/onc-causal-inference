"""Exercise the real PFN optimizers with tiny studies and two torchrun ranks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from oci.longitudinal.multimodal_pfn import train_multimodal_pfn
from oci.tabular_pfn.distributed import TrainingGroup, training_session
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.training import run_tabular_training
from tests.test_multimodal_programs import _common_kwargs, _tiny_setup, _tiny_v4_config


def test_recovery_and_bounded_resume_preserve_training(tmp_path, monkeypatch):
    from oci.tabular_pfn import training

    options = dict(
        steps=5, device="cpu", cfg=_tiny_v4_config(),
        prior=PriorConfig(min_features=12, max_features=16, family_weights=(1, 0, 0, 0, 0, 0, 0, 0)),
        min_context_size=24, context_size=36, query_size=8, grad_accum_steps=2,
        eval_every=0, warmup_steps=1, save_every=5,
    )
    full, split = tmp_path / "full", tmp_path / "split"
    run_tabular_training(full, **options)
    saves = []
    save = training.save_tabular_checkpoint

    def record(path, model, optimizer, step, settings, prior):
        saves.append(step)
        save(path, model, optimizer, step, settings, prior)

    monkeypatch.setattr(training, "save_tabular_checkpoint", record)
    run_tabular_training(split, **options, recovery_every=2, stop_at_step=3)
    assert saves == [2, 3]
    run_tabular_training(split, **options, resume=True, recovery_every=2)
    assert saves == [2, 3, 4, 5]
    a, b = [torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
            for path in (full, split)]
    for key in ("weights", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="after the loaded checkpoint"):
        run_tabular_training(split, **options, resume=True, stop_at_step=4)


def _train(root: Path, group: TrainingGroup, device: str):
    out = root / f"ranks_{group.size}"
    run_tabular_training(
        out / "tab", 2, device, group=group, cfg=_tiny_v4_config(),
        prior=PriorConfig(min_features=12, max_features=16, family_weights=(1, 0, 0, 0, 0, 0, 0, 0)),
        min_context_size=24, context_size=36, query_size=8, grad_accum_steps=3,
        eval_every=2, eval_studies=2, eval_context_size=32, eval_num_features=14, save_every=1,
    )
    # Frozen warmup followed by one temporal and one tabular episode on different ranks.
    train_multimodal_pfn(**_common_kwargs(
        out / "mm", root / "tab_init", root / "tiny_bert", group=group, device=device,
        steps=3, tabular_freeze_steps=1, multimodal_prob=0.5, temporal_lr=2e-5, tabular_lr=1e-5,
        multimodal_notes_only_prob=1.0, detach_head_on_notes_only=True, num_workers=int(group.size > 1),
        eval_every=3, eval_step_zero=True, tabular_eval_studies=2, tabular_eval_context=32,
        tabular_eval_features=14, eval_query_size=8,
    ))


def _worker(root: Path, device: str):
    with training_session(device) as group:
        assert group.size == 2
        # Only the second rank has a gradient. A globally unused parameter
        # must not receive a zero grad (AdamW would apply weight decay).
        param, unused = [torch.nn.Parameter(torch.ones(2, device=device)) for _ in range(2)]
        if group.rank == 1:
            (param.sum() * 3).backward()
        group.sum_gradients([param, unused], torch.device(device))
        assert unused.grad is None
        torch.testing.assert_close(param.grad, torch.full_like(param, 3))
        _train(root, group, device)


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
                    reason="CPU distributed backend unavailable")
def test_torchrun_matches_single_process(tmp_path):
    _tiny_setup(tmp_path)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _train(tmp_path, TrainingGroup(), "cpu")
    finally:
        torch.set_num_threads(threads)
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         "-m", "tests.test_pfn_distributed", str(tmp_path), "cpu"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        check=True, timeout=180,
    )
    for stage, keys in [("tab", ["weights"]), ("mm", ["tabular_weights", "temporal_weights"])]:
        runs = [tmp_path / f"ranks_{n}" / stage for n in (1, 2)]
        single, multi = [torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=False) for p in runs]
        assert multi["settings"]["world_size"] == 2
        assert single["step"] == multi["step"]
        for key in keys:
            torch.testing.assert_close(single[key], multi[key], atol=2e-6, rtol=1e-5)
        assert single["optimizer"]["state"].keys() == multi["optimizer"]["state"].keys()
        logs = [[json.loads(s) for s in (p / "metrics.jsonl").read_text().splitlines()] for p in runs]
        assert len(logs[0]) == len(logs[1]) == (2 if stage == "tab" else 5)
        if stage == "mm":
            assert any(row.get("n_head_detached_micros", 0) for row in logs[1])
        for expected, actual in zip(*logs):
            assert (expected.get("event"), expected["step"]) == (actual.get("event"), actual["step"])
            for key in ("loss", "mean_p", "mean_n_ctx", "mm_loss", "tab_loss", "valid_micros",
                        "mean_mm_n", "mean_tab_n", "n_head_detached_micros", "anchor_loss", "tabular_head_frozen", "tab_cate_rmse", "eval_cate_rmse"):
                if expected.get(key) is not None:
                    assert actual[key] == pytest.approx(expected[key], abs=1e-5)

    # A fresh single-process invocation can resume either distributed checkpoint.
    distributed = tmp_path / "ranks_2"
    run_tabular_training(distributed / "tab", 3, "cpu", resume=True, min_context_size=24,
                         context_size=36, query_size=8, grad_accum_steps=3, eval_every=0)
    result = train_multimodal_pfn(**_common_kwargs(
        distributed / "mm", tmp_path / "tab_init", tmp_path / "tiny_bert", resume=True, steps=4,
        tabular_freeze_steps=1, multimodal_prob=0.5, temporal_lr=2e-5, tabular_lr=1e-5,
        multimodal_notes_only_prob=1.0, detach_head_on_notes_only=True,
    ))
    assert result["step"] == 4
    for stage, step in [("tab", 3), ("mm", 4)]:
        saved = torch.load(distributed / stage / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert saved["step"] == step and saved["settings"]["world_size"] == 1


def test_round_launcher_uses_torchrun_for_training_only(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launcher = scripts / "train_programs_round.sh"
    launcher.write_bytes((Path(__file__).resolve().parents[1] / "scripts" / launcher.name).read_bytes())
    library = tmp_path / "library.json"
    library.write_text("{}")
    # Stand in for Python and let the launcher exercise its actual argument arrays.
    stub = tmp_path / "interpreter"
    stub.write_text("""#!/usr/bin/env bash
if [[ "$1" == "-" ]]; then exit 0; fi
echo "LAUNCH $*"
while [[ "$1" != --run-dir ]]; do shift || exit 1; done
touch "$2/checkpoint.pt"
""")
    stub.chmod(0o700)
    env = {"PATH": os.environ["PATH"], "PYTHON": str(stub), "ROUND": "01", "NPROC_PER_NODE": "2",
           "LIBRARY": str(library), "ALLOW_DIRTY": "1"}
    log = subprocess.check_output(["bash", str(launcher)], env=env, text=True)
    calls = [s for s in log.splitlines() if s.startswith("LAUNCH ")]
    assert len(calls) == 2
    prefix = "LAUNCH -m torch.distributed.run --standalone --nproc-per-node=2 -m "
    assert calls[0].startswith(prefix + "oci.tabular_pfn.cli train ") and "--num-workers 6 " in calls[0]
    assert calls[1].startswith(prefix + "oci.longitudinal.multimodal_pfn train ") and "--num-workers 2 " in calls[1]


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
