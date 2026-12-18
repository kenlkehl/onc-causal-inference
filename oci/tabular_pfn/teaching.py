"""Online, constrained score-function learning of the tabular study distribution.

Each window aggregates actions from several optimizer steps. The local
reward measures progress on a fixed panel across those steps. Momentum and
interactions between studies limit the attribution to individual actions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from causal_programs.unified import UnifiedPrior

from . import policy_feedback

DEFAULT_CONFIG = "benchmarks/prior_rounds/outer_policy.json"
CATEGORICAL = ("effects", "binary_scales", "rmst_patterns", "censoring")
BERNOULLI = ("needle_probability", "missing_probability", "randomized_probability")


@dataclass(frozen=True)
class TeachingConfig:
    round_steps: int
    probe_every: int
    context: int
    queries: int
    max_width: int
    panel_blocks: int
    hard_fraction: float
    seed: int
    learning_rate: float
    kl_limit: float
    anchor_fraction: float
    min_visits: int
    min_signal: float
    replay_probability: float = 0.2

    def __post_init__(self):
        for name in (
            "round_steps",
            "probe_every",
            "context",
            "queries",
            "max_width",
            "panel_blocks",
            "min_visits",
            "seed",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"invalid {name}")
        if (
            self.context < 8
            or self.queries < 8
            or self.max_width < 2
            or self.panel_blocks % 8
        ):
            raise ValueError(
                "need >=8 context patients and queries, max_width >=2 and panel_blocks a multiple of eight"
            )
        if (
            self.round_steps % self.probe_every
            or self.round_steps // self.probe_every < 2
        ):
            raise ValueError(
                "round_steps must cover at least two complete probe intervals"
            )
        for name in (
            "hard_fraction",
            "learning_rate",
            "kl_limit",
            "anchor_fraction",
            "min_signal",
            "replay_probability",
        ):
            v = getattr(self, name)
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError(f"invalid {name}")
        if (
            not 0 < self.anchor_fraction <= 1
            or self.hard_fraction > 1
            or self.replay_probability >= 1
            or not self.kl_limit
            or not self.learning_rate
        ):
            raise ValueError("invalid mixture fraction, learning rate or KL limit")

    @classmethod
    def load(cls, path):
        from .program_prior import resolve_library_path

        return cls(**json.loads(resolve_library_path(path).read_text()))


def _bytes(raw):
    return (json.dumps(raw, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _atomic(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(_bytes(raw))
    os.replace(tmp, path)


def probabilities(raw):
    result = {key: dict(raw[key]) for key in CATEGORICAL}
    for key in BERNOULLI:
        p = raw[key]
        result[key] = {"off": 1.0 - p, "on": p}
    return result


def choices(meta):
    """Only genuine random decisions. Never use the *realized* effect to score a draw."""
    selected = {
        "effects": meta["requested_structure"],
        "missing_probability": "on" if meta["missingness"] != "complete" else "off",
        "randomized_probability": "on" if meta["randomized_draw"] else "off",
    }
    if meta["needle_eligible"]:
        selected["needle_probability"] = "on" if meta["needle"] else "off"
    if meta["outcome_type"] == "binary":
        selected["binary_scales"] = meta["treatment_scale"]
    if meta["outcome_type"] == "rmst":
        selected["rmst_patterns"] = meta["rmst"]["pattern"]
        selected["censoring"] = meta["rmst"]["censoring"]
    return selected


def reward(before, after, hard_fraction):
    """Bounded adversary over cases *within* an endpoint. Freeze weights before the update."""
    difficulty = np.asarray(before, float)
    total = difficulty.sum(axis=1, keepdims=True)
    uniform = np.full_like(difficulty, 1.0 / before.shape[1])
    hard = np.divide(difficulty, total, out=uniform.copy(), where=total > 0)
    weights = (1.0 - hard_fraction) * uniform + hard_fraction * hard
    # Normalize absolute progress once per endpoint, never by a nearly
    # zero case loss. The caller supplies errors in common skill units.
    change = np.tanh((difficulty - after) / (1.0 + difficulty.mean(1, keepdims=True)))
    return (weights * change).sum(axis=1), weights


def panel_reward(before, after, hard_fraction, endpoints=None):
    """Keep equal budgets for endpoints and skills. Adapt only within each skill."""
    cases = policy_feedback.CASES
    varying = np.array([law in ("varying", "reversal") for law, _ in cases])
    if not np.array_equal(before["true_variance"], after["true_variance"]):
        raise ValueError("feedback targets changed during update")
    if not np.all((before["true_variance"] > 1e-8) == varying):
        raise ValueError("feedback cases do not match their intended effect variation")
    objectives = {
        "baseline": ("baseline_mse", slice(None)),
        "propensity": ("propensity_mse", slice(None)),
        "heterogeneity": ("centered_cate_mse", varying),
        "false_heterogeneity": ("predicted_variance", ~varying),
        "mean_effect": ("mean_effect_mse", slice(None)),
    }
    gains, weights = {}, {}
    for name, (metric, subset) in objectives.items():
        # The true varying-effect variance sets one scale for both halves
        # of the heterogeneity objective. No extra credit for approaching zero.
        scale = before["true_variance"][:, varying].mean(axis=1, keepdims=True)
        if name in ("baseline", "propensity"):
            scale = 0.25
            if name == "baseline" and endpoints is not None:
                scale = np.array(
                    [1.0 if e == "continuous" else 0.25 for e in endpoints]
                )[:, None]
        gain, weight = reward(
            before[metric][:, subset] / scale,
            after[metric][:, subset] / scale,
            hard_fraction,
        )
        gains[name] = gain
        full = np.zeros_like(before[metric])
        full[:, subset] = weight
        weights[name] = full
    return gains, weights


def _kl(new, old):
    mask = new > 0
    return float((new[mask] * np.log(new[mask] / old[mask])).sum())


def improve(raw, anchor, observations, config):
    """Window-level REINFORCE with a leave-one-out baseline and a KL budget.

    The score for a categorical batch is count minus expected count.
    Keep zero-probability categories off. Shrink noisy gradients and
    backtrack until both the joint KL budget and anchor floors hold.
    """
    current, initial = probabilities(raw), probabilities(anchor)
    sizes = np.array(
        [
            policy_feedback.panel_context(config, o["block"]) if "block" in o else 0
            for o in observations
        ]
    )
    peers = sizes[:, None] == sizes[None, :]
    np.fill_diagonal(peers, False)
    # For tiny pilot rounds without a matching peer, fall back to the other windows.
    peers[~peers.any(axis=1)] = True
    np.fill_diagonal(peers, False)
    report = {}
    moves = {}
    for key, probs in current.items():
        p = np.array(list(probs.values()))
        counts = np.asarray(
            [[o["counts"][key][name] for name in probs] for o in observations], float
        )
        scores = counts - counts.sum(1, keepdims=True) * p
        if "endpoint_counts" in observations[0]:
            # Compare windows within this round and credit the outcome that
            # generated each action. Leave the current window out of its baseline.
            samples = np.zeros_like(scores)
            for endpoint in observations[0]["endpoint_counts"]:
                c = np.array(
                    [
                        [o["endpoint_counts"][endpoint][key][name] for name in probs]
                        for o in observations
                    ],
                    float,
                )
                values = np.array(
                    [o["endpoint_rewards"][endpoint] for o in observations]
                )
                baseline = (peers @ values) / peers.sum(axis=1)
                samples += (c - c.sum(1, keepdims=True) * p) * (values - baseline)[
                    :, None
                ]
        else:
            samples = scores * np.array([o["advantage"] for o in observations])[:, None]
        gradient = samples.mean(0)
        error = samples.std(0, ddof=1) / math.sqrt(len(samples))
        # On the active simplex, diag(p) - p p' maps the natural
        # direction g/p to g when the score sums to zero. Shrink the whole
        # axis together so differences between categories are preserved.
        active = p > 0
        inv = np.divide(1.0, p, out=np.zeros_like(p), where=active)
        magnitude = math.sqrt(float((gradient**2) @ inv))
        noise = math.sqrt(float((error**2) @ inv))
        ratio = magnitude / max(noise, 1e-12)
        direction = gradient * inv
        direction *= np.clip(ratio - config.min_signal, 0.0, 2.0) / max(
            magnitude, 1e-12
        )
        visits = counts.sum(0)
        if (visits[active] < config.min_visits).any():
            direction[:] = 0.0
        moves[key] = direction
        report[key] = {
            "labels": list(probs),
            "counts": visits.astype(int).tolist(),
            "gradient": gradient.tolist(),
            "step_standard_error": error.tolist(),
            "axis_signal_to_noise": ratio,
            "direction": direction.tolist(),
        }
    for attempt in range(32):
        eta = config.learning_rate * 0.5**attempt
        proposal = dict(raw)
        kl = 0.0
        for key, probs in current.items():
            p = np.array(list(probs.values()))
            base = np.array([initial[key][label] for label in probs])
            change = eta * moves[key]
            if np.ptp(change) == 0:
                continue
            # Reserve at least the anchor fraction of each initial probability.
            # Project the free mass so a category on its floor can recover.
            scaled = np.zeros_like(p)
            active = p > 0
            scaled[active] = p[active] * np.exp(change[active] - change[active].max())
            floor = config.anchor_fraction * base
            free = np.maximum(scaled / scaled.sum() - floor, 0.0)
            q = floor + (1.0 - config.anchor_fraction) * free / max(free.sum(), 1e-15)
            kl += _kl(q, p)
            proposal[key] = (
                dict(zip(probs, q.tolist())) if key in CATEGORICAL else float(q[1])
            )
        if kl <= config.kl_limit:
            return proposal, {"kl": kl, "step_size": eta, "axes": report}
    return dict(raw), {"kl": 0.0, "step_size": 0.0, "axes": report}


def policy_payload(raw):
    return UnifiedPrior.parse(
        raw, Path("<checkpoint>"), hashlib.sha256(_bytes(raw)).hexdigest()
    )


class Teacher:
    def __init__(self, config, library, prior, group, device, run_dir, saved=None):
        if (
            not isinstance(library, UnifiedPrior)
            or "needle_probability" not in library.raw
        ):
            raise ValueError(
                "outer loop requires a unified prior with needle_probability"
            )
        self.config = config
        self.group, self.device, self.directory = (
            group,
            device,
            Path(run_dir) / "teaching",
        )
        self.anchor = library.raw
        self.original = policy_payload(self.anchor)
        self.endpoints = [
            key
            for key, prob in (
                (
                    "binary",
                    1 - prior.continuous_outcome_prob - prior.survival_outcome_prob,
                ),
                ("continuous", prior.continuous_outcome_prob),
                ("rmst", prior.survival_outcome_prob),
            )
            if prob > 1e-10
        ]
        identity = {
            "config": asdict(config),
            "initial_sha256": library.sha256,
            "code_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path(policy_feedback.__file__))
            },
        }
        if saved is None:
            self.state = {
                **identity,
                "current": library.raw,
                "rounds": 0,
                "observations": [],
                "window": None,
            }
        else:
            if any(saved.get(k) != v for k, v in identity.items()):
                raise ValueError(
                    "outer-loop policy settings or code changed since checkpoint"
                )
            self.state = saved
        self._refresh()
        if saved is not None:
            self.export_trained_prior()

    def sample(self, seed):
        # Keep exact joint coverage of the initial mix. This independent coin
        # is keyed to the episode so sharding and prefetch cannot affect it.
        replay = (
            np.random.default_rng([int(seed), 0x5245504C]).random()
            < self.config.replay_probability
        )
        return (self.original if replay else self.prior, bool(replay))

    def export_trained_prior(self):
        if self.group.primary and "last_used" in self.state:
            _atomic(self.directory / "trained_prior.json", self.state["last_used"])

    def _refresh(self):
        self.prior = policy_payload(self.state["current"])
        self.probs = probabilities(self.prior.raw)
        if self.group.primary:
            _atomic(self.directory / "current.json", self.prior.raw)

    def probing(self, step):
        return step % self.config.probe_every == 0

    def boundary(self, step):
        return step % self.config.round_steps == 0

    def losses(self, model, step):
        return policy_feedback.feedback_losses(
            model, self.config, step, self.endpoints, self.device, self.group
        )

    def before(self, model, step, episodes):
        # A checkpoint inside a window carries its frozen panel and all prior actions.
        if (step - 1) % self.config.probe_every == 0:
            self.state["window"] = {
                "start": step,
                "before": {k: v.tolist() for k, v in self.losses(model, step).items()},
                "actions": {
                    e: {axis: dict.fromkeys(p, 0) for axis, p in self.probs.items()}
                    for e in self.endpoints
                },
            }
        window = self.state["window"]
        if not window or step - window["start"] >= self.config.probe_every:
            raise ValueError("missing teacher window on resume")
        counts = {
            (e, axis, name): 0
            for e in self.endpoints
            for axis, p in self.probs.items()
            for name in p
        }
        for ep in episodes:
            if ep["meta"]["anchor_replay"]:
                continue
            for key, label in choices(ep["meta"]).items():
                counts[ep["meta"]["outcome_type"], key, label] += 1
        totals = self.group.metrics(self.device, counts, {})
        for (e, axis, name), n in totals.items():
            window["actions"][e][axis][name] += n
        if not self.probing(step):
            return None
        return window

    def after(self, model, step, probe):
        before = {k: np.asarray(v) for k, v in probe["before"].items()}
        batch = {
            k: {name: sum(d[k][name] for d in probe["actions"].values()) for name in p}
            for k, p in self.probs.items()
        }
        after = self.losses(model, step)
        components, weights = panel_reward(
            before, after, self.config.hard_fraction, self.endpoints
        )
        gains = np.mean(list(components.values()), axis=0)
        value = float(gains.mean())
        self.state["window"] = None
        self.state["observations"].append(
            {
                "step": step,
                "counts": batch,
                "reward": value,
                "window_start": probe["start"],
                "endpoint_counts": probe["actions"],
                "endpoint_rewards": dict(zip(self.endpoints, gains.tolist())),
                "block": policy_feedback.panel_block(self.config, step),
                "before": {k: v.tolist() for k, v in before.items()},
                "after": {k: v.tolist() for k, v in after.items()},
                "weights": {k: v.tolist() for k, v in weights.items()},
                "component_rewards": {k: v.tolist() for k, v in components.items()},
            }
        )
        metrics = {
            "teacher_reward": value,
            **{f"teacher_{k}_reward": float(v) for k, v in zip(self.endpoints, gains)},
            **{
                f"teacher_{name}_reward": float(v.mean())
                for name, v in components.items()
            },
        }
        varying = before["true_variance"] > 1e-8
        for i, endpoint in enumerate(self.endpoints):
            prefix = f"teacher/{endpoint}/"
            metrics.update(
                {
                    prefix + name + "_reward": float(v[i])
                    for name, v in components.items()
                }
            )
            for k in (
                "baseline_mse",
                "propensity_mse",
                "mean_effect_mse",
                "cate_mse",
                "constant_mse",
                "arm_mse",
            ):
                metrics[prefix + k] = float(after[k][i].mean())
            metrics[prefix + "heterogeneity_mse"] = float(
                after["centered_cate_mse"][i, varying[i]].mean()
            )
            metrics[prefix + "false_heterogeneity_mse"] = float(
                after["predicted_variance"][i, ~varying[i]].mean()
            )
            for padded, label in ((False, "narrow"), (True, "padded")):
                mask = np.array([pad == padded for _, pad in policy_feedback.CASES])
                metrics[prefix + label + "_gain_vs_constant"] = float(
                    after["gain_vs_constant"][i, mask].mean()
                )
        if self.boundary(step):
            current = self.prior.raw
            updated, report = improve(
                current, self.anchor, self.state["observations"], self.config
            )
            index = self.state["rounds"] + 1
            updated["round"] = self.anchor["round"] + index
            updated["name"] = f"{self.anchor['name']}_update_{index:03d}"
            next_prior = policy_payload(updated)
            metrics["teacher_kl"] = report["kl"]
            if self.group.primary:
                _atomic(
                    self.directory / f"update_{index:03d}.json",
                    {
                        "round": index,
                        "step": step,
                        "endpoints": self.endpoints,
                        "cases": policy_feedback.CASES,
                        "prior": current,
                        "next": updated,
                        "config": asdict(self.config),
                        "initial_sha256": self.state["initial_sha256"],
                        "code_sha256": self.state["code_sha256"],
                        "observations": self.state["observations"],
                        **report,
                    },
                )
                _atomic(self.directory / f"prior_{index:03d}.json", next_prior.raw)
                self.group.log(
                    f"[teacher {index}] {len(self.state['observations'])} probes, KL={report['kl']:.6f}"
                )
            self.state.update(current=updated, rounds=index, observations=[])
            self._refresh()
        return metrics
