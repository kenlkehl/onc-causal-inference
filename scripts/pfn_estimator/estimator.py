"""Opt-in research readout and interaction selector for the matched comparison."""

import torch

from oci.tabular_pfn.model import SparseTabularCausalPFN

from .bayes import bayes_gate


def tilt_to_mean(logits, values, target):
    """Project the completed arm distributions to the prescribed means.

    The solution minimizes KL(p || softmax(logits)) subject to E_p[V]=target.
    Differentiate the moment equation implicitly. A detached bisection avoids
    tracing dozens of nonlinear operations. Targets are strictly interior.
    """
    # Subtracting a per-row constant leaves the solution unchanged. At
    # either endpoint bound, the endpoint's contribution dominates the
    # total opposite-signed mass in the moment residual.
    with torch.no_grad():
        diff = values - target.unsqueeze(-1)
        span = (values[:, -1] - values[:, 0]) * values.shape[-1]
        peak = logits.amax(-1)
        l = target - values[:, 0]
        r = values[:, -1] - target
        lo = -(peak - logits[..., 0] + (span / l).log() + 1.0) / l
        hi = (peak - logits[..., -1] + (span / r).log() + 1.0) / r
        for _ in range(38):
            mid = 0.5 * (lo + hi)
            probs = (logits + mid.unsqueeze(-1) * diff).softmax(-1)
            smaller = (probs * diff).sum(-1) < 0
            lo, hi = torch.where(smaller, mid, lo), torch.where(smaller, hi, mid)
        tilt = 0.5 * (lo + hi)
    if torch.is_grad_enabled():
        prob = (logits + tilt.unsqueeze(-1) * diff).softmax(-1)
        mean = (prob * values).sum(-1)
        derivative = (prob * (values - mean.unsqueeze(-1)).square()).sum(-1).detach()
        correction = target - mean
        tilt = tilt + (correction - correction.detach()) / derivative.clamp_min(1e-12)
    return logits + tilt.unsqueeze(-1) * diff


def split_labels(values, target):
    """Barycentric interpolation, exact expectation within the arm support."""
    levels = values.contiguous()
    x = target.clamp(levels[:, 0], levels[:, -1]).T.contiguous()
    j = torch.searchsorted(levels, x).clamp(1, levels.shape[1] - 1)
    left = levels.gather(1, j - 1)
    right = levels.gather(1, j)
    frac = ((x - left) / (right - left).clamp_min(1e-10)).clamp(0, 1)
    out = target.new_zeros((*target.shape, values.shape[-1]))
    out.scatter_(-1, (j - 1).T.unsqueeze(-1), (1.0 - frac).T.unsqueeze(-1))
    out.scatter_(-1, j.T.unsqueeze(-1), frac.T.unsqueeze(-1))
    return out


class Estimator(SparseTabularCausalPFN):
    use_head = False
    use_bayes = False

    def condition(self, *args, **kwargs):
        self.pair_diagnostics = {}
        return super().condition(*args, **kwargs)

    def _context_pair_multiplier(
        self, inputs, x, mask, treatment, t_res, y_res, pairs, a, b
    ):
        if not self.use_bayes:
            return super()._context_pair_multiplier(
                inputs, x, mask, treatment, t_res, y_res, pairs, a, b
            )
        minimum_penalty = self.log_lam_tau.detach().exp().min().clamp(0.05, 5e5)
        gate, probs, ok = bayes_gate(
            x, mask, treatment, t_res, y_res, pairs, a, b, minimum_penalty
        )
        p = probs[:, 2:].sum(-1) * ok
        self.pair_diagnostics = {
            "tested": len(p),
            "usable": int(ok.sum()),
            "max": float(p.max()),
            "sum": float(p.sum()),
            "majority": int((p > 0.5).sum()),
            "max_prognostic": float((probs[:, 1] * ok).max()),
        }
        return gate

    def levels(self, scale):
        # Keep the familiar interior levels and repurpose the two end bins.
        # Work in centered SD units for continuous outcomes so large native
        # levels do not reduce precision of the arm contrast.
        if scale.outcome_type == "continuous":
            grid = self.centers.float().expand(2, -1).clone()
            grid[:, 0], grid[:, -1] = -12.0, 12.0
        elif scale.outcome_type in ("binary", "rmst"):
            grid = scale.bin_values(self.centers).float().clone()
            grid[:, 0], grid[:, -1] = 0.0, 1.0
        else:
            raise ValueError("this comparison uses binary, continuous or RMST")
        return grid

    @staticmethod
    def desired(scale, center):
        if scale.outcome_type == "continuous":
            return center
        if scale.outcome_type == "rmst" and scale.rmst_full_support:
            left, right = scale._rmst_tail_factors()
            center = (
                center.clamp(-4, 4)
                + (center + 4).clamp_max(0) * left
                + (center - 4).clamp_min(0) * right
            )
        return (scale.rate.logit() + center).sigmoid()

    def _final_arm_logits(self, logits, scale, base_delta, delta_shift):
        if not self.use_head:
            return logits
        values = self.levels(scale)
        point = self.desired(scale, base_delta + delta_shift)
        target = point.clamp(values[:, 0] + 1e-5, values[:, -1] - 1e-5)
        tilted = tilt_to_mean(logits, values, target)
        with torch.no_grad():
            discrepancy = ((tilted.softmax(-1) * values).sum(-1) - target).abs()
            self.mean_diagnostics = {
                "max_error": float(discrepancy.max()),
                "clamped": int((target != point).sum()),
                "arms": target.numel(),
            }
        return tilted

    def _arm_targets(self, oracle, scale):
        if not self.use_head:
            return super()._arm_targets(oracle, scale)
        x = (
            scale.to_grid_offsets(oracle)
            if scale.outcome_type == "continuous"
            else oracle
        )
        levels = self.levels(scale)
        self.mean_diagnostics["outside"] = int(
            ((x < levels[:, 0]) | (x > levels[:, -1])).sum()
        )
        return split_labels(levels, x)

    def risk_stats(self, logits, scale):
        if not self.use_head:
            return super().risk_stats(logits, scale)
        prob = logits.float().softmax(-1)
        values = self.levels(scale)
        mean = (prob * values).sum(-1)
        var = (prob * (values - mean.unsqueeze(-1)).square()).sum(-1)
        if scale.outcome_type == "continuous":
            return scale.center + scale.grid_scale * mean, scale.grid_scale * var.sqrt()
        return mean, var.sqrt()
