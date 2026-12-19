"""Learn to update both arm regressions from the factual moment equations.

There is no parameter tied to a particular vocabulary unit, input column
or treatment arm. The two shrinkage decisions per term are learned jointly
with a study-level intercept correction. A bounded step accounts for
correlations, including duplicates of the same underlying measurement.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .evidence import prepare


@dataclass(frozen=True)
class Architecture:
    steps: int = 5
    width: int = 48
    damping: float = 0.85
    refine: bool = False

    def __post_init__(self):
        if self.steps < 1 or self.width < 4 or not 0 < self.damping <= 1:
            raise ValueError("invalid update configuration")


def mul(g, b):
    return (g @ b.unsqueeze(-1)).squeeze(-1)


def dot(x, y):
    return (x * y).sum(-1)


def difference(x):
    return x[:, 1] - x[:, 0]


def symmetric(x):
    return x.sum(1)


def pooling(h, ok):
    h = h * ok[..., None]
    avg = h.sum(1) / ok.sum(1, keepdim=True).clamp_min(1)
    hi = h.amax(1)
    return torch.cat([avg, hi], dim=1)


def mlp(d, h, out):
    head = nn.Linear(h, out)
    nn.init.normal_(head.weight, std=0.008)
    nn.init.zeros_(head.bias)
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), head)


def asinh(x):
    return torch.asinh(x) / 2


def stats(c):
    n = c["n"]
    v = c["variance"].clamp_min(0.05)
    mu = c["mean"]
    g = c["gram"]
    diag = g.diagonal(dim1=-2, dim2=-1).clamp_min(0.07)
    delta = difference(mu)
    imbalance = delta / (diag / n.unsqueeze(-1)).sum(1).sqrt()
    tags, multiplicity = c["tags"].unbind(-1)
    valid = tags >= 0
    rhs = c["rhs"]
    se = (v / n).sum(1).sqrt()
    raw = difference(c["level"])
    z = raw / se
    gn = n.sum(1)
    # Symmetric study summaries. No identities, priors or task labels.
    global_features = torch.cat(
        [
            c["study"],
            torch.stack(
                [
                    (gn / 2000).log(),
                    difference(n).abs() / gn,
                    raw.abs(),
                    asinh(z.abs()),
                    (v.mean(1)).log(),
                    difference(v).abs(),
                    (valid.sum(1) / 100).clamp_min(0.01).log(),
                ],
                1,
            ),
        ],
        1,
    )
    group = nn.functional.one_hot(tags.long().clamp_min(0), 4).to(rhs.dtype)
    hetero = c["robust"] / (v[:, :, None] * diag)
    redundancy = (g.square() / diag.unsqueeze(-1) / diag.unsqueeze(-2)).sum(-1).mean(1)
    stable = torch.cat(
        [
            group,
            torch.stack(
                [
                    multiplicity.clamp_min(0) / 10,
                    c["fourth"].clamp_min(1.0).log() / 3,
                    asinh(imbalance.abs()),
                    delta.abs(),
                    difference(diag).abs(),
                    diag.amin(1),
                    hetero.mean(1).log1p(),
                    difference(hetero).abs().log1p(),
                    redundancy.log1p(),
                    asinh(imbalance * z[:, None]) * rhs.mean(1).sign(),
                ],
                2,
            ),
            global_features[:, None].expand(-1, tags.size(1), -1),
        ],
        2,
    )
    return n, v, diag, g, rhs, valid, mu, imbalance, stable, global_features, raw, multiplicity


DEFAULT = Architecture()


class Learner(nn.Module):
    def __init__(self, config=DEFAULT):
        super().__init__()
        self.config = config
        w = config.width
        self.encode = nn.Sequential(nn.Linear(29 + 18, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.gates = mlp(3 * w, w, 2)
        self.offset = mlp(2 * w + 15 + 8, w, 1)

    def forward(self, c):
        n, v, d, g, u, ok, mu, imb, stable, global_features, raw, logm = stats(c)
        b = torch.zeros_like(u)
        gb = torch.zeros_like(u)
        threshold = (2 * logm.clamp_min(0) + 2).sqrt()
        for turn in range(self.config.steps):
            residual = u - gb
            partial = residual + d * b
            observed = partial / d
            noise = (v - dot(b, u + residual)).clamp_min(0.04)
            precision = n[:, :, None] * d / noise[:, :, None]
            total = symmetric(precision)
            share = precision / total[:, None]
            # Diagonal leave-one-coordinate-out estimates. Recompute from
            # the residual after every simultaneous update.
            m = symmetric(observed * share)
            h = difference(observed)
            zm = m * total.sqrt()
            zd = h / (1 / precision).sum(1).sqrt()
            z = observed * precision.sqrt()
            oldm = symmetric(b * share) * total.sqrt()
            oldd = difference(b) / (1 / precision).sum(1).sqrt()
            falloff = (gb - d * b) / (d * noise[:, :, None] / n[:, :, None]).sqrt()
            t = turn / max(self.config.steps - 1, 1)
            feats = torch.stack(
                [
                    asinh(zm.abs()),
                    asinh(zd.abs()),
                    asinh(z.abs().amax(1)),
                    asinh(z.abs().amin(1)),
                    asinh(z[:, 0] * z[:, 1]),
                    asinh(zm * zd * difference(share)),
                    asinh(zd * imb),
                    asinh(zm * imb * raw[:, None]),
                    asinh(oldm.abs()),
                    asinh(oldd.abs()),
                    asinh(zm * oldm),
                    asinh(zd * oldd),
                    asinh(falloff.abs().amax(1)),
                    asinh(difference(falloff).abs()),
                    (zm.abs() - threshold).clamp(-6, 6) / 3,
                    (zd.abs() - threshold).clamp(-6, 6) / 3,
                    noise.mean(1, keepdim=True).expand_as(h),
                    torch.full_like(h, t),
                ],
                2,
            )
            tokens = self.encode(torch.cat([stable, feats], 2))
            pool = pooling(tokens, ok)
            bias = self.gates(torch.cat([tokens, pool[:, None].expand(-1, h.size(1), -1)], 2))
            # Smooth initialization at the scale expected of a top null
            # statistic. The learned offsets can move either threshold.
            shared, distinct = bias.unbind(2)
            gm = torch.sigmoid(shared + 1.45 * (zm.abs() - threshold).clamp(-6, 5))
            gd = torch.sigmoid(distinct + 1.45 * (zd.abs() - threshold - 0.45).clamp(-6, 5))
            angle = torch.stack([-share[:, 1], share[:, 0]], 1)
            target = (gm * m)[:, None] + angle * (gd * h)[:, None]
            update = target * ok[:, None] - b
            move = mul(g, update)
            # With fixed gates use the diagonal energy as a reference and
            # shorten the step if the joint prediction moves too much.
            joint = dot(update, move).sum(1)
            diagonal = dot(update.square(), d).sum(1)
            rate = ((diagonal + 1.0e-6) / (joint.clamp_min(0) + 1.0e-6)).clamp_max(1.0)
            step = self.config.damping * rate[:, None, None]
            b = b + step * update
            gb = gb + step * move

        return self.finish(c, b, gb, n, v, g, u, mu, raw, pool, global_features)

    def finish(self, c, b, gb, n, v, g, u, mu, raw, pool, global_features):
        # Context variables are centered on the mixture of the two arms.
        # Correct each arm mean for its observed covariate composition.
        level = c["level"] - dot(b, mu)
        contrast = difference(level)
        noise = (v - dot(b, 2 * u - gb)).clamp_min(0.04)
        uncertainty = noise / n
        zscore = contrast / uncertainty.sum(1).sqrt()
        disp = difference(b)
        avg = (g[:, 0] + g[:, 1]) * 0.5
        spread = dot(disp, mul(avg, disp)).clamp_min(0)
        inputs = torch.stack(
            [
                contrast.abs(),
                asinh(zscore.abs()),
                contrast * raw,
                (raw - contrast).abs(),
                asinh((raw - contrast).abs() / uncertainty.sum(1).sqrt()),
                spread,
                noise.mean(1),
                noise.amin(1),
            ],
            1,
        )
        offset = self.offset(torch.cat([global_features, inputs, pool], 1)).squeeze(1)
        keep = torch.sigmoid(offset + (0.65 * zscore.abs() - 0.35).clamp_max(4.0))
        shifts = torch.stack([uncertainty[:, 0], -uncertainty[:, 1]], 1) / uncertainty.sum(
            1, keepdim=True
        )
        return level + shifts * ((1 - keep) * contrast)[:, None], b

    @torch.no_grad()
    def respond(self, evidence):
        c = {k: v[None] for k, v in evidence.context.items()}
        level, b = self(c)
        return evidence.apply(level[0], b[0])

    @torch.no_grad()
    def predict(self, study):
        device = next(self.parameters()).device
        obs = prepare(study, device=device, refine=self.config.refine)
        y = self.respond(obs)
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite response")
        return y.cpu().double().numpy()

    def save(self, path, *, source):
        state = {
            "architecture": asdict(self.config),
            "source": source,
            "weights": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        file = Path(path)
        tmp = file.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(file)


def load(path, *, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        if data["architecture"].get("paired_mixture"):
            from . import mixture

            net = mixture.Paired(mixture.Architecture(**data["architecture"]))
        elif data["architecture"].get("joint_system"):
            from . import coupling

            net = coupling.Joint(coupling.Architecture(**data["architecture"]))
        elif "components" in data["architecture"]:
            from . import posterior

            net = posterior.Components(posterior.Architecture(**data["architecture"]))
        else:
            net = Learner(Architecture(**data["architecture"]))
        net.load_state_dict(data["weights"])
    return net.eval().to(device)
