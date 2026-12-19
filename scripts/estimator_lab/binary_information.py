"""Information diagnostics for binary simulations only.

Deliberately outside the prediction package. All quantities here use the
synthetic answers, after predictions are frozen. No model is returned.
"""

from dataclasses import dataclass

import numpy as np


def check(p, propensity):
    p = np.asarray(p, dtype=np.float64)
    e = np.broadcast_to(np.asarray(propensity, dtype=np.float64), (len(p),))
    if (
        p.shape != (len(e), 2)
        or not len(e)
        or not ((p > 0) & (p < 1)).all()
        or not ((e > 0) & (e < 1)).all()
    ):
        raise ValueError("expected interior probabilities")
    return p, e


def loss(p, weights, q):
    # Bernoulli KL, allowing tiny round-off in nearly identical arguments.
    return float(
        (
            weights
            * (p * np.log1p((p - q) / q) + (1 - p) * np.log1p((q - p) / (1 - q)))
        ).sum()
    )


def distance(p, propensity):
    """Expected log likelihood ratio to the closest common risk difference.

    The reduced model may freely change each baseline. Newton increments
    satisfy dq1_i = dq0_i + dc. Eliminate dq0_i before solving for dc.
    The reduced law is only a comparator for quantifying separation.
    """
    p, e = check(p, propensity)
    w = np.column_stack((1 - e, e))
    q = np.repeat((p * w).sum(1, keepdims=True), 2, axis=1)
    current = loss(p, w, q)
    for _ in range(100):
        g = w * (q - p) / (q * (1 - q))
        h = w * (p / q**2 + (1 - p) / (1 - q) ** 2)
        s = h.sum(1)
        dc = (
            -((g[:, 1] * h[:, 0] - g[:, 0] * h[:, 1]) / s).sum()
            / ((h[:, 0] * h[:, 1]) / s).sum()
        )
        d0 = -(g.sum(1) + h[:, 1] * dc) / s
        d = np.column_stack((d0, d0 + dc))
        if np.max(np.abs(d)) < 5e-13:
            if current < -1e-10 or np.ptp(q[:, 1] - q[:, 0]) > 1e-10:
                raise ArithmeticError("invalid distance")
            return max(0.0, current), float(np.mean(q[:, 1] - q[:, 0]))
        step = 1.0
        descent = (g * d).sum()
        for _ in range(52):
            new = q + step * d
            if new.min() > 0 and new.max() < 1:
                value = loss(p, w, new)
                if value <= current + 1e-4 * step * descent + 1e-14 * len(p):
                    q = new
                    current = value
                    break
            step *= 0.5
        else:
            raise ArithmeticError("could not advance to minimum")
    raise ArithmeticError("distance did not converge")


def local(p, propensity):
    p, e = check(p, propensity)
    v = p * (1 - p)
    info = 1.0 / (v[:, 0] / (1 - e) + v[:, 1] / e)
    t = p[:, 1] - p[:, 0]
    return info, t - np.average(t, weights=info)


def center(x, w):
    return x - np.average(x, weights=w, axis=0)


def cosine(z, y, w):
    a = center(z, w)
    b = center(y, w)
    return float((w * a) @ b / np.sqrt(max((w * a) @ a * ((w * b) @ b), 1e-30)))


@dataclass(frozen=True)
class Angle:
    transform: str
    indices: tuple
    normalized: float
    sign: float

    def apply(self, arrays):
        return self.sign * np.prod(arrays[self.transform][:, self.indices], axis=1)


def scan(arrays, n, weight, signals, *, device="cpu", batch=512, dtype="float32"):
    """Largest absolute score in each order for several diagnostic directions.

    For a product z, use sum_i I_i z_i signal_i/sqrt(sum_i I_i (z_i-zbar)^2).
    One such direction is the centered risk difference. Also scan Gaussian
    noise with variance 1/I under the same dictionary and centering.
    """
    from itertools import combinations

    import torch

    if (
        not arrays
        or n < 3
        or weight.shape != (n,)
        or signals.ndim != 2
        or signals.shape[0] != n
        or np.min(weight) <= 0
    ):
        raise ValueError("unexpected design")
    if (
        dtype not in ("float32", "float64")
        or batch < 1
        or not np.isfinite(signals).all()
        or not np.isfinite(weight).all()
    ):
        raise ValueError("invalid precision or batch size")
    kw = {"device": device, "dtype": getattr(torch, dtype)}
    target = torch.as_tensor(center(signals, weight) * weight[:, None], **kw)
    w = torch.as_tensor(weight, **kw)[:, None]
    total = w.sum()
    winners = {}
    for tag, design in arrays.items():
        if (
            design.ndim != 2
            or len(design) < n
            or design.shape[1] < 3
            or not np.isfinite(design).all()
        ):
            raise ValueError("invalid input features")
        x = torch.as_tensor(np.ascontiguousarray(design[:n]), **kw)
        p = x.shape[1]
        ix = torch.arange(p, device=device)
        # Concatenation makes a single contraction for moments and numerators.
        mat = torch.cat([x * w, *(x * t[:, None] for t in target.T)], dim=1)
        second = x.square() * w
        for degree in (1, 2, 3):
            prefixes = list(combinations(range(p - 1), degree - 1))
            left = torch.as_tensor(prefixes, device=device, dtype=torch.long).reshape(
                len(prefixes), degree - 1
            )
            maxima = []
            for group in left.split(batch):
                if degree == 1:
                    a = x.new_ones((1, n))
                    valid = ix[None] >= 0
                else:
                    a = x.T.index_select(0, group[:, 0])
                    if degree == 3:
                        a = a * x.T.index_select(0, group[:, 1])
                    valid = group[:, -1, None] < ix[None]
                b = (a @ mat).reshape(len(group), -1, p)
                ss = (a.square() @ second) - b[:, 0].square() / total
                acceptable = valid & (ss > 0.025 * total)
                scores = (b[:, 1:] * ss.clamp_min(1e-20).rsqrt()[:, None]).masked_fill(
                    ~acceptable[:, None], 0
                )
                scores = scores.transpose(0, 1).flatten(1)
                valid_flat = acceptable.flatten()[None]
                ind = (
                    scores.abs()
                    .masked_fill(~valid_flat, -torch.inf)
                    .argmax(1, keepdim=True)
                )
                result = scores.gather(1, ind)
                ind = ind.masked_fill(~valid_flat.any(), -1)
                maxima.append(torch.cat((result.double(), ind.double()), dim=1))
            matmax = torch.stack(maxima).double().cpu().numpy()
            ranks = np.where(matmax[:, :, 1] >= 0, np.abs(matmax[:, :, 0]), -1.0)
            for j, best in enumerate(ranks.argmax(axis=0)):
                raw, slot = matmax[best, j]
                if slot < 0:
                    continue
                a, k = divmod(int(slot), p)
                choice = prefixes[best * batch + a] + (k,)
                key = (degree, j)
                if abs(raw) > winners.get(key, Angle("", (), -1.0, 1.0)).normalized:
                    winners[key] = Angle(
                        tag, choice, abs(float(raw)), 1.0 if raw >= 0 else -1.0
                    )
    return winners
