"""Search for covariates to balance using pretreatment data and treatment alone.

No patient outcomes are used to choose the measurement groups, cell edges,
or balancing weights. Predictions here are population arm means.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammaln
from scipy.stats import rankdata

LEVELS = 4
STRENGTH = 8.0
TOP = 6


@dataclass(frozen=True)
class Attributes:
    cells: np.ndarray
    ranks: np.ndarray
    missing: np.ndarray


def encode(x):
    """Group by within-population midrank, reserving a level for missing values."""
    x = np.asarray(x, float)
    if x.ndim != 2 or min(x.shape) == 0 or np.isinf(x).any():
        raise ValueError("need pretreatment data")
    present = np.isfinite(x)
    sizes = present.sum(0, keepdims=True)
    within = (rankdata(x, axis=0, nan_policy="omit") - 0.5) / np.maximum(1, sizes)
    coded = np.floor((LEVELS - (sizes < len(x))) * within)
    return Attributes(
        np.where(present, coded, LEVELS - 1).astype(np.int64),
        np.where(present, within, 0.5),
        ~present,
    )


def allocation(a, n):
    a = np.asarray(a, dtype=float)
    if a.shape != (n,) or not np.array_equal(np.unique(a), [0.0, 1.0]):
        raise ValueError("both arms required")
    return a


def tables(n, treated):
    """Log beta factors for all possible counts with one common empirical prior."""
    if not 0 < treated < n:
        raise ValueError("both arms required")
    q = treated / n
    parts = STRENGTH * np.array([q, 1.0 - q, 1.0])[:, None]
    return gammaln(parts + np.arange(n + 1)) - gammaln(parts)


@dataclass(frozen=True)
class Subset:
    indices: tuple
    probability: float
    log_odds: float


@dataclass(frozen=True)
class Result:
    proposals: tuple
    order: tuple

    @property
    def winner(self):
        return self.proposals[0].indices if self.proposals[0].log_odds > 0 else ()


class Assignment:
    """For each subset compute the integrated assignment likelihood by counting cells.

    The one-hot pair (j,k) times a block of earlier one-hot columns i
    enumerates exactly the cells for i < j < k. The whole triple design
    for all patients is never constructed.
    """

    @torch.no_grad()
    def __init__(self, bins, *, device="cpu", batch=128):
        bins = np.asarray(bins)
        if (
            bins.ndim != 2
            or not 2 <= len(bins) <= 32767
            or not 1 <= bins.shape[1] <= 256
            or bins.dtype.kind not in "iu"
            or bins.min() < 0
            or bins.max() >= LEVELS
            or batch < 1
        ):
            raise ValueError("invalid category array")
        self.n, self.p = bins.shape
        self.batch = batch
        self.x = torch.as_tensor(bins, dtype=torch.long, device=device)
        self.ind = (
            torch.nn.functional.one_hot(self.x, num_classes=LEVELS).float().flatten(1)
        )
        b, c = np.triu_indices(self.p, 1)
        self.b = torch.as_tensor(b, device=device)
        self.c = torch.as_tensor(c, device=device)
        self.maps = [np.arange(self.p)[:, None]]
        if self.p >= 2:
            self.maps.append(np.stack((b, c), axis=1))
        self.blocks = []
        if self.p >= 3:
            indexes = []
            begin = np.searchsorted(b, 1)
            for start in range(begin, len(b), batch):
                end = min(start + batch, len(b))
                limit = int(b[end - 1])
                first, slot = np.nonzero(np.arange(limit)[:, None] < b[None, start:end])
                triples = np.column_stack((first, b[start + slot], c[start + slot]))
                indexes.append(triples)
                track = torch.as_tensor(first * (end - start) + slot, device=device)
                self.blocks.append((slice(start, end), limit, track))
            self.maps.append(np.vstack(indexes).astype(np.int16))
        self.sizes = [comb(self.p, k + 1) for k in range(len(self.maps))]
        if self.sizes != [len(x) for x in self.maps]:
            raise ValueError("unexpected number of terms")
        self.counts = [z.to(torch.int16) for _, z in self.project(self.ind)]

    def project(self, weighted):
        n, p = self.x.shape
        d = LEVELS
        yield 1, weighted.sum(0).view(p, d)
        if p < 2:
            return
        cross = (weighted.T @ self.ind).reshape(p, d, p, d)
        yield 2, cross.permute(0, 2, 1, 3)[self.b, self.c].reshape(-1, d * d)
        for rows, limit, track in self.blocks:
            pair_id = self.x.index_select(1, self.b[rows]) * d + self.x.index_select(
                1, self.c[rows]
            )
            # Direct scatter avoids creating a dense int64 one-hot expansion.
            pairs = self.ind.new_zeros((n, pair_id.shape[1], d * d))
            pairs.scatter_(2, pair_id.unsqueeze(-1), 1.0)
            cube = weighted[:, : limit * d].T @ pairs.flatten(1)
            linear = cube.view(limit, d, -1, d * d).transpose(1, 2).reshape(-1, d**3)
            yield 3, linear.index_select(0, track)

    @torch.no_grad()
    def scores(self, a):
        a = allocation(a, self.n)
        k = int(a.sum())
        ref = tables(self.n, k)
        empty = ref[0, k] + ref[1, self.n - k] - ref[2, self.n]
        shift = torch.as_tensor(ref, device=self.x.device)
        treated = torch.as_tensor(a, device=self.x.device, dtype=self.ind.dtype)
        result = []
        for (degree, part), total in zip(
            self.project(self.ind * treated[:, None]), self.counts, strict=True
        ):
            h = total.long()
            v = part.long()
            # All counts are integer sums of zero and one, exactly representable in float32.
            delta = shift[0, v] + shift[1, h - v] - shift[2, h]
            penalty = log(len(self.maps) * self.sizes[degree - 1])
            result.append(delta.sum(1) - empty - penalty)
        return torch.cat(result)

    @torch.no_grad()
    def find(self, a, keep=TOP):
        if keep < 1:
            raise ValueError("need a proposal")
        v = self.scores(a)
        mass = torch.softmax(torch.cat((v.new_zeros(1), v)), 0)
        ix = torch.topk(v, min(keep, len(v))).indices
        totals = (
            torch.stack([mass[0], *[z.sum() for z in mass[1:].split(self.sizes)]])
            .cpu()
            .numpy()
        )
        summary = torch.stack((ix.double(), mass[1:][ix], v[ix])).cpu().numpy()
        if not np.isfinite(summary).all() or not np.isclose(totals.sum(), 1):
            raise ValueError("invalid probability")
        proposals = []
        for j, prob, odds in summary.T:
            index = int(j)
            for block in self.maps:
                if index < len(block):
                    proposals.append(
                        Subset(
                            tuple(int(u) for u in block[index]),
                            float(prob),
                            float(odds),
                        )
                    )
                    break
                index -= len(block)
        return Result(tuple(proposals), tuple(float(x) for x in totals))


def linear_matrix(data):
    x = np.column_stack((data.ranks, data.missing[:, data.missing.any(0)]))
    x = x - x.mean(0)
    z = x / np.maximum(0.12, x.std(0))
    return np.ascontiguousarray(z[:, np.any(z != 0, axis=0)])


def pattern(data, indices, smooth):
    if not 1 <= len(indices) <= 3 or len(set(indices)) != len(indices):
        raise ValueError("bad column group")
    if min(indices) < 0 or max(indices) >= data.ranks.shape[1]:
        raise ValueError("unavailable variable")
    n = len(data.cells)
    if not smooth:
        x = data.cells[:, indices]
        code = x @ (LEVELS ** np.arange(len(indices)))
        return np.eye(LEVELS ** len(indices))[code]
    block = np.ones((n, 1))
    for k in indices:
        r = data.ranks[:, k]
        missing = data.missing[:, k]
        width = LEVELS - int(missing.any())
        vals = np.maximum(
            0.0, 1.0 - np.abs(r[:, None] * (width - 1) - np.arange(width))
        )
        if width < LEVELS:
            vals[missing] = 0.0
            vals = np.column_stack([vals, missing])
        block = (block[:, :, None] * vals[:, None, :]).reshape(n, -1)
    return block


def group_block(data, indices):
    hard = pattern(data, indices, False)
    soft = pattern(data, indices, True)
    # The tensor of linear interpolation weights spreads the mass of an
    # individual over several cells. Equalize average diagonal contributions.
    gain = np.sqrt(len(hard) / np.sum(soft * soft))
    return np.column_stack((hard, gain * soft)) / np.sqrt(2.0)


class Balance:
    """Weights for standardizing separate ridge fits to all context patients."""

    def __init__(self, x, rows):
        self.rows = rows
        self.n = len(x)
        z = x[rows]
        self.z = z - z.mean(0)
        self.eq = np.full(len(rows), 1.0 / len(rows))
        self.delta = x.mean(0) - z.mean(0)
        prior = max(1, x.shape[1])
        self.base = cho_factor(self.z.T @ self.z + np.eye(x.shape[1]) * prior)
        self.dev = self.z @ cho_solve(self.base, self.delta)

    def add(self, cells, penalty=4.0):
        if (
            cells.ndim != 2
            or len(cells) != self.n
            or penalty <= 0
            or not np.isfinite(cells).all()
        ):
            raise ValueError("bad adjustment features")
        z = cells[self.rows]
        x = z - z.mean(0)
        residual = x - self.z @ cho_solve(self.base, self.z.T @ x)
        shift = cells.mean(0) - z.mean(0) - x.T @ self.dev
        gram = x.T @ residual + penalty * np.eye(x.shape[1])
        return self.eq + self.dev + residual @ cho_solve(cho_factor(gram), shift)


METHODS = ("unadjusted", "linear", "cell", "interpolate", "mixture")


def weights(data, a, chosen):
    """Each row sums to one over the corresponding arm and is zero elsewhere."""
    n = len(data.cells)
    a = allocation(a, n)
    base = linear_matrix(data)
    output = {name: np.zeros((2, n)) for name in METHODS}
    for arm in (0, 1):
        members = np.flatnonzero(a == arm)
        fit = Balance(base, members)
        linear = fit.eq + fit.dev
        output["unadjusted"][arm, members] = fit.eq
        for k in METHODS[1:]:
            output[k][arm, members] = linear
        if chosen.winner:
            features = pattern(data, chosen.winner, False)
            output["cell"][arm, members] = fit.add(features)
        # Unrepresented mass (including the pooled model) keeps the
        # marginal adjustment. There is no renormalization to the top sets.
        for group in chosen.proposals:
            if group.indices != chosen.winner and group.probability < 1e-6:
                continue
            new = fit.add(group_block(data, group.indices))
            if group.indices == chosen.winner:
                output["interpolate"][arm, members] = new
            output["mixture"][arm, members] += group.probability * (new - linear)
    if not all(
        np.allclose(v.sum(1), 1.0, atol=1e-8, rtol=0) and np.isfinite(v).all()
        for v in output.values()
    ):
        raise ValueError("invalid balance weights")
    return output


def means(w, response, bounded):
    """Apply fixed weights to observed responses after the design phase."""
    y = np.asarray(response, dtype=float)
    if (
        set(w) != set(METHODS)
        or not np.isfinite(y).all()
        or y.ndim != 1
        or any(x.shape != (2, len(y)) for x in w.values())
    ):
        raise ValueError("bad responses or design")
    return {k: (v @ y).clip(0, 1) if bounded else v @ y for k, v in w.items()}
