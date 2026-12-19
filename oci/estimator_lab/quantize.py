"""Learn recurring observations in a stream of continuous language vectors.

Context only. A short expression does not have to recur verbatim. Pick a
set of separated exemplars, refine it by weighted spherical clustering and
learn sparse associations between the resulting indicators across patients.
The encoder is never told which questions are being asked in the notes.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .incidence import Incidence
from .language_bridge import bridge
from .phrase_groups import normalize
from .sentence_spectrum import check
from .shared_language import conditioned


def assignments(z, axes):
    out = np.empty(len(z), np.int32)
    for j in range(0, len(z), 4096):
        end = j + 4096
        out[j:end] = (z[j:end] @ axes.T).argmax(1)
    return out


def exemplars(x, p, threshold, cap, seed):
    """Start on common territory, adding distant phrases from a subsample."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(p), size=min(2048, len(p)), p=p / p.sum(), replace=False)
    v = x[sample]
    sim = v @ v.T
    picked = [int(np.argmax(p[sample]))]
    best = sim[picked[0]].copy()
    for _ in range(min(cap, len(p)) - 1):
        j = int(best.argmin())
        if best[j] >= threshold:
            break
        picked.append(j)
        best = np.maximum(best, sim[j])
        best[picked] = 2.0
    return v[picked]


def representative(x, p, k, seed, threshold, steps):
    axis = exemplars(x, p, threshold, k, seed)
    prev = None
    for _ in range(steps):
        ix = assignments(x, axis)
        if prev is not None and np.array_equal(ix, prev):
            break
        a = sparse.csr_matrix(
            (p, (ix, np.arange(len(x)))), shape=(len(axis), len(x)), dtype=x.dtype
        )
        center = a @ x
        axis = normalize(center[np.linalg.norm(center, axis=1) > 1.0e-8])
        prev = ix
        if not len(axis):
            raise ValueError("no unique sentence directions")
    return axis


def binary(counts, index, k):
    slots = sparse.csr_matrix(
        (np.ones(len(index)), (np.arange(len(index)), index)), shape=(len(index), k)
    )
    return np.minimum(1.0, (counts @ slots).toarray())


@dataclass(frozen=True)
class Topics:
    center: np.ndarray
    axes: np.ndarray
    use: np.ndarray
    model: Incidence

    @classmethod
    def fit(
        cls,
        x,
        z,
        *,
        threshold=0.56,
        cap=768,
        minimum=0.014,
        steps=5,
        seed=10293,
        link=True,
        adjust=True,
        recover_dense=True,
    ):
        x, z = check(x, z)
        if (
            x.shape[0] < 16
            or not 1 <= cap <= 2048
            or not 0.0 < threshold < 1
            or not 0.0 < minimum < 0.5
            or not 1 <= steps <= 100
        ):
            raise ValueError("invalid sample or model settings")
        p = np.asarray(x.mean(0)).ravel()
        valid = p > 0
        if valid.sum() < 2:
            return None
        x = x[:, valid]
        p = p[valid]
        z = z[valid]
        center = p @ z / p.sum()
        v = normalize(z - center).astype(np.float32)
        if np.linalg.norm(v, axis=1).max() < 1.0e-5:
            return None
        axes = representative(v, p, cap, seed, threshold, steps)
        hits = binary(x, assignments(v, axes), len(axes))
        rate = hits.mean(0)
        keep = (rate >= minimum) & (rate <= 1.0 - minimum)
        data = hits[:, keep]
        if data.shape[1] < 2:
            return None
        m = bridge(data, axes[keep]) if link else None
        if m is None:
            m, _ = conditioned(
                data, estimator="pool" if adjust else "linear", recover_dense=recover_dense
            )
        return cls(center, axes, keep, m)

    def project(self, x, z, *, mode="auto", power=16.0, reject=0.35, accept=0.60):
        x, z = check(x, z)
        if (
            mode not in ("auto", "hard", "soft")
            or not 0 < power <= 100
            or not 0 <= reject <= accept <= 1.0
        ):
            raise ValueError("unknown or invalid projection")
        if z.shape[1] != len(self.center):
            raise ValueError("different sentence space")
        scores = normalize(z - self.center).astype(np.float32)
        if mode == "hard":
            hit = binary(x, assignments(scores, self.axes), len(self.axes))
        else:
            hit = np.zeros((x.shape[0], len(self.axes)))
            for j in range(0, len(z), 1024):
                sim = scores[j : j + 1024] @ self.axes.T
                mass = np.exp(power * (sim.astype(float) - reject))
                w = mass / (mass.sum(1, keepdims=True) + 1.0)
                if mode == "auto":
                    ix = np.flatnonzero(sim.max(1) >= accept)
                    w[ix] = 0.0
                    w[ix, sim[ix].argmax(1)] = 1.0
                hit += x[:, j : j + 1024] @ w
            hit = np.minimum(hit, 1.0)
        evidence = (hit[:, self.use] - self.model.center) @ self.model.axes + self.model.bias
        return np.tanh(evidence * self.model.temperature)
