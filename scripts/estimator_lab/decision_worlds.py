"""Two observation laws that coincide exactly but require different interventions."""

import numpy as np

from .decision_views import response


def construct():
    f = np.array([[0.84, 0.16], [0.16, 0.84]])
    g = np.array([[0.78, 0.22], [0.22, 0.78]])
    joint = np.array([[[0.32, 0.0], [0.0, 0.18]], [[0.0, 0.09], [0.41, 0.0]]])
    b = joint.sum(0)
    mu = np.array([0.25, 0.75])
    # In each world draw the state and BOTH report values before treatment.
    # The decision rule is a probability conditional on the realized state
    # and one designated report, never on an outcome.
    allocation_right = np.stack([u @ g.T for u in joint]) / (b @ g.T)
    allocation_left = np.stack([f @ u for u in joint]) / (f @ b)
    laws = {}
    targets = {}
    for name, prob in [("right", allocation_right), ("left", allocation_left)]:
        if (prob <= 0).any() or (prob >= 1).any():
            raise ValueError("lack of positivity")
        np.testing.assert_allclose(prob.sum(0), 1.0)
        obs = np.zeros((2, 2, 2, 2))
        target = np.zeros((2, 2, 2))
        for a in range(2):
            if name == "right":
                before = f[:, None, :] * (b @ g.T).T[None, :, :]
                propensity = prob[a].T[None, :, :]
                risks = mu
            else:
                before = (f @ b)[:, None, :] * g[None, :, :]
                propensity = prob[a][:, None, :]
                risks = mu if a == 0 else mu[::-1]
            obs[a, 1] = (before * propensity) @ risks
            obs[a, 0] = (before * propensity) @ (1.0 - risks)
            target[a] = before @ risks
        targets[name] = target
        laws[name] = obs
    return laws, targets


def check():
    laws, targets = construct()
    np.testing.assert_allclose(laws["left"], laws["right"], atol=1.0e-15)
    stats = {}
    for name, law in laws.items():
        base = law.sum((0, 1))
        expected = targets[name]
        fitted = np.stack(
            [response(base, [(t.sum(0), t[1], None)], decision=name, amount=0.0) for t in law]
        )
        np.testing.assert_allclose(fitted, expected, atol=1.0e-14)
        stats[name] = {
            "ate": float((fitted[1] - fitted[0]).sum()),
            "cells": ((fitted[1] - fitted[0]) / base).tolist(),
        }
    return stats


if __name__ == "__main__":
    print(check())
