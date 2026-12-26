"""Logistic field calibration and two-step trip transitions."""

import numpy as np


def field_bits(values):
    return ((np.asarray(values)[..., None] & [2, 1]) > 0).astype(float)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def norm(v):
    a = np.exp(v - v.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def fit(x, y):
    """Balanced L2 logistic regression. The intercept is free. C = 0.5."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    assert x.ndim == 2 and y.shape == (len(x),) and 0.0 < y.mean() < 1.0
    mu = x.mean(0)
    sd = x.std(0).clip(1.0e-9)
    z = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    weight = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1.0 - y.mean()))
    coef = np.zeros(z.shape[1])
    reg = np.diag([0] + [2] * len(mu))

    def objective(b):
        v = z @ b
        return weight @ (np.logaddexp(0.0, v) - v * y) + 0.5 * b @ reg @ b

    for _ in range(90):
        p = sigmoid(z @ coef)
        dx = np.linalg.solve(
            z.T @ ((weight * p * (1.0 - p))[:, None] * z) + reg,
            z.T @ (weight * (p - y)) + reg @ coef,
        )
        if np.linalg.norm(dx) < 1e-8:
            break
        rate = 1.0
        while objective(coef - rate * dx) > objective(coef) + 1.0e-10 and rate > 1.0e-7:
            rate *= 0.5
        coef -= rate * dx
    assert np.linalg.norm(dx) < 1e-6 and np.isfinite(coef).all()
    return [t.tolist() for t in (mu, sd, coef)]


def apply(x, params):
    mu, sd, beta = map(np.asarray, params)
    return sigmoid(beta[0] + ((x - mu) / sd) @ beta[1:])


def joint(q, w=None):
    """Construct the relative action distribution, preserving Diable log odds ratio."""
    a, b = np.moveaxis(q, -1, 0)
    if w is None:
        x = a * b
    else:
        a, b = a.clip(1e-12, 1 - 1e-12), b.clip(1e-12, 1 - 1e-12)
        ratio = np.exp(
            (w[..., 0] + w[..., 3] - w[..., 1] - w[..., 2]).clip(-700.0, 700.0)
        )
        lo = np.maximum(0.0, a + b - 1.0)
        hi = np.minimum(a, b)
        for _ in range(60):
            x = (lo + hi) / 2
            keep = x * np.maximum(0.0, 1.0 - a - b + x) < ratio * ((a - x) * (b - x))
            hi = np.where(keep, hi, x)
            lo = np.where(keep, x, lo)
        x = (lo + hi) / 2
    v = np.stack([1.0 - a - b + x, b - x, a - x, x], -1).clip(0.0, 1.0)
    assert (
        np.allclose(v.sum(-1), 1.0)
        and np.allclose(v[..., 2] + v[..., 3], a)
        and np.allclose(v[..., 1] + v[..., 3], b)
    )
    return v / v.sum(-1, keepdims=True)


def absolute(relative, state):
    return np.take_along_axis(relative, state[..., None] ^ np.arange(4), axis=-1)


def propagate(relative, start):
    first = absolute(relative[:, 0], start)
    edges = absolute(relative[:, 1:], np.arange(4)[None, :])
    post = np.einsum("bi,bij->bj", first, edges)
    greedy_mid = start ^ relative[:, 0].argmax(-1)
    conditional = edges[np.arange(len(start)), greedy_mid]
    greedy = np.eye(4)[
        greedy_mid ^ relative[np.arange(len(start)), 1 + greedy_mid].argmax(-1)
    ]
    return post, greedy, conditional, first
