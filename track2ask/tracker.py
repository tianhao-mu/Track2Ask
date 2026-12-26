"""Decide what to retrieve separately per field using held-out clarification regret.
All 16 policies share four possible prompts per field in the offline cache. A policy uses
exactly two binary questions per state, two cyclic orders. The router cannot see this
cache, subsequent labels, or the dialogue family. Its decision precedes the second turn.
"""

import itertools
import re

import numpy as np

from . import rules
from .paired import ask, aslist, index_maps, metric, paired, projection, set_views
from .updates import absolute, apply, field_bits, fit, joint

ARMS = ("state", "initial", "previous", "full")
PAIRS = list(itertools.product(range(4), repeat=2))
LABELS = ["+".join((ARMS[i], ARMS[j])) for i, j in PAIRS]


def features(r, z):
    h = r["initial"]
    q = r["qids"]
    opts = list(itertools.product(*r["choices"]))

    def scores(ids):
        a = np.array([z.orders(i) for i in ids], float)
        return (a[..., 1] - a[..., 0]) * z.scale

    def cues(mid, msg):
        # Unanchored lexical cues: a "restore" flag alone cannot reveal the original value.
        val, acts = rules.update(opts, mid, mid, msg)
        b = []
        for mask, k in [(2, "route"), (1, "date")]:
            changed = bool((val ^ mid) & mask)
            explicit = acts[k] not in ("carry", "restore")
            b.append(
                [
                    int(explicit and not changed),
                    int(explicit and changed),
                    int(acts[k] == "restore"),
                ]
            )
        return np.asarray(b)

    c1 = cues(h, r["second"])
    c2 = np.stack([cues(i, r["third"]) for i in range(4)])
    first = np.column_stack([scores(q["first"]), c1])
    a = np.asarray([[scores(v) for v in q["branches"][k]] for k in ARMS])
    second = np.concatenate([a, np.broadcast_to(c2, (4,) + c2.shape)], -1)
    hist = (
        np.asarray([scores(ids) for ids in q["history"]]).mean(0)
        * (1.0 - 2 * field_bits(h))[:, None]
    )
    v = rules.update(opts, h, h, r["second"])[0]
    w = rules.update(opts, h, v, r["third"])[0]
    return first, second, np.column_stack([hist, field_bits(h ^ v), field_bits(h ^ w)])


def train(x, y, idx):
    return [fit(x[idx, j, :], y[idx, j]) for j in range(2)]


def pred(x, w):
    return np.stack([apply(x[..., j, :], p) for j, p in enumerate(w)], axis=-1)


def project(paths, codes):
    # Sum conditional mass on each pair of yes/no answers, for AB, AC, BC.
    pair = 2 * codes[:, :, [0, 0, 1]] + codes[:, :, [1, 2, 2]]
    return np.einsum("nph,nhua->npua", paths, np.eye(4)[pair])


def rollout(first, updates, h):
    edges = absolute(joint(updates), np.arange(4)[None, None, :])
    p = np.einsum("ni,nkij->nkj", first, edges)
    assert np.allclose(p.sum(-1), 1) and (p >= 0).all()
    return p


def candidates(second, par):
    v = np.stack([pred(second[:, i], w) for i, w in enumerate(par)], 1)
    return np.stack([np.stack([v[:, a, :, 0], v[:, b, :, 1]], -1) for a, b in PAIRS], 1)


def gate_inputs(rows, first):
    # Only latest message, first-turn posterior, and public schedule. No second-turn options.
    cues = []
    for r in rows:
        text = rules.mark(list(itertools.product(*r["choices"])), r["third"])
        cues.append(
            [
                int(bool(re.search(pattern, text)))
                for pattern in [
                    r"\b(original\w*|initial\w*|beginning|start of|started with|first request|at first|back to|restore|undo|revert|before)\b",
                    r"\b(mentioned|named|listed|said|gave|previous|last message|second|latter|former|just)\b",
                    r"\b(first|second|last|earlier|latter|former|other)\b",
                    r"\b(day|date|travel date|when|date[01])\b",
                    r"\b(direction|city|place|stops?|route|start|leave|from|destination|arrival|depart|pick|board|city[01])\b",
                    r"\bcity[01]\b",
                    r"\bdate[01]\b",
                    r"\b(no|not|never|cannot|wrong|forget|sorry|instead)\b",
                    r"\b(good|that|great|fine|works|correct|perfect|yes|right|thanks|confirm|keep|same)\b",
                ]
            ]
        )
    cues = np.asarray(cues, float)
    diff = np.asarray([r["codes"] for r in rows])
    acts = diff[:, :, [0, 0, 1]] != diff[:, :, [1, 2, 2]]
    effects = np.column_stack(
        [
            np.sum(first * (acts != acts[:, np.arange(4) ^ f, :]).mean(2), axis=1)
            for f in (2, 1)
        ]
    )
    conf = first @ field_bits(np.arange(4))
    unc = 4 * conf * (1 - conf)
    # No template IDs, no position in the test set and no ground-truth intermediate.
    return np.column_stack(
        [
            cues,
            effects,
            unc,
            np.einsum("ni,nj->nij", cues[:, :3], cues[:, 3:7]).reshape(len(rows), -1),
            np.einsum("ni,nj->nij", cues[:, :3], effects).reshape(len(rows), -1),
        ]
    )


def router(x, loss, n):
    # Multi-output ridge on within-dialogue regret wrt the uniformly mixed policy.
    assert x.shape[0] == n and loss.shape == (n, 16)
    mu = x.mean(0)
    sd = x.std(0).clip(0.12)
    a = np.column_stack([np.ones(n), (x - mu) / sd])
    reg = np.diag([0] + [40] * (a.shape[1] - 1))
    w = np.linalg.solve(a.T @ a + reg, a.T @ (loss - loss.mean(1, keepdims=True)))
    return (mu, sd, w)


def choose(g, x):
    mu, sd, w = g
    return np.argmin(np.column_stack([np.ones(len(x)), (x - mu) / sd]) @ w, axis=1)


def evaluate(ctx, z, views=None):
    names = ["cal", "devpair", "main", "original", "independent", "matched", "testpair"]
    bounds = np.cumsum([0] + [len(ctx[k]) for k in names])
    split = {k: slice(i, j) for k, i, j in zip(names, bounds, bounds[1:])}
    rows = [r for k in names for r in ctx[k]]
    x, b, hist = [
        np.asarray(t).clip(-69, 69) for t in zip(*(features(r, z) for r in rows))
    ]
    h = np.asarray([r["initial"] for r in rows])
    n = int(bounds[2])
    dev = rows[:n]
    middle = np.asarray([r["middle"] for r in dev])
    y = np.asarray([r["target"] for r in dev])
    target = field_bits(middle ^ y)
    init = field_bits(h[:n] ^ middle)
    end = field_bits(h[:n] ^ y)
    dx = b[np.arange(n), :, middle]
    assert dx.shape == (n, 4, 2, 5)
    groups = {r["id"]: i % 5 for i, r in enumerate(ctx["cal"])}
    fold = np.asarray([groups[r["id"]] for r in dev])

    def weights(ids):
        return train(x, init, ids), [train(dx[:, i], target, ids) for i in range(4)]

    # Out-of-fold rollouts, both members and all adaptations of each source in one fold.
    oof = np.zeros((n, 16, 4))
    prior = np.zeros((n, 4))
    for j in range(5):
        test = np.where(fold == j)[0]
        fit_idx = np.where(fold != j)[0]
        w1, w2 = weights(fit_idx)
        prior[test] = absolute(joint(pred(x[test], w1)), h[test])
        oof[test] = rollout(prior[test], candidates(b[test], w2), h[test])
    features_oof = gate_inputs(dev, prior)
    fleet = np.asarray([r["codes"] for r in dev])
    pool = project(oof, fleet)
    truth = project(np.eye(4)[y][:, None, :], fleet)
    prob = pool[:, :, :, 1:3].sum(3)
    decision = truth[:, :, :, 1:3].sum(3)
    regret = ((prob - decision) ** 2).mean(2) + 0.25 * ((pool - truth) ** 2).sum(
        -1
    ).mean(2)
    intent = ((oof - np.eye(4)[y][:, None, :]) ** 2).sum(-1)
    policies = {
        "decision_memory": router(features_oof, regret, n),
        "intent_memory": router(features_oof, intent, n),
    }
    fixed = int(regret.mean(0).argmin())
    idx = np.arange(n)
    w1, w2 = weights(idx)
    prior = absolute(joint(pred(x, w1)), h)
    test_gate = gate_inputs(rows, prior)
    choices = {k: choose(w, test_gate) for k, w in policies.items()}
    paths = rollout(prior, candidates(b, w2), h)
    post = {
        "history": absolute(
            joint(pred(hist[:, :, :2], train(hist[:, :, :2], end, idx))), h
        ),
        "history_cues": absolute(joint(pred(hist, train(hist, end, idx))), h),
    }
    for i, key in enumerate(ARMS):
        post[key] = paths[:, 5 * i]
    post["dev_fixed"] = paths[:, fixed]
    for k, v in choices.items():
        post[k] = paths[np.arange(len(rows)), v]
    # Same 20-score budget and same field supervision without hand-coded lexical features.
    p1 = absolute(joint(pred(x[:, :, :2], train(x[:, :, :2], init, idx))), h)
    p2 = candidates(b[..., :2], [train(dx[:, i, :, :2], target, idx) for i in range(4)])
    nocue = rollout(p1, p2, h)
    for i, key in enumerate(ARMS):
        post[key + "_no_cues"] = nocue[:, 5 * i]
    chosen = post["decision_memory"]
    post["decision_memory_map"] = np.eye(4)[chosen.argmax(-1)]
    output = dict(
        fixed=LABELS[fixed],
        arms=LABELS,
        groups={},
        budget=20,
        dev_sources=len(groups),
        oof_regret=regret.mean(0),
        n_dev=n,
    )
    for name in names[2:]:
        r = ctx[name]
        s = split[name]
        g, o, sc = index_maps(r)
        subset = {k: v[s] for k, v in post.items()}
        result = summary(name, r, subset, g, o)
        result["selection"] = {
            k: np.bincount(v[s], minlength=16) for k, v in choices.items()
        }
        output["groups"][name] = result
        if name == "main" and views:
            for mode, view in views.items():
                holder = {}
                set_views(holder, view)
                g, o, sc = index_maps(r, view, holder["assignment"], "pred")
                output["groups"][mode] = summary(name, r, subset, g, o)
    # Same initial, intermediate and final gold, menu, position and options; wording is the treatment.
    u, v = [output["groups"][name] for name in ("independent", "matched")]
    assert np.array_equal(u["truth"], v["truth"])
    output["matched_cluster"] = [r["template"] for r in ctx["independent"]]
    output["families"] = [r["family"] for r in ctx["independent"]]
    return aslist(output)


def summary(name, rows, post, g, o):
    y, a, _ = projection(rows, g, o, post)
    gold = np.array([r["target"] for r in rows])
    stats = {}
    for k, p in a.items():
        stat = metric(y, p)
        ok = (p >= 0) & (ask(p) == ask(y))
        stat["intent_correct"] = (post[k].argmax(1) == gold).sum()
        if name == "main":
            stat.update(paired(y, p))
        if name == "testpair":
            flip = ask(y[::2]) != ask(y[1::2])
            stat.update(
                both_action=(ok[::2] & ok[1::2]).sum(),
                pair_n=flip.size,
                flip_n=flip.sum(),
                flip_ok=(ok[::2] & ok[1::2] & flip).sum(),
                shared=(y[::2] == y[1::2]).sum(),
            )
        stats[k] = stat
    return dict(truth=y, answers=a, stats=stats)
