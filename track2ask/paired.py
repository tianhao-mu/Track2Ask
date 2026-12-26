"""View assignments, joint reply projection and dialogue-pair counts."""

import random

import numpy as np

SEED = 3701


def set_views(ctx, mapping):
    """Assign each group one visual example. Never use test targets to choose the assignment."""
    keys = sorted(mapping)
    if "assignment" not in ctx:
        seq = (keys * 480)[:480]
        random.Random(SEED).shuffle(seq)
        ctx["assignment"] = seq
    assert len(ctx["assignment"]) == 480 and set(ctx["assignment"]) <= set(keys)
    for s in keys:
        x = mapping[s]
        for k in ("gold", "pred"):
            assert len(x[k]) == 2 and all(
                sorted(v) == list("ABC") or (k == "pred" and v == "???") for v in x[k]
            )
    ctx["views"] = mapping
    return ctx


def aslist(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): aslist(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [aslist(v) for v in obj]
    return obj


def count(x):
    return int(np.count_nonzero(x))


def index_maps(rows, views=None, assignment=None, mode="language"):
    """Gold and observed identity at each rank in each view, zero-indexed."""
    n = len(rows)
    if mode == "language":
        ij = np.tile(np.array([[0, 1], [0, 2], [1, 2]]), (n, 1, 1))
        return ij, ij, [r["id"] for r in rows]
    sid = [assignment[r["group"]] for r in rows]

    def ids(k):
        return np.array(
            [
                [["ABC".find(x), "ABC".find(y)] for x, y in zip(*views[s][k])]
                for s in sid
            ],
            dtype=int,
        )

    truth = ids("gold")
    obs = truth if mode == "gold" else ids("pred")
    return truth, obs, [str(views[s].get("scene", s)) for s in sid]


def projection(rows, gold, observed, post, direct=None):
    n = len(rows)
    ix = np.arange(n)
    target = np.array([r["target"] for r in rows])
    codes = np.asarray([r["codes"] for r in rows])

    def lookup(ids):
        a = codes[ix[:, None], :, ids[:, :, 0]]
        b = codes[ix[:, None], :, ids[:, :, 1]]
        return 2 * a + b

    possible = lookup(gold)
    y = possible[ix[:, None], np.arange(3)[None, :], target[:, None]]
    got = lookup(observed)
    expanded = np.eye(4)[got]
    valid = (observed >= 0).all(2)
    pred = {}
    calibration = {}
    for k, p in post.items():
        # [N,P,H,A] x [N,H] -> ordered-answer probabilities [N,P,A].
        pooled = np.einsum("npha,nh->npa", expanded, p)
        pred[k] = np.where(valid, pooled.argmax(2), -1)
        if k in ("edit_cal", "edit_enhanced", "history_cal", "overwrite_cal"):
            u = pooled[:, :, 0] + pooled[:, :, 1]
            v = pooled[:, :, 0] + pooled[:, :, 2]
            ind = np.stack(
                [u * v, u * (1.0 - v), (1.0 - u) * v, (1.0 - u) * (1.0 - v)], axis=2
            )
            pred[k + "_independent"] = np.where(valid, ind.argmax(2), -1)
            for name, q in ((k, pooled), (k + "_independent", ind)):
                prob = q[:, :, 1] + q[:, :, 2]
                calibration[name] = dict(
                    n=count(valid),
                    ask_brier=float(np.square(prob - ask(y))[valid].mean())
                    if valid.any()
                    else None,
                    pair_brier=float(np.square(q - np.eye(4)[y]).sum(-1)[valid].mean())
                    if valid.any()
                    else None,
                )
    if direct is not None:
        bits = direct.argmax(-1)
        reply = (
            2 * bits[ix[:, None], observed[:, :, 0]]
            + bits[ix[:, None], observed[:, :, 1]]
        )
        pred["direct"] = np.where(valid, reply, -1)
    return y, pred, calibration


def ask(v):
    return (v == 1) | (v == 2)


def metric(y, p):
    valid = p >= 0
    a = ask(y)
    b = ask(p)
    return dict(
        n=y.size,
        ask_n=count(a),
        invalid=count(~valid),
        strict=count(y == p),
        action=count((a == b) & valid),
        correct=count(((a & b) | (y == p)) & valid),
        extra=count(~a & b & valid),
        miss=count(a & ~b & valid),
        answer_wrong=count(~a & ~b & valid & (y != p)),
        orientation_wrong=count(a & b & (y != p)),
        follow=count(a & (y == p)),
    )


def paired(y, p):
    a, b, c = y[::3], y[1::3], y[2::3]
    assert np.array_equal(a, b)
    flip = ask(a) != ask(c)
    pa, pb, pc = p[::3], p[1::3], p[2::3]
    return dict(
        both_n=a.size,
        both=count((pa == a) & (pb == b)),
        flip_n=count(flip),
        flip=count(flip & (pa == a) & (pc == c)),
        same_reply=count((pa == pb) & (pa >= 0)),
        same_wrong=count((pa == pb) & (pa >= 0) & (pa != a)),
    )
