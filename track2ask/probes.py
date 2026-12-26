"""One-shot diagnostic policy. The test probe scores are read only after all choices."""

from itertools import product

import numpy as np

CF = ("route", "next", "prev", "reset")
MODES = ("english", "symbolic")
VEH = ((0, 1), (0, 2), (1, 2))
I, J = np.triu_indices(6, 1)
ONE = np.eye(4)


def ask(y):
    return (y == 1) | (y == 2)


def norm(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def joint(p, q):
    y = (p[..., None] * q[..., None, :]).reshape((*q.shape[:-1], 6))
    assert np.isfinite(y).all() and np.allclose(y.sum(-1), 1)
    return y


def current(rows, z):
    scale = getattr(z, "scale", 1.0)
    assert np.isfinite(scale) and scale > 0
    fields = []
    for j, d in enumerate([2, 3]):
        a = norm(np.array([z(x["q"]["first"][j][0]) for x in rows], float) * scale)
        b = norm(
            np.array(
                [[[z(k) for k in v[j]] for v in x["q"]["final"]] for x in rows], float
            )
            * scale
        )
        assert b.shape == (len(rows), 6, d, d)
        fields.append(np.einsum("ni,nvij->nvj", a, b))
    return fields


def future(rows, z, fields):
    scale = getattr(z, "scale", 1.0)
    out = []
    for j, d in enumerate([2, 3]):
        a = norm(
            np.array(
                [[[z(k) for k in v[j]] for v in x["q"]["future"]] for x in rows], float
            )
            * scale
        )
        assert a.shape == (len(rows), 4, d, d)
        out.append(np.einsum("nvi,neij->nvej", fields[j], a))
    return joint(*out)


def public(rows):
    # Only on-board schedule, initial date, list order and operation definitions.
    states = list(product(range(2), range(3)))
    c = np.array(
        [
            [
                [int(not (r in rt and d in dt)) for r, d in states]
                for rt, dt in row["table"]
            ]
            for row in rows
        ]
    )
    M = np.stack([2 * c[:, i] + c[:, j] for i, j in VEH], 1)
    d0 = np.array([r["initial"][1] for r in rows])
    h = np.arange(6)[None, :].repeat(len(rows), 0)
    T = np.stack(
        [
            (h + 3) % 6,
            (h // 3) * 3 + (h + 1) % 3,
            (h // 3) * 3 + (h - 1) % 3,
            (h // 3) * 3 + d0[:, None],
        ],
        1,
    )
    F = np.take_along_axis(M[:, :, None, :], T[:, None, :, :], -1)
    return d0, M, F


def labels(rows):
    h = np.array([x["labels"] for x in rows])
    assert np.all(np.sort(h, -1) == np.arange(6))
    return h


def observe(h, M, F, p, u):
    base = np.take_along_axis(M, h[:, None, :], -1)
    target = ask(np.take_along_axis(F, h[:, None, None, :], -1).transpose(0, 1, 3, 2))
    now = np.einsum("nvh,nkhc->nkvc", p, ONE[M]).argmax(-1) == base
    truth = dict(
        symbolic=ask(np.einsum("nvh,nkehc->nkvec", p, ONE[F]).argmax(-1)),
        english=ask(np.einsum("nveh,nkhc->nkvec", u, ONE[M]).argmax(-1)),
    )
    same = base[:, :, I] == base[:, :, J]
    split = (target[:, :, I] != target[:, :, J]) & same[..., None]
    valid = now[:, :, I] & now[:, :, J] & same
    signals = {}
    for mode, y in truth.items():
        fail = (target != y) & now[..., None]
        signals[mode] = {
            "pair": (fail[:, :, I] | fail[:, :, J]) & valid[..., None] & split,
            "anchor": fail,
        }
    return signals, valid, now, same, split


def fit(rows, z):
    fields = current(rows, z)
    p = joint(*fields)
    u = future(rows, z, fields)
    d0, M, F = public(rows)
    h = labels(rows)
    obs, valid, now, same, split = observe(h, M, F, p, u)
    fixed = {}
    for m in MODES:
        for unit in ("pair", "anchor"):
            fixed[m, unit] = obs[m][unit].sum(axis=(0, 1, 2))
    # Calibrate latent intention weights for probe selection only. Do not change the agent.
    x = np.log(np.maximum(p.reshape(-1, 6), 1e-30))
    truth = h.ravel()

    def grad(lam):
        return np.mean((norm(lam * x) * x).sum(-1) - x[np.arange(len(x)), truth])

    lo, hi = 0.25, 4.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if grad(mid) < 0:
            lo = mid
        else:
            hi = mid
    # Align the six developer trajectories to the same semantic state order.
    a = np.argsort(h, axis=1)
    P = np.take_along_axis(p, a[..., None], 1)
    U = np.take_along_axis(u, a[..., None, None], 1)
    assert all((d0 == k).any() for k in range(3))
    return dict(scale=(lo + hi) / 2, d0=d0, P=P, U=U, fixed=fixed)


def replay_risk(dev, day, table, maps):
    """Transport developer trajectories to a new schedule. No candidate calls on test."""
    ix = dev["d0"] == day
    P = dev["P"][ix]  # developer x true state x latent state
    U = dev["U"][ix]
    ok = np.einsum("dvh,hc->dvc", P, ONE[table]).argmax(-1) == table
    target = ask(maps.T)
    pred = ask(np.einsum("dveh,hc->dvec", U, ONE[table]).argmax(-1))
    fail = ok[..., None] & (pred != target[None, :, :])
    either = fail[:, :, None, :] | fail[:, None, :, :]
    both = ok[:, :, None] & ok[:, None, :]
    # Errors are correlated when two states are updated with the same wording.
    pair = (either & both[..., None]).mean(0)
    exact = ask(np.einsum("dvh,ehc->dvec", P, ONE[maps]).argmax(-1))
    exact_bad = ok[..., None] & (exact != target[None, :, :])
    return pair, fail.mean(0), ok.mean(0), exact_bad.mean(0)


def win(scores, tie=None):
    best = scores >= scores.max(-1, keepdims=True) - 1.0e-12
    if tie is not None:
        sub = np.where(best, tie, -np.inf)
        best &= sub >= sub.max(-1, keepdims=True) - 1.0e-12
    return best / best.sum(-1, keepdims=True)


def choose(dev, p, d0, M, F):
    """One observed anchor only. Never reads a test sibling, test label or probe logit."""
    n = len(p)
    shape = (n, 3, 6, 4)
    q = norm(np.log(p.clip(1.0e-30)) * dev["scale"])
    eq = M[:, :, :, None] == M[:, :, None, :]
    delta = ask(F)
    can = eq[:, :, None, :, :] & (delta[:, :, :, :, None] != delta[:, :, :, None, :])
    current = np.einsum("nvh,nkhc->nkvc", p, ONE[M]).argmax(-1)
    pred_sym = ask(np.einsum("nvh,nkehc->nkvec", p, ONE[F]).argmax(-1))
    # Expected separability controls, over all latent pairs.
    sep = can[:, :, :, I, J]

    def cover(w):
        return np.einsum("nvi,nkei->nkve", w, sep)

    cov = cover(p[:, :, I] + p[:, :, J])
    base = {
        "uniform": np.full(shape, 0.25),
        "schedule": win(cover(np.ones_like(p[:, :, I]))),
        "posterior_sum": win(cov),
        "posterior_product": win(cover(p[:, :, I] * p[:, :, J])),
    }
    for j, name in enumerate(CF):
        base[name] = np.broadcast_to(np.eye(4)[j], shape)
    scores = {
        m: {
            k: np.empty(shape)
            for k in (
                "paired_risk",
                "single_risk",
                "without_uncertainty",
                "without_calibration",
            )
        }
        for m in MODES
    }
    C = np.empty(shape)
    tie_controls = {
        name: np.empty(shape) for name in ("without_calibration", "without_uncertainty")
    }
    lookup = {}
    for n0 in range(n):
        for v0 in range(3):
            table = M[n0, v0]
            future_maps = F[n0, v0]
            day = d0[n0]
            key = day, tuple(table)
            if key not in lookup:
                lookup[key] = replay_risk(dev, day, table, future_maps)
            pair, one, ok, exact_bad = lookup[key]
            # The anchor must be currently correct to count as exposing a latent error.
            # Conditional sibling is uniform over different states with the same reply.
            mask = current[n0, v0, :, None] == table[None, :]
            mass = q[n0] * mask
            raw = p[n0] * mask
            mass /= mass.sum(-1, keepdims=True)
            raw /= raw.sum(-1, keepdims=True)
            point = np.eye(6)[mass.argmax(-1)]
            rel = can[n0, v0].transpose(1, 2, 0)  # hypothesis x partner x edit
            C[n0, v0] = mass @ rel.sum(1)
            tie_controls["without_calibration"][n0, v0] = raw @ rel.sum(1)
            tie_controls["without_uncertainty"][n0, v0] = point @ rel.sum(1)
            # Symbolic anchor errors are known exactly for each possible h.
            err = pred_sym[n0, v0, :, None, :] != ask(future_maps.T)[None, :, :]
            symbolic = np.where(
                err[:, :, None, :], ok[None, None, :, None], exact_bad[None, None, :, :]
            )
            paired = {
                "symbolic": (symbolic * rel[None, :, :, :]).sum(2),
                "english": np.broadcast_to((pair * rel).sum(1), (6, 6, 4)),
            }
            single = {"symbolic": err, "english": np.broadcast_to(one, (6, 6, 4))}
            for m in MODES:
                a = scores[m]
                for name, w in [
                    ("paired_risk", mass),
                    ("without_uncertainty", point),
                    ("without_calibration", raw),
                ]:
                    a[name][n0, v0] = np.einsum("vh,vhe->ve", w, paired[m])
                a["single_risk"][n0, v0] = np.einsum("vh,vhe->ve", mass, single[m])
    result = {}
    for m in MODES:
        for unit in ("pair", "anchor"):
            policies = dict(base)
            for name, score in scores[m].items():
                assert np.isfinite(score).all()
                policies[name] = win(score, tie_controls.get(name, C))
            fixed = dev["fixed"][m, unit]
            # If no dev error, choose uniformly among tied fixed operations.
            policies["dev_best"] = np.broadcast_to(win(fixed), shape)
            policies["global_prior"] = win(C * fixed[None, None, None, :], C)
            policies["conditional_separation"] = win(C)
            result[m, unit] = policies
    return result


def ratio(k, n):
    return 100.0 * float(k) / int(n) if n else None


def evaluate_rows(devrows, testrows, z):
    assert set(x["source"] for x in devrows).isdisjoint(x["source"] for x in testrows)
    assert set(tuple(sorted(x["fields"][0])) for x in devrows).isdisjoint(
        tuple(sorted(x["fields"][0])) for x in testrows
    )
    dev = fit(devrows, z)
    test = current(testrows, z)
    p = joint(*test)
    d0, M, F = public(testrows)
    policies = choose(dev, p, d0, M, F)
    # No new model call for choice. Reveal the held-out probe results here.
    u = future(testrows, z, test)
    observed = observe(labels(testrows), M, F, p, u)
    events, valid, now, same, split = observed
    report = dict(
        sources=len(testrows),
        dev=len(devrows),
        scale=float(getattr(z, "scale", 1.0)),
        posterior_scale=dev["scale"],
        dev_events={},
        splits={},
        scores=[],
        contrasts=[],
        counts=[],
    )
    for (mode, unit), counts in dev["fixed"].items():
        report["dev_events"][mode + "_" + unit] = dict(zip(CF, map(int, counts)))
    for splitname in ["test"] + sorted(
        set(x.get("split", "test") for x in testrows) - {"test"}
    ):
        ix = np.array(
            [splitname == "test" or x.get("split") == splitname for x in testrows]
        )
        n = int(ix.sum())
        report["splits"][splitname] = dict(
            city_pairs=n,
            pairs=int(same[ix].size),
            same=int(same[ix].sum()),
            correct_pairs=int(valid[ix].sum()),
            anchors=int(now[ix].size),
            correct_anchors=int(now[ix].sum()),
        )
        # City-pair bootstrap, clustered across candidate schedules and partner states.
        boots = (
            np.random.default_rng(380925)
            .multinomial(n, np.ones(n) / n, size=2500)
            .astype(float)
        )
        for (mode, unit), pols in policies.items():
            valid_mask = valid if unit == "pair" else now
            eligible = int(valid_mask[ix].sum())
            obs = events[mode][unit]
            cases = {"actual": obs}
            if mode == "english":
                cases["english_only"] = obs & ~events["symbolic"][unit]
                if unit == "pair":
                    cases["separation"] = split
            for goal, flags in cases.items():
                local = dict(split=splitname, mode=mode, unit=unit, goal=goal)
                den = flags[ix].any(-1).sum((1, 2))
                hit = {}
                available = int(same[ix].sum()) if goal == "separation" else eligible
                for method, w in pols.items():
                    if goal == "separation" and method not in (
                        "uniform",
                        "schedule",
                        "posterior_sum",
                        "posterior_product",
                        "paired_risk",
                        "conditional_separation",
                        "dev_best",
                    ):
                        continue
                    sel = (
                        (w[ix][:, :, I, :] + w[ix][:, :, J, :]) * 0.5
                        if unit == "pair"
                        else w[ix]
                    )
                    assert np.allclose(sel.sum(-1), 1)
                    wins = hit[method] = (sel * flags[ix]).sum((1, 2, 3))
                    assert np.all(wins <= den + 1.0e-8)
                    report["scores"].append(
                        dict(
                            **local,
                            policy=method,
                            eligible=available,
                            detectable=int(den.sum()),
                            hits=float(wins.sum()),
                            recall=ratio(wins.sum(), den.sum()),
                            per100=ratio(wins.sum(), available),
                        )
                    )
                if goal != "actual":
                    continue
                primary = "paired_risk" if unit == "pair" else "single_risk"
                controls = [
                    "dev_best",
                    "global_prior",
                    "posterior_sum",
                    "schedule",
                    "uniform",
                    "conditional_separation",
                    "without_uncertainty",
                    "without_calibration",
                ]
                if unit == "anchor":
                    controls = controls[:6]
                pairs = np.stack([hit[primary] - hit[k] for k in controls], axis=1)
                B = boots @ den
                if den.sum():
                    res = 100 * (boots @ pairs)[B > 0] / B[B > 0, None]
                    for j, k in enumerate(controls):
                        low, high = np.quantile(res[:, j], [0.025, 0.975])
                        report["contrasts"].append(
                            dict(
                                **local,
                                policy=primary,
                                baseline=k,
                                gain=ratio(pairs[:, j].sum(), den.sum()),
                                lower=float(low),
                                upper=float(high),
                                clusters=int((den > 0).sum()),
                            )
                        )
                if splitname == "test":
                    for j, r in enumerate(testrows):
                        report["counts"].append(
                            dict(
                                **local,
                                source=r["source"],
                                n=int(den[j]),
                                hit={k: float(v[j]) for k, v in hit.items()},
                            )
                        )
    return report


def evaluate(ctx, z):
    rows = ctx["cf"]
    assert ctx["seed"] == 380924 and len(rows) == 720
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] in ("matched", "shift")]
    assert len(dev) == 180 and len(test) == 540
    assert not set(ctx["city_dev"]).intersection(ctx["city_test"])
    assert all(
        set(r["fields"][0][0][5:].split(" to ")) <= set(ctx["city_dev"]) for r in dev
    )
    assert all(
        set(r["fields"][0][0][5:].split(" to ")) <= set(ctx["city_test"]) for r in test
    )
    return evaluate_rows(dev, test, z)
