"""A deterministic illustration of two-view clarification with supplied edit scores."""

import numpy as np

from track2ask.paired import ask, projection
from track2ask.updates import joint, propagate


def decide(reverse_route):
    # Start at trip 0, then reverse direction and change date.
    edits = np.array([[[1.0, 1.0]] + [[reverse_route, 0.95]] * 4])
    posterior = propagate(joint(edits), np.array([0]))[0]
    # Rows: S to L (Mar 4, Mar 25), L to S (Mar 4, Mar 25).
    # Columns: A, B, C. 0 means served, 1 means not served.
    # Two views have different middle cars, C and A.
    schedule = [[0, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1]]
    order = np.array([[[1, 2], [2, 0], [0, 1]]])
    # The target is used only for scoring. Decisions depend on the posterior.
    _, pred, _ = projection(
        [dict(codes=schedule, target=3)], order, order, {"sit": posterior}
    )
    return int(pred["sit"][0, 1])


if __name__ == "__main__":
    for description, p in [
        ("Undo both changes", 0.95),
        ("Keep the reversed route and restore the date", 0.05),
    ]:
        code = decide(p)
        print(
            description,
            ("YY", "YN", "NY", "NN")[code],
            "Ask which view" if ask(code) else "Answer directly",
        )
