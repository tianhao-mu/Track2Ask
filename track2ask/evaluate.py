"""Recompute the archived experiment results from item-level predictions."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from itertools import groupby
from pathlib import Path

import numpy as np

from .paired import ask
from .tables import paper_tables

ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = Path(os.environ.get("TRACK2ASK_ROOT", ROOT))
MODELS = ("q8", "q4", "iv8", "iv4", "idefics", "smol")
HISTORY = ("initial_direction", "initial_date", "city_order", "date_order")
LENGTHS = dict(
    marked=4320, unmarked=4320, matched=1800, independent=1800, testpair=3600, turn=900
)


def check_data(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")


def predictions(path):
    """Load one method at a time. Positions and row numbers are zero based."""
    references = {}
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != [
            "archive_group",
            "model",
            "row_index",
            "position_index",
            "gold_code",
            "prediction_code",
        ]:
            raise ValueError("Unexpected prediction schema")
        for name, rows in groupby(reader, key=lambda r: r[0]):
            test = name.split("_", 1)[0]
            if name in seen:
                raise ValueError(f"Non-contiguous experiment {name}")
            seen.add(name)
            models = ("q14",) if name == "marked_edit_14" else MODELS
            ref = name.rsplit("_", 1)[0] if test == "turn" else test
            arrays = []
            for model, block in groupby(rows, key=lambda r: r[1]):
                if len(arrays) >= len(models) or model != models[len(arrays)]:
                    raise ValueError(f"Model order mismatch in {name}")
                a = np.array([r[2:] for r in block], dtype=np.int32)
                idx = np.arange(LENGTHS[test])
                if a.shape != (len(idx), 4) or not np.array_equal(
                    a[:, :2], np.stack(divmod(idx, 3), axis=1)
                ):
                    raise ValueError(f"Missing or misordered items in {name}/{model}")
                y = a[:, 2].reshape(-1, 3)
                if not np.array_equal(references.setdefault(ref, y), y):
                    raise ValueError(f"Inconsistent answer keys for {name}/{model}")
                if y.min() < 0 or a[:, 3].min() < -1 or a[:, 2:].max() > 3:
                    raise ValueError("Unknown reply code")
                arrays.append(a[:, 3].reshape(-1, 3))
            if len(arrays) != len(models):
                raise ValueError(f"Missing model in {name}")
            yield name, models, y, np.stack(arrays)


def score(name, y, x):
    """Return boolean outcomes. Invalid predictions stay in the denominator."""
    correct = (x >= 0) & (ask(x) == ask(y))
    strict = x == y
    results = {"decision": correct, "strict": strict}
    if name.startswith("marked_"):
        if not np.array_equal(y[::3], y[1::3]):
            raise ValueError("Paraphrase targets differ")
        changed = ask(y[::3]) != ask(y[2::3])
        results.update(
            ab_decision=correct[:, ::3] & correct[:, 1::3],
            ab_strict=strict[:, ::3] & strict[:, 1::3],
            ac_flip=(correct[:, ::3] & correct[:, 2::3])[:, changed],
        )
    if name.startswith("testpair_"):
        changed = ask(y[::2]) != ask(y[1::2])
        both = correct[:, ::2] & correct[:, 1::2]
        results["history_flip"] = both[:, changed]
        for i, condition in enumerate(HISTORY):
            subset = changed & ((np.arange(len(changed)) % 4 == i)[:, None])
            results[condition] = both[:, subset]
    return results


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def prediction_tables(data, out):
    counts = []
    pooled = []
    total = 0
    for key, models, y, x in predictions(data / "archived-items.csv.gz"):
        total += x.size
        for metric, hits in score(key, y, x).items():
            for m, values in zip(models, hits):
                counts.append(
                    [
                        key,
                        m,
                        metric,
                        values.sum(),
                        values.size,
                        f"{100 * values.mean():.2f}",
                    ]
                )
            pooled.append(
                [key, metric, hits.sum(), hits.size, f"{100 * hits.mean():.2f}"]
            )
    if total != 976320:
        raise ValueError(f"Expected 976320 prediction records, got {total}")
    header = ["metric", "correct", "total", "percent"]
    write(out / "by_model.csv", ["archive_group", "model", *header], counts)
    write(out / "pooled.csv", ["archive_group", *header], pooled)
    return total


def probe_table(data, out):
    policies = ["dev_best", "posterior_sum", "global_prior", "paired_risk"]
    with gzip.open(data / "tcp-cluster-counts.json.gz", "rt", encoding="utf8") as f:
        clusters = json.load(f)
    rows = []
    rates = []
    for model in MODELS:
        rows_m = clusters[model]
        if [r["source"] for r in rows_m] != list(range(180, 720)):
            raise ValueError(f"Missing test cluster for {model}")
        n = sum(r["n"] for r in rows_m)
        scores = [100 * sum(r["hit"][p] for r in rows_m) / n for p in policies]
        rates.append(scores + [scores[-1] - scores[-2]])
        rows.append([model, n, *[f"{v:.2f}" for v in rates[-1]]])
    rows.append(["mean", "", *[f"{v:.2f}" for v in np.mean(rates, axis=0)]])
    write(
        out / "tcp.csv",
        [
            "model",
            "detectable",
            "best_fixed",
            "maximum_coverage",
            "global_risk",
            "tcp",
            "gain_pp",
        ],
        rows,
    )


def intervals(data, out):
    rows = []
    with np.load(data / "bootstrap-5000.npz", allow_pickle=False) as boot:
        for name in boot.files:
            sample = boot[name]
            if sample.shape != (5000,) or not np.isfinite(sample).all():
                raise ValueError(f"Invalid draws for {name}")
            lo, hi = np.percentile(sample, [2.5, 97.5])
            rows.append([name, len(sample), f"{lo:.2f}", f"{hi:.2f}"])
    write(out / "intervals.csv", ["contrast", "draws", "lower_pp", "upper_pp"], rows)


def evaluate(out, data=None):
    data = INPUT_ROOT / "data" if data is None else Path(data)
    check_data(data)
    out.mkdir(parents=True, exist_ok=True)
    n = prediction_tables(data, out)
    paper_tables(out, write)
    probe_table(data, out)
    intervals(data, out)
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "archive")
    parser.add_argument("--data", type=Path, default=INPUT_ROOT / "data")
    args = parser.parse_args()
    if not (args.data / "SHA256SUMS").is_file():
        parser.error("Pass --data with the input directory containing SHA256SUMS.")
    total = evaluate(args.out, args.data)
    print(f"Processed {total:,} predictions. Wrote results to {args.out}")
