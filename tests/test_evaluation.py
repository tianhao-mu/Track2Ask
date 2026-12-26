import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo import decide
from track2ask import probes, tracker, updates
from track2ask.evaluate import INPUT_ROOT, check_data, evaluate, predictions, score


class TestDecision(unittest.TestCase):
    def test_ordered_replies(self):
        self.assertEqual(decide(0.95), 2)
        self.assertEqual(decide(0.05), 3)

    def test_invalid_and_reversed(self):
        y = np.array([[3, 1, 0]])
        x = np.array([[[-1, 2, 0]]])
        outcomes = score("independent_history", y, x)
        self.assertEqual(outcomes["decision"].sum(), 2)
        self.assertEqual(outcomes["strict"].sum(), 1)

    def test_shared_intent(self):
        # Different trips with the same reply jointly outweigh a single rival trip.
        p = np.array([[[0.29, 0.28, 0.40, 0.03]]])
        table = np.array([[[1, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]]])
        pooled = tracker.project(p, table)
        np.testing.assert_allclose(pooled[0, 0, 0], [0, 0.40, 0.03, 0.57])
        self.assertEqual(pooled[0, 0, 0].argmax(), 3)

    def test_fit_edit(self):
        x = np.array([[-2], [-1], [1], [2]])
        fit = updates.fit(x, np.array([0, 0, 1, 1]))
        self.assertTrue(np.all(np.diff(updates.apply(x, fit)) > 0))

    def test_branch_weights(self):
        prior = np.array([[0.1, 0.2, 0.3, 0.4]])
        np.testing.assert_allclose(
            tracker.rollout(prior, np.zeros((1, 1, 4, 2)), 0)[:, 0], prior
        )

    def test_probe_ties(self):
        weights = probes.win(np.array([[2.0, 2.0, 1.0]]), np.array([[1.0, 1.0, 3.0]]))
        np.testing.assert_allclose(weights, [[0.5, 0.5, 0.0]])

    def test_probe_schedule(self):
        rows = [{"initial": [0, 1], "table": [([0], [1]), ([1], [0, 1]), ([0], [2])]}]
        day, table, maps = probes.public(rows)
        self.assertEqual(day.tolist(), [1])
        np.testing.assert_array_equal(maps[:, :, 0], table[:, :, [3, 4, 5, 0, 1, 2]])
        np.testing.assert_array_equal(maps[:, :, 3], table[:, :, [1, 1, 1, 4, 4, 4]])
        dev = {
            "d0": day,
            "P": np.eye(6)[None, :, :],
            "U": np.eye(6)[
                np.stack(
                    [
                        [3, 4, 5, 0, 1, 2],
                        [1, 2, 0, 4, 5, 3],
                        [2, 0, 1, 5, 3, 4],
                        [1, 1, 1, 4, 4, 4],
                    ],
                    axis=1,
                )
            ][None, ...],
        }
        risk = probes.replay_risk(dev, 1, table[0, 0], maps[0, 0])[0]
        self.assertTrue(np.all(risk == 0))

    def test_paired_flip_requires_both(self):
        y = np.array([[0, 1, 3], [0, 1, 3], [1, 2, 1]])
        x = y[None].copy()
        x[0, 2, 0] = 0
        hits = score("marked_state", y, x)
        self.assertEqual(hits["ac_flip"].size, 2)
        self.assertEqual(hits["ac_flip"].sum(), 1)
        self.assertTrue(hits["ab_strict"].all())


class TestInput(unittest.TestCase):
    def test_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "SHA256SUMS").write_text("0" * 64 + "  sample")
            (path / "sample").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "checksum"):
                check_data(path)

    def test_reject_wrong_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.csv.gz"
            with gzip.open(path, "wt") as stream:
                stream.write("wrong,header")
            with self.assertRaisesRegex(ValueError, "schema"):
                list(predictions(path))


class TestArchive(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.assertEqual(evaluate(out), 976320)
            for filename in (
                "pooled.csv",
                "by_model.csv",
                "tcp.csv",
                "intervals.csv",
                "main.csv",
                "transfer.csv",
                "A1.csv",
            ):
                self.assertEqual(
                    (out / filename).read_bytes(),
                    (INPUT_ROOT / "results" / filename).read_bytes(),
                    filename,
                )
            with (out / "pooled.csv").open(encoding="utf8") as f:
                totals = {
                    (r["archive_group"], r["metric"]): int(r["total"])
                    for r in csv.DictReader(f)
                }
            self.assertEqual(totals["marked_state", "ac_flip"], 508 * 6)
            self.assertEqual(totals["testpair_full", "history_flip"], 1034 * 6)
