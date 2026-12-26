"""Check every cell of the manuscript count table against the model-level scores."""

import csv
import unittest

from track2ask.evaluate import INPUT_ROOT, MODELS


class TestA1(unittest.TestCase):
    def test_model_counts(self):
        with (INPUT_ROOT / "results/by_model.csv").open(encoding="utf8") as f:
            counts = {
                (r["model"], r["archive_group"], r["metric"]): int(r["correct"])
                for r in csv.DictReader(f)
            }
        with (INPUT_ROOT / "results/A1.csv").open(encoding="utf8") as f:
            table = list(csv.reader(f))[1:]
        self.assertEqual(len(table), len(MODELS))
        for model, row in zip(MODELS, table):
            with self.subTest(model=model):
                expected = [
                    counts[model, "marked_" + method, "decision"]
                    for method in ("history", "history_cues", "state_no_cues", "state")
                ]
                expected.extend(
                    counts[model, "marked_state", metric]
                    for metric in ("strict", "ab_decision", "ab_strict", "ac_flip")
                )
                self.assertEqual(list(map(int, row[1:])), expected)
