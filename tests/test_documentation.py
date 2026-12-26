"""Keep the results shown on both homepages in sync with the CSV tables."""

import csv
import re
import unittest

from track2ask.evaluate import ROOT


class TestDocumentation(unittest.TestCase):
    def test_links(self):
        for path in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
            text = path.read_text(encoding="utf-8")
            for link in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"', text):
                name = link[0] or link[1]
                if not name.startswith(("https://", "http://", "#")):
                    self.assertTrue(
                        (path.parent / name).exists(), f"{path.name}: {name}"
                    )

    def test_readme_tables(self):
        with (ROOT / "results/main.csv").open(encoding="utf-8") as f:
            main = {r["Method"]: r for r in csv.DictReader(f)}
        with (ROOT / "results/tcp.csv").open(encoding="utf-8") as f:
            mean = next(r for r in csv.DictReader(f) if r["model"] == "mean")
        methods = [
            "Full history",
            "Full history + cues",
            "Structured Extraction",
            "LoRA-DST",
            "SIT",
        ]
        metrics = ["Decision", "Strict", "Paraphrase decision", "Flip decision"]
        expected = [[main[m][k] for k in metrics] for m in methods]
        expected.extend(
            [
                [mean[k]]
                for k in ("best_fixed", "maximum_coverage", "global_risk", "tcp")
            ]
        )
        for filename in ("README.md", "README_zh.md"):
            rows = []
            for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
                if line.startswith("|"):
                    values = re.findall(r"\b\d+\.\d{2}\b", line)
                    if values:
                        rows.append(values)
            self.assertEqual(rows, expected, filename)
