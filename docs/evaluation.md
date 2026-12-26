# Evaluation guide

[English overview](../README.md) · [中文概览](../README_zh.md) · [Data and codes](data.md)

## 1. When does the view matter?

The middle vehicle is C in the first view and A in the second. Both travel from Sacramento to Las Vegas, but C runs on March 25 and A on March 4. After the first revision the passenger wants Las Vegas to Sacramento on March 25.

<p align="center"><img src="../assets/motivation.png" width="490" alt="Two views with different middle vehicles and two possible revisions"></p>

| Final revision | C | A | Action |
|---|---|---|---|
| Swap the cities back and restore March 4 | No | Yes | Ask which view |
| Keep the reversed route and restore March 4 | No | No | Answer no |

Run `python demo.py` to see both cases. The example supplies change probabilities directly. It keeps the views, schedule and first revision fixed.

### Shared Intent Tracker

The tracker scores a route change and a date change under each possible previous trip. The two binary fields yield four trips. For each trip, both vehicles are checked under **the same** route and date. This prevents uncertainty about the trip from being counted as disagreement between views.

The tracker adds the probabilities of all trips that yield each ordered reply pair. If the most likely pair contains different answers, it asks which view the user means. Otherwise it gives the shared answer.

[Field calibration](../track2ask/updates.py) · [Lexical features](../track2ask/rules.py) · [Tracking](../track2ask/tracker.py) · [Reply projection](../track2ask/paired.py)

## 2. Stability and sensitivity

![Paired dialogues A and B preserve the answer. C changes the trip and the required action.](../assets/paired_evaluation.png)

For each travel record, A and B are paraphrases. C changes a field of the final request. The cameras, referring position and vehicle schedule stay fixed.

| Measure | Success criterion | Denominator per model |
|---|---|---:|
| Decision | Correctly ask or answer | 4,320 |
| Strict | Predict the complete ordered reply pair | 4,320 |
| Paired decision | Correct action for both A and B | 1,440 |
| Paired strict | Correct ordered replies for both A and B | 1,440 |
| Flip decision | Correct action for both A and C when the gold action changes | 508 |

The marked test assigns three positions to each of three dialogues for 480 travel records. Invalid predictions remain in the denominator. Model averages and pooled rates coincide here because the six models share each denominator.

## 3. Detecting a hidden misunderstanding

Two possible trips can give the same answer now but require different actions after a later revision. A third date makes moving forward and backward distinct. The six-state probe task supplies vehicle identities and considers four edits. They reverse the route, advance the date, move back one date or restore the initial date.

TCP replays development trajectories against the current schedule. It ranks edits by estimated error risk, breaks risk ties by coverage and splits any remaining tie uniformly. It selects an edit before observing the user's alternative dialogue or the model's response to the follow-up.

In [tcp.csv](../results/tcp.csv), the denominator includes only pairs where at least one candidate edit reveals an error. The recall for each policy sums its hits over 540 test city pairs and divides by the detectable total for that model. A tied policy can receive fractional credit. The last row averages the six model recalls.

## 4. Run the evaluator

From the repository root, run

```bash
python -m track2ask.evaluate --data data --out runs/evaluation
python -m unittest discover -s tests -v
```

The first command writes a fresh set of CSVs. The second repeats the evaluation in a temporary directory and checks all seven files against the reference results.

| Output | Contents |
|---|---|
| [main.csv](../results/main.csv) | Table 2, baselines and ablations |
| [transfer.csv](../results/transfer.csv) | Table 3, wording, history and unmarked views |
| [A1.csv](../results/A1.csv) | Table A1, counts by backbone |
| [pooled.csv](../results/pooled.csv) | Pooled numerators, denominators and percentages |
| [by_model.csv](../results/by_model.csv) | The same fields for each model |
| [tcp.csv](../results/tcp.csv) | Table 4, probe recall and gains |
| [intervals.csv](../results/intervals.csv) | Percentile endpoints from the paired resampling draws |

The separate 14B control appears in the detailed outputs only. It is excluded from the six-model averages.
