# Track2Ask

**Enabling Vision-Language Drone Agents to Decide When to Ask**

English · [中文](README_zh.md) · [Evaluation](docs/evaluation.md) · [Data](docs/data.md) · [Reproducibility](docs/reproducibility.md)

A passenger asks, *“Can I take the shuttle in the middle?”* Two camera views put different shuttles in the middle. If neither shuttle serves the requested trip, the agent can say **no** immediately. If only one does, the agent needs to ask **which view** the passenger means.

A single change of date can switch the right action even when the images stay the same. Track2Ask follows the passenger’s revisions and checks whether the two views lead to different answers.

![Track2Ask tracks a shared trip across two camera views, tests paired dialogues and selects a follow-up probe.](assets/framework.png)

## How it works

| Component | Question | Implementation |
|---|---|---|
| Shared Intent Tracker (SIT) | Given the revised trip, would the answer change across views? | [Tracker](track2ask/tracker.py) · [Updates](track2ask/updates.py) |
| Paired Dialogue Evaluation (PDE) | Does the agent stay correct across paraphrases and respond to a change of plan? | [Paired scoring](track2ask/paired.py) · [Metrics](track2ask/evaluate.py) |
| Targeted Counterfactual Probing (TCP) | Which single follow-up edit is most likely to reveal a misunderstanding? | [Probe selection](track2ask/probes.py) |

SIT makes the decision during the dialogue. PDE and TCP test the agent offline. The [worked examples](docs/evaluation.md) follow the same two vehicles through both possible decisions.

## Quick start

Use Python 3.11 or newer. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m track2ask.evaluate --data data --out runs/evaluation
python -m unittest discover -s tests -v
```

The demo uses illustrative edit probabilities. It prints `NY` when the agent should ask and `NN` when it can answer directly. The evaluator reads the included prediction records on CPU and writes seven CSV files to `runs/evaluation/`. The tests compare those outputs with the [reference tables](results/).

## Results

The main test covers 480 travel records, three dialogue variants and three positions per record. Each of the six models answers 4,320 items. **Flip** counts a pair as correct only if the agent chooses the right action on both sides of a required switch.

| Method | Decision (%) | Strict (%) | Paired decision (%) | Flip (%) |
|---|---:|---:|---:|---:|
| Full History | 85.31 | 71.30 | 78.36 | 46.33 |
| Full History + Cues | 89.04 | 80.75 | 81.33 | 64.50 |
| Structured Extraction | 83.23 | 66.81 | 77.08 | 35.76 |
| LoRA-DST | 91.04 | 83.85 | 85.23 | 70.57 |
| **Track2Ask (SIT)** | **94.84** | **91.98** | **91.96** | **86.12** |

SIT improves decision accuracy by **9.53 percentage points** over Full History. On the 508 pairs per model that require a switch between asking and answering, the gain is **39.79 points**.

[All baselines and ablations](results/main.csv) · [Wording and history tests](results/transfer.csv) · [Per-model counts](results/A1.csv)

### Detecting hidden errors

The separate six-state test supplies vehicle identities and allows one follow-up edit. Error recall measures the share of detectable errors exposed by that edit.

| Probe strategy | Mean error recall (%) |
|---|---:|
| Best Fixed | 58.08 |
| Maximum Coverage | 77.96 |
| Global Risk | 79.02 |
| **TCP** | **83.33** |

TCP improves recall by **4.31 percentage points** over Global Risk. See [results by model](results/tcp.csv) and [paired intervals](results/intervals.csv).

## Data and scope

The task combines Griffin traffic scenes with travel information from Schema-Guided Dialogue, scripted revisions and synthetic schedules. The [data guide](docs/data.md) describes the inputs, model IDs and scoring conventions.

This repository includes the decision modules and evaluation of saved predictions. Generating new model outputs requires the original task inputs, model checkpoints and inference setup.

[Changelog](CHANGELOG.md)
