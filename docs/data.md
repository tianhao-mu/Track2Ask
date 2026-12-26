# Data guide

## Evaluation inputs

This package includes the prediction records produced by our evaluation runs, with file integrity verified against [SHA256SUMS](../data/SHA256SUMS). The evaluator verifies the checksums and recomputes all reported metrics and tables directly from these records.

The task combines travel information from Schema-Guided Dialogue with simulated Griffin views. The main test uses both drone–drone and drone–ground pairs. Images, original dialogue inputs and model checkpoints are outside this evaluation package.

## Prediction records

[archived-items.csv.gz](../data/archived-items.csv.gz) holds 976,320 records across methods, models and test conditions. A sample can appear in many records. The four columns on the left of the CSV form a unique key.

| Field | Meaning |
|---|---|
| archive_group | Test condition and method |
| model | Backbone ID |
| row_index | Zero-based index within this group and model |
| position_index | Zero-based position in a row of three |
| gold_code | Ordered gold replies |
| prediction_code | Ordered predicted replies, or −1 for an invalid prediction |

The codes are 0 = yes/yes, 1 = yes/no, 2 = no/yes and 3 = no/no. Codes 1 and 2 require clarification. A reversed reply pair can give the right decision and still fail strict scoring. An invalid prediction always fails, including when the correct action is to answer directly.

Read the first few rows without unpacking the archive on disk.

```python
import csv, gzip, itertools
with gzip.open("data/archived-items.csv.gz", "rt", encoding="utf-8") as f:
    for item in itertools.islice(csv.DictReader(f), 3):
        print(item)
```

## Group layout

- `marked_*` and `unmarked_*` use 480 records, each with three dialogues and three positions. For each record, consecutive rows A and B express the same request. C changes one field. Positions correspond to left, middle and right. The marked test includes failures to detect markers.
- `matched_*` and `independent_*` compare wording for 600 requests at three vehicle pairs per model.
- `testpair_*` contains 600 pairs of histories at three vehicle pairs. Consecutive rows form a pair. The pair index modulo four identifies initial direction, initial date, city order or date order. Only the 1,034 cases per model with a changed gold decision enter history-flip accuracy.
- `turn_{2,4,6,8}_*` contains 900 cases per model and turn. Recover the original flat index as `3 * row_index + position_index`.

A suffix of `history` denotes Full History. `history_cues` adds lexical evidence. `state` denotes SIT, `state_no_cues` removes its lexical features and `edit_cal640` is the field-edit comparison. `full` supplies both earlier utterances, `initial` supplies the opening request and `decision_memory` selects history by decision loss. In the turn tests, `memory` denotes Retrieved.

| ID | Backbone |
|---|---|
| q8 / q4 | Qwen3-VL-8B / 4B |
| iv8 / iv4 | InternVL3.5-8B / 4B |
| idefics | Idefics3-8B |
| smol | SmolVLM2-2.2B |
| q14 | Separate Qwen3-14B comparison, only in marked_edit_14 |

## Method identifiers

| Group suffix | Method |
|---|---|
| `direct_action` / `direct` | Direct Action / Vehicle QA |
| `rule` / `retrieval` | Rules / Retrieval |
| `structured` / `lora_edit` | Structured Extraction / LoRA-DST |
| `overwrite_cal640` / `hard0` | Overwrite / Diable-style |
| `diable_cal640` / `edit_cal640` | Soft joint edits / SIT field edits |
| `intent_memory` / `decision_memory` | Intent-based / decision-based history selection |

The group names follow the stored prediction keys. [Table generation](../track2ask/tables.py) maps them to display names.

## Scoring

The evaluator pools counts before rounding. The six main models have equal denominators. AB scores require both paraphrases to be correct on the same position. AC scores include only positions where the gold action flips, 508 per model. The `strict` metrics require the full ordered pair. The evaluator produces both per-model and pooled counts.

[tcp-cluster-counts.json.gz](../data/tcp-cluster-counts.json.gz) records English paired probes on 540 held-out city pairs per model. The denominator counts pairs with an error detectable by at least one edit. Tied choices receive fractional credit. The final row averages the six model-level recalls and gains. [bootstrap-5000.npz](../data/bootstrap-5000.npz) stores 5,000 paired differences per contrast. The reported endpoints are their 2.5th and 97.5th percentiles in percentage points.

## Calling the method code

The tracker takes precomputed scores. For four states, the route and date bits have values 2 and 1. `updates.joint` converts route and date switch probabilities into transition probabilities. `updates.propagate` takes an array of shape (batch, 5, 4), with the first update followed by the four possible second updates. `paired.projection` pools reply probabilities for each vehicle pair. See [demo.py](../demo.py) for a minimal example.

The higher-level `tracker.evaluate` requires a dialogue context, a score cache with `orders(query_id)` and a scale, and optional per-view marker predictions. The three-date probe module uses six states. Its `replay_risk` uses development trajectories, and `choose` selects a probe before any test follow-up is scored. The bundled prediction codes alone cannot recover these upstream inputs.
