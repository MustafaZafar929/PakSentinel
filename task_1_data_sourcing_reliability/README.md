# Task 1 - Data Sourcing and Reliability Assessment

This task folder builds a combined misinformation dataset from:
- `LIAR_DATASET`
- `ISOTFAKENEWS`
- `FAKENEWSNET`

## Run

From repository root:

```bash
python task_1_data_sourcing_reliability/code/build_task1_dataset.py
```

## Outputs

Generated under `task_1_data_sourcing_reliability/artifacts`:
- `combined_dataset_before_sampling.csv`
- `task1_final_dataset.csv`
- `data_reliability_scorecard.csv`
- `task1_data_profile.json`

## Important Note

Current 3-class mapping uses LIAR's `half-true` as a weak proxy for `satire`.
For final submission, replace this with a genuine satire source or clearly justify
the proxy decision in your report.
