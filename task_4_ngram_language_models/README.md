# Task 4 - N-Gram Language Models

Run:

```bash
python task_4_ngram_language_models/code/run_task4_ngram.py
```

Input:
- `task_1_data_sourcing_reliability/artifacts/task1_final_dataset.csv`

Outputs:
- `artifacts/ngram_unique_counts.json`
- `artifacts/top_20_ngrams_per_class.json`
- `artifacts/perplexity_predictions_1gram.csv`
- `artifacts/perplexity_predictions_2gram.csv`
- `artifacts/perplexity_predictions_3gram.csv`
- `artifacts/task4_metrics.json`

Notes:
- Builds separate LMs for `real` and `fake`.
- Uses perplexity-based classification on 100 held-out samples.
- Trigram model uses Kneser-Ney smoothing implemented from scratch.
