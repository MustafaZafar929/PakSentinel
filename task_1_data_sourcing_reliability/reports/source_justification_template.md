# Source Justification Draft (Task 1)

## 1) Selected Sources
- LIAR dataset
- ISOT Fake News dataset
- FakeNewsNet (PolitiFact + BuzzFeed content)

## 2) Why these sources (300+ words target)
- Discuss label quality and annotation process of each dataset.
- Discuss domain mismatch risk for Pakistan context.
- Discuss time recency and language style mismatch.
- Cite dataset bias literature and impact on generalization.
- Explain trade-off between scale and domain relevance.

## 3) Reliability Scorecard Interpretation
Reference: `artifacts/data_reliability_scorecard.csv`
- Explain each metric:
  - label credibility
  - recency
  - domain relevance to Pakistan
  - class balance
  - language consistency
- Explain why total score is not the sole criterion.

## 4) Dataset Quality Summary
Reference: `artifacts/task1_data_profile.json`
- Final sample size
- Class distribution
- Duplicate rate
- Source contribution proportions

## 5) Imbalance Handling Decision
- If class imbalance > 40%, justify SMOTE / undersampling / class-weighted loss.
- If balanced by stratified sampling, justify data retention trade-off.

## 6) Risks and Mitigations
- Cross-domain transfer limitations
- Weak satire labeling (if proxy is used)
- Potential label noise
- Plans for validation on local/Pakistan-specific examples
