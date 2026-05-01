# MLFlow Experiment Hierarchy

As required by Task 6, here is the diagram illustrating the MLFlow experiment hierarchy and run groups for the `PakSentinel` project.

```mermaid
graph TD
    A[MLFlow Tracking Server] --> B[Experiment: PakSentinel_NLP]
    
    B --> C[Run Group: Preprocessing Ablation]
    C --> C1[Run: Config 1 Default]
    C --> C2[Run: Config 2 Custom Stopwords]
    C --> C3[Run: Config 3 Stemming]
    C --> C4[Run: Config 4 Lemmatization]
    C --> C5[Run: Config 5 Min Token Len]
    C --> C6[Run: Config 6 TF-IDF Max Features]
    
    B --> D[Run Group: Feature Comparison]
    D --> D1[Run: BoW]
    D --> D2[Run: TF-IDF Standard]
    D --> D3[Run: Word2Vec CBOW]
    D --> D4[Run: Word2Vec Skip-gram]
    D --> D5[Run: Concat TF-IDF + W2V]
    
    B --> E[Run Group: Model Comparison]
    E --> E1[Run: Naive Bayes]
    E --> E2[Run: Logistic Regression L1]
    E --> E3[Run: Logistic Regression L2]
    E --> E4[Run: Polynomial LR]

    subgraph Logging per Run
    L1[Parameters: dataset, train/test size, tokenizer, stopword list, normalization, vectorizer, model]
    L2[Metrics: accuracy, precision, recall, F1, weighted F1, ROC-AUC, training time]
    L3[Artifacts: confusion matrix, ROC curve, TF-IDF vocabulary, classification report]
    end
    
    C1 -. logs .-> L1
    D1 -. logs .-> L1
    E1 -. logs .-> L1
```

## Description
- **Experiment Name:** `PakSentinel_NLP` serves as the top-level container for all runs related to this assignment.
- **Run Groups (Tags):** We use tags (`run_group`) to logically organize runs into `Preprocessing Ablation`, `Feature Comparison`, and `Model Comparison` as requested.
- **Logging:** Each run records the specified parameters, metrics, and artifacts to enable full reproducibility and comparison.
- **Model Registry:** The best performing model from the comparisons will be transitioned between stages (`None` -> `Staging` -> `Production`) based on automated evaluation logic (e.g. F1-weighted score > 1% improvement).
