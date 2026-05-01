# PakSentinel: NLP System for Misinformation Detection
**Technical Report & Assignment Documentation**

## Overview
This document serves as the comprehensive technical report for the PakSentinel project, detailing the development of an end-to-end Natural Language Processing (NLP) pipeline designed to classify news articles as `real`, `fake`, or `satire`. The system spans from raw data ingestion and feature engineering to machine learning model development, MLFlow tracking, and a containerized FastAPI deployment.

---

## Task 1: Data Sourcing & Reliability
The project began by establishing a robust dataset. We ingested data across three distinct classes:
- **Real News:** Sourced from reliable APIs and datasets (e.g., NewsAPI, curated HuggingFace datasets).
- **Fake News:** Aggregated from established Kaggle misinformation datasets.
- **Satire:** Collected from known satirical sources (e.g., The Onion datasets) to challenge the model's understanding of nuance.

The datasets were merged, deduplicated, and mapped to a unified schema (`text`, `label`, `source_dataset`) resulting in the `task1_final_dataset.csv` artifact. 

---

## Task 2: Data Storage Architecture
To ensure reproducibility and data integrity, a modular `DataLakeManager` was designed. 
- **Layers:** Data flows strictly from `raw` (immutable initial ingest) to `processed` (cleaned texts) to `embedded` (vectorized matrices).
- **Versioning:** Files are timestamped to prevent destructive overwrites, mimicking Delta Lake architecture on a local filesystem.
- **Access Control:** The architecture enforces read-only access mechanisms for raw data.

---

## Task 3: NLP Processing Pipeline
The core text preprocessing pipeline was developed and rigorously audited.
1. **Cleaning:** Removed HTML, URLs, `@mentions`, emojis, and normalized whitespace. A manual audit of 200 random samples (`cleaning_noise_audit_200.csv`) verified the cleaning robustness.
2. **Tokenization:** Compared NLTK, spaCy, and custom Regex tokenizers. Regex was ultimately selected for its speed and ability to handle specific contraction splits and out-of-vocabulary anomalies natively.
3. **Stopwords:** Tested default NLTK stopwords against a custom domain-specific stopword list (adding words like "said", "news", "breaking" while preserving semantic negations like "not" and "never"). 
4. **Normalization:** Porter Stemming and WordNet Lemmatization were evaluated.
5. **Feature Extraction:** Both Bag of Words (BoW) and TF-IDF matrices were constructed, mapping out the top discriminative terms per class. Word2Vec (CBOW & Skip-gram) models were trained and visualized using t-SNE.

**Deliverable 6: t-SNE Word2Vec Visualization**
![t-SNE Word2Vec Visualization](./task_3_nlp_processing_pipeline/artifacts/figures/task3_word2vec_tsne.png)

---

## Task 4: N-Gram Language Models
We implemented custom N-Gram models (Unigram, Bigram, and Trigram) strictly from scratch (without scikit-learn or NLTK's model builders).
- **Smoothing:** A custom Kneser-Ney smoothing algorithm was implemented to handle unseen n-grams gracefully without zero-probability errors.
- **Perplexity:** The language models evaluated the generative perplexity of the `fake` and `real` text distributions, validating their probabilistic distributions.

---

## Task 5: Machine Learning Models
Machine learning algorithms were utilized to classify the vectorized data.
1. **Custom Naive Bayes:** Developed `MultinomialNaiveBayes` from scratch operating purely in log-space. An alpha sensitivity analysis confirmed that `alpha=0.5` yielded the optimal F1 score (0.787 on BoW features). Misclassified samples (such as satire mimicking real news vocabulary) were extracted and categorized manually.
2. **Logistic Regression:** Trained using TF-IDF features with L1, L2, and ElasticNet regularizations. L2 regularization effectively distributed weights among highly correlated journalistic terms, addressing conditional independence flaws inherent to Naive Bayes.
3. **Polynomial LR:** Used PCA to reduce the TF-IDF matrix to 2D, and applied polynomial feature expansions (degrees 1-3). Visualizing the decision boundaries highlighted that while degree 2 improved fitting slightly, a high-dimensional TF-IDF polynomial expansion explodes computationally (reaching >50M features), suggesting an RBF-Kernel SVM as a more practical non-linear alternative.

**Deliverable 8: Confusion Matrices and ROC Curves**
![Logistic Regression ROC Curves](./task_5_machine_learning_models/artifacts/lr_roc_curves.png)
![Best Naive Bayes Confusion Matrix](./task_6_mlflow_experiment_tracking/artifacts/cm_Best_Naive_Bayes.png)
![Best Logistic Regression Confusion Matrix](./task_6_mlflow_experiment_tracking/artifacts/cm_Best_Logistic_Regression.png)

---

## Task 6: MLFlow Experiment Tracking
To maintain strict algorithmic provenance, MLFlow was integrated locally.
- **Ablation Study:** 6 distinct preprocessing configurations (varying stopwords, token lengths, max features, and normalization methods) were logged as separate runs under a `Preprocessing Ablation` group. 
- **Tracking:** Every run tracked relevant parameters, metrics (Accuracy, F1, ROC-AUC), and artifacts (Confusion Matrices, ROC Curves, TF-IDF Vocabularies, and Classification Reports).
- **Model Registry & Promotion:** The highest-performing model was dynamically identified and pushed to the MLFlow Model Registry (`PakSentinel_Classifier`). The script includes an automated deployment check: models transition from Staging to Production *only* if they exceed the incumbent Production model's F1 score by > 1%. A parallel coordinates plot was generated summarizing the ablation results.

**Deliverable 7: Preprocessing Ablation Parallel Coordinates Plot**
![Parallel Coordinates Plot](./task_6_mlflow_experiment_tracking/artifacts/ablation_parallel_coords.png)

**Deliverable 5: MLFlow Screenshots (Placeholders)**
> **Note to User:** Please replace the following placeholders with 15 actual screenshots taken from the MLFlow UI.
1. ![MLFlow Screenshot 1 - Dashboard](placeholder.png)
2. ![MLFlow Screenshot 2 - Run Details](placeholder.png)
3. ![MLFlow Screenshot 3 - Metrics Compare](placeholder.png)
*(...add 12 more screenshots...)*

---

## Task 7: FastAPI Inference System
The deployed production model was wrapped in a highly-optimized FastAPI inference gateway designed for scale and robustness.

### API Endpoints
- `GET /health`: Returns model name, version, stage, F1 score, and load timestamp.
- `POST /preprocess`: Accepts raw text and boolean flags; returns tokens, removed stopwords, and processing time.
- `POST /classify`: Returns prediction, confidence, probabilities, and **top contributing features** computed by applying the TF-IDF vector against the Logistic Regression coefficients.
- `POST /classify/batch`: Accepts up to 100 texts for batch processing, returning results in under 500ms.
- `POST /retrieve/similar`: Returns top-k similar fact-checked claims using cosine similarity against the historical dataset.
- `GET /model/performance`: Fetches live metrics and version history from the MLFlow client.

### Production Enhancements
- **Lifespan Management:** To avoid extreme latency spikes, the API utilizes a modern `@asynccontextmanager` lifespan. Upon startup, it reaches into the MLFlow registry, pulls down the active Production model, reconstructs the `TfidfVectorizer` from the cached Task 6 JSON vocabulary, and pins them in memory alongside the historical dataset matrix.
- **Pydantic Validation:** The endpoints enforce strict schema definitions. `TextPayload` inputs are hard-capped between 10 and 10,000 characters, and custom `@field_validator` hooks dynamically reject strings containing exclusively HTML tags.
- **Rate Limiting:** Integrated `slowapi` to restrict `/classify` to 100 requests/minute and `/classify/batch` to 10 requests/minute to prevent abuse.
- **Logging:** All requests pass through a custom middleware capturing execution time (flagging >200ms requests as `WARNING`). Logs are written to both the console and a `RotatingFileHandler` (`api_requests.log`) capped at 5MB with 3 backups.
- **Test Suite:** Developed a comprehensive `pytest` and `httpx` test suite (`test_api.py`) covering all endpoints, edge cases (e.g. invalid HTML), and strict latency assertions (`<100ms` per request, `<200ms` per batch).
- **Dockerization:** The FastAPI app and the MLFlow tracking server are combined in a single `docker-compose.yml`, allowing the entire inference system to be spun up port-mapped natively across operating systems.

---
**End of Report.**
