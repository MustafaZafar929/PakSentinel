import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from naive_bayes import MultinomialNaiveBayes
from logistic_regression import train_lr_variants
from polynomial_lr import evaluate_polynomial_lr

def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"([!?.,]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def run_naive_bayes(X_train_bow, X_test_bow, X_train_tfidf, X_test_tfidf, y_train, y_test, X_test_raw, out_dir):
    print("Running Naive Bayes experiments...")
    # Alpha sensitivity
    alphas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
    results = []

    for alpha in alphas:
        # BoW
        clf_bow = MultinomialNaiveBayes(alpha=alpha)
        clf_bow.fit(X_train_bow, y_train)
        pred_bow = clf_bow.predict(X_test_bow)
        acc_bow = accuracy_score(y_test, pred_bow)
        f1_bow = f1_score(y_test, pred_bow, average='weighted')

        # TF-IDF
        clf_tfidf = MultinomialNaiveBayes(alpha=alpha)
        clf_tfidf.fit(X_train_tfidf, y_train)
        pred_tfidf = clf_tfidf.predict(X_test_tfidf)
        acc_tfidf = accuracy_score(y_test, pred_tfidf)
        f1_tfidf = f1_score(y_test, pred_tfidf, average='weighted')

        results.append({
            'alpha': alpha,
            'BoW_Accuracy': acc_bow,
            'BoW_F1': f1_bow,
            'TFIDF_Accuracy': acc_tfidf,
            'TFIDF_F1': f1_tfidf
        })
        
        # Save misclassified samples for alpha=1.0 TF-IDF
        if alpha == 1.0:
            misclassified_idx = np.where(pred_tfidf != y_test)[0]
            # Take first 30 misclassified
            misclassified_samples = []
            for i in misclassified_idx[:30]:
                misclassified_samples.append({
                    'True_Label': y_test.iloc[i] if isinstance(y_test, pd.Series) else y_test[i],
                    'Predicted_Label': pred_tfidf[i],
                    'Text': X_test_raw.iloc[i] if isinstance(X_test_raw, pd.Series) else X_test_raw[i]
                })
            pd.DataFrame(misclassified_samples).to_csv(out_dir / 'nb_misclassified_samples.csv', index=False)

    df_results = pd.DataFrame(results)
    df_results.to_csv(out_dir / 'nb_alpha_sensitivity.csv', index=False)

    # Plot alpha sensitivity
    plt.figure(figsize=(10, 6))
    plt.plot(df_results['alpha'], df_results['BoW_F1'], marker='o', label='BoW F1')
    plt.plot(df_results['alpha'], df_results['TFIDF_F1'], marker='s', label='TF-IDF F1')
    plt.xscale('log')
    plt.xlabel('Alpha (log scale)')
    plt.ylabel('Weighted F1 Score')
    plt.title('Naive Bayes Alpha Sensitivity Analysis')
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / 'nb_alpha_sensitivity.png', dpi=180)
    plt.close()

def main():
    root = Path(__file__).resolve().parents[2]
    in_path = root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"
    out_dir = root / "task_5_machine_learning_models" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")

    print("Loading data...")
    df = pd.read_csv(in_path)
    df = df[['text', 'label']].dropna().copy()
    # sample to avoid memory overflow on PCA and PolynomialFeatures if needed, but the dataset is ~5k samples which is manageable
    df['clean_text'] = df['text'].astype(str).map(clean_text)

    # Split 80/20
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )

    print("Extracting features...")
    # BoW
    bow_vec = CountVectorizer(max_features=10000)
    X_train_bow = bow_vec.fit_transform(X_train_raw)
    X_test_bow = bow_vec.transform(X_test_raw)

    # TF-IDF
    tfidf_vec = TfidfVectorizer(max_features=10000)
    X_train_tfidf = tfidf_vec.fit_transform(X_train_raw)
    X_test_tfidf = tfidf_vec.transform(X_test_raw)
    tfidf_feature_names = tfidf_vec.get_feature_names_out()

    classes = np.unique(y_train)

    # 5.1 Naive Bayes
    run_naive_bayes(X_train_bow, X_test_bow, X_train_tfidf, X_test_tfidf, y_train, y_test, X_test_raw, out_dir)

    # 5.2 Logistic Regression
    print("Running Logistic Regression experiments...")
    train_lr_variants(X_train_tfidf, y_train, X_test_tfidf, y_test, tfidf_feature_names, classes, out_dir)

    # 5.3 Polynomial Features + LR
    print("Running Polynomial Features experiments...")
    metrics_df, feature_size = evaluate_polynomial_lr(X_train_tfidf, y_train, X_test_tfidf, y_test, full_n_features=X_train_tfidf.shape[1], out_dir=out_dir)
    print(f"Feature space size for degree-2 on full TF-IDF: {feature_size}")

    with open(out_dir / "degree2_feature_space_size.txt", "w") as f:
        f.write(f"Feature space size for degree-2 on full TF-IDF: {feature_size}\n")

    print("Task 5 Machine Learning Models pipeline completed successfully.")

if __name__ == "__main__":
    main()
