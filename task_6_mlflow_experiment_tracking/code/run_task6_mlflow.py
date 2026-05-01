import os
import json
import time
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import plotly.express as px
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# NLTK requirements should be downloaded
import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

root = Path(__file__).resolve().parents[2]
in_path = root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"
out_dir = root / "task_6_mlflow_experiment_tracking" / "artifacts"
out_dir.mkdir(parents=True, exist_ok=True)

# Set MLflow tracking URI to a local mlruns folder
mlflow.set_tracking_uri(f"file:///{root.as_posix()}/task_6_mlflow_experiment_tracking/mlruns")
experiment_name = "PakSentinel_NLP"
mlflow.set_experiment(experiment_name)

def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"([!?.,]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def regex_tokenizer(text: str) -> list:
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+", text.lower())

def get_stopwords(config_type="default"):
    default_sw = set(stopwords.words("english"))
    if config_type == "default":
        return default_sw
    
    custom_sw = set(default_sw)
    modifications_remove = {"not", "no", "nor", "never", "against", "over", "under"}
    modifications_add = {"said", "says", "say", "would", "could", "also", "one", "two", "new", "news", "video", "image", "report", "reports", "breaking"}
    custom_sw -= modifications_remove
    custom_sw |= modifications_add
    return custom_sw

def preprocess(text, sw, norm_method, min_len):
    tokens = regex_tokenizer(text)
    # filter stopwords and min length
    tokens = [t for t in tokens if t not in sw and len(t) >= min_len]
    
    if norm_method == "stemming":
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(t) for t in tokens]
    elif norm_method == "lemmatization":
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t, pos=wordnet.NOUN) for t in tokens]
        
    return " ".join(tokens)

def run_experiment(run_name, tags, params, X_train, X_test, y_train, y_test, classes, is_best_model=False):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        
        # Start timing
        start_time = time.perf_counter()
        
        vectorizer = TfidfVectorizer(max_features=params['max_features'])
        xtr = vectorizer.fit_transform(X_train)
        xte = vectorizer.transform(X_test)
        
        model_type = params.get('model_type', 'LogisticRegression')
        if model_type == 'LogisticRegression':
            model = LogisticRegression(max_iter=500, random_state=42)
        elif model_type == 'NaiveBayes':
            model = MultinomialNB()
            
        model.fit(xtr, y_train)
        y_pred = model.predict(xte)
        y_prob = model.predict_proba(xte)
        
        train_time = time.perf_counter() - start_time
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1_cls, _ = precision_recall_fscore_support(y_test, y_pred, average=None, labels=classes)
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        y_test_bin = label_binarize(y_test, classes=classes)
        if len(classes) == 2:
            roc_auc = roc_auc_score(y_test_bin, y_prob[:, 1])
        else:
            roc_auc = roc_auc_score(y_test_bin, y_prob, average='macro', multi_class='ovr')
            
        metrics = {
            "accuracy": acc,
            "f1_weighted": f1_weighted,
            "roc_auc": roc_auc,
            "training_time_sec": train_time
        }
        for i, c in enumerate(classes):
            metrics[f"precision_{c}"] = precision[i]
            metrics[f"recall_{c}"] = recall[i]
            metrics[f"f1_{c}"] = f1_cls[i]
            
        mlflow.log_metrics(metrics)
        
        # Artifacts
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        fig, ax = plt.subplots()
        cax = ax.matshow(cm, cmap=plt.cm.Blues)
        fig.colorbar(cax)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45)
        ax.set_yticklabels(classes)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'Confusion Matrix - {run_name}')
        cm_path = out_dir / f"cm_{run_name.replace(' ', '_')}.png"
        plt.savefig(cm_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(cm_path)
        
        # 2. ROC Curve
        fig, ax = plt.subplots()
        for i, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc_cls = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{c} (AUC = {roc_auc_cls:.2f})')
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {run_name}')
        ax.legend(loc="lower right")
        roc_path = out_dir / f"roc_{run_name.replace(' ', '_')}.png"
        plt.savefig(roc_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(roc_path)
        
        # 3. TF-IDF Vocabulary
        vocab = {k: int(v) for k, v in vectorizer.vocabulary_.items()}
        vocab_path = out_dir / f"vocab_{run_name.replace(' ', '_')}.json"
        with open(vocab_path, "w") as f:
            json.dump(vocab, f)
        mlflow.log_artifact(vocab_path)
        
        # 4. Classification Report
        cr = classification_report(y_test, y_pred, output_dict=True)
        cr_path = out_dir / f"cr_{run_name.replace(' ', '_')}.json"
        with open(cr_path, "w") as f:
            json.dump(cr, f, indent=2)
        mlflow.log_artifact(cr_path)
        
        if is_best_model:
            mlflow.sklearn.log_model(model, "model")
            run_id = mlflow.active_run().info.run_id
            return f1_weighted, run_id
            
        return f1_weighted

def main():
    print("Loading dataset...")
    df = pd.read_csv(in_path)
    df = df[['text', 'label']].dropna().copy()
    df['clean_text'] = df['text'].astype(str).map(clean_text)
    
    classes = sorted(list(df['label'].unique()))
    
    # Preprocessing Ablation Configs
    configs = [
        {"name": "Config 1", "sw": "default", "norm": "stemming", "min_len": 1, "max_features": 5000},
        {"name": "Config 2", "sw": "custom", "norm": "stemming", "min_len": 1, "max_features": 5000},
        {"name": "Config 3", "sw": "custom", "norm": "lemmatization", "min_len": 1, "max_features": 5000},
        {"name": "Config 4", "sw": "custom", "norm": "lemmatization", "min_len": 3, "max_features": 5000},
        {"name": "Config 5", "sw": "custom", "norm": "lemmatization", "min_len": 3, "max_features": 10000},
        {"name": "Config 6", "sw": "custom", "norm": "stemming", "min_len": 3, "max_features": 10000},
    ]
    
    ablation_results = []
    
    for conf in configs:
        print(f"Running Ablation {conf['name']}...")
        sw_set = get_stopwords(conf['sw'])
        # apply preprocessing
        df['proc_text'] = df['clean_text'].apply(lambda x: preprocess(x, sw_set, conf['norm'], conf['min_len']))
        
        X_train, X_test, y_train, y_test = train_test_split(df['proc_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label'])
        
        params = {
            "dataset_source": "task1_final_dataset",
            "train_size": len(X_train),
            "test_size": len(X_test),
            "tokenizer": "regex_tokenizer",
            "stopword_list": conf['sw'],
            "normalization_method": conf['norm'],
            "min_token_length": conf['min_len'],
            "max_features": conf['max_features'],
            "model_type": "LogisticRegression"
        }
        
        tags = {"run_group": "Preprocessing Ablation"}
        f1 = run_experiment(conf['name'], tags, params, X_train, X_test, y_train, y_test, classes)
        
        ablation_results.append({
            "Config": conf['name'],
            "Stopword List": conf['sw'],
            "Normalization": conf['norm'],
            "Min Length": str(conf['min_len']),
            "Max Features": str(conf['max_features']),
            "F1-Weighted": f1
        })
        
    # Generate Parallel Coordinates plot
    print("Generating Parallel Coordinates Plot...")
    res_df = pd.DataFrame(ablation_results)
    res_df.to_csv(out_dir / "ablation_results.csv", index=False)
    
    # We use plotly to create a parallel categories or coordinates
    # Since categorical data is involved, parallel_categories works better in plotly
    fig = px.parallel_categories(
        res_df, 
        dimensions=['Stopword List', 'Normalization', 'Min Length', 'Max Features'],
        color="F1-Weighted", 
        color_continuous_scale=px.colors.sequential.Inferno,
        labels={'Stopword List': 'Stopwords', 'Normalization': 'Norm', 'Min Length': 'Min Len', 'Max Features': 'Max Feat'}
    )
    fig.update_layout(title="Preprocessing Ablation Study (F1-Weighted)")
    fig.write_image(str(out_dir / "ablation_parallel_coords.png"), scale=2)
    
    # Model Comparison & Registry
    print("Running Model Comparison...")
    # Use Config 5 preprocessing as base for model comparison
    best_conf = configs[4]
    sw_set = get_stopwords(best_conf['sw'])
    df['proc_text'] = df['clean_text'].apply(lambda x: preprocess(x, sw_set, best_conf['norm'], best_conf['min_len']))
    X_train, X_test, y_train, y_test = train_test_split(df['proc_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label'])
    
    base_params = {
        "dataset_source": "task1_final_dataset",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "tokenizer": "regex_tokenizer",
        "stopword_list": best_conf['sw'],
        "normalization_method": best_conf['norm'],
        "min_token_length": best_conf['min_len'],
        "max_features": best_conf['max_features']
    }
    
    # Naive Bayes
    params_nb = base_params.copy()
    params_nb['model_type'] = "NaiveBayes"
    f1_nb, run_id_nb = run_experiment("Best Naive Bayes", {"run_group": "Model Comparison"}, params_nb, X_train, X_test, y_train, y_test, classes, is_best_model=True)
    
    # Logistic Regression
    params_lr = base_params.copy()
    params_lr['model_type'] = "LogisticRegression"
    f1_lr, run_id_lr = run_experiment("Best Logistic Regression", {"run_group": "Model Comparison"}, params_lr, X_train, X_test, y_train, y_test, classes, is_best_model=True)
    
    # Model Registry logic
    print("Registering Models...")
    client = MlflowClient()
    model_name = "PakSentinel_Classifier"
    
    # Create registered model if it doesn't exist
    try:
        client.create_registered_model(model_name)
    except:
        pass
        
    # The best overall model goes to Staging
    best_overall_f1 = max(f1_nb, f1_lr)
    best_run_id = run_id_lr if f1_lr >= f1_nb else run_id_nb
    
    mv = client.create_model_version(model_name, f"runs:/{best_run_id}/model", best_run_id)
    print(f"Registered model version {mv.version} with F1-weighted: {best_overall_f1}")
    
    # Transition to Staging
    client.transition_model_version_stage(name=model_name, version=mv.version, stage="Staging")
    print(f"Moved version {mv.version} to Staging")
    
    # Automated Promotion Logic
    # Check if there is a production model
    prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    
    if len(prod_versions) == 0:
        # No production model, promote directly
        print("No Production model found. Promoting Staging to Production.")
        client.transition_model_version_stage(name=model_name, version=mv.version, stage="Production")
    else:
        prod_version = prod_versions[0]
        prod_run = client.get_run(prod_version.run_id)
        prod_f1 = prod_run.data.metrics.get("f1_weighted", 0.0)
        
        print(f"Production F1: {prod_f1}, Staging F1: {best_overall_f1}")
        # Move to Production only if F1 exceeds by >= 1% (0.01)
        if best_overall_f1 >= prod_f1 + 0.01:
            print("Staging exceeds Production by >= 1%. Promoting to Production.")
            client.transition_model_version_stage(name=model_name, version=mv.version, stage="Production")
            # Archive old production
            client.transition_model_version_stage(name=model_name, version=prod_version.version, stage="Archived")
        else:
            print("Staging does not exceed Production by 1%. Keeping in Staging.")
            
    print("Task 6 complete!")

if __name__ == "__main__":
    main()
