from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

try:
    import spacy
except Exception:  # pragma: no cover
    spacy = None

try:
    from gensim.models import Word2Vec
except Exception:  # pragma: no cover
    Word2Vec = None


ROMAN_URDU_PATTERNS = [
    r"\b(nahi|nahin|bilkul|bohat|bohot|kya|kyun|aap|mein|main|hai|hain|yaar|acha|acha|bura)\b",
]


def ensure_nltk_assets() -> None:
    for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)


def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)  # strips emojis and odd symbols
    text = re.sub(r"([!?.,]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def detect_roman_urdu(tokens: list[str]) -> int:
    joined = " ".join(tokens)
    count = 0
    for pat in ROMAN_URDU_PATTERNS:
        count += len(re.findall(pat, joined))
    return count


def regex_tokenizer(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+", text.lower())


def get_spacy_tokenizer() -> Callable[[str], list[str]]:
    if spacy is None:
        return regex_tokenizer
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "tagger", "lemmatizer"])
    except Exception:
        nlp = spacy.blank("en")

    def tok(text: str) -> list[str]:
        return [t.text for t in nlp(text) if not t.is_space]

    return tok


def contraction_split_score(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    split_like = sum(1 for t in tokens if "'" in t)
    return split_like / len(tokens)


def oov_rate(tokens: list[str], vocab: set[str]) -> float:
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t not in vocab) / len(tokens)


def compare_tokenizers(texts: list[str], out_dir: Path) -> None:
    sampled = texts[:50]
    spacy_tok = get_spacy_tokenizer()
    tokenizers = {
        "nltk_word_tokenize": word_tokenize,
        "spacy_tokenizer": spacy_tok,
        "custom_regex": regex_tokenizer,
    }

    base_vocab = set()
    for t in texts[:1000]:
        base_vocab.update(regex_tokenizer(t))

    rows = []
    for name, tok in tokenizers.items():
        all_tokens: list[list[str]] = []
        start = time.perf_counter()
        for t in sampled:
            all_tokens.append(tok(t))
        elapsed = (time.perf_counter() - start) * 1000
        flat = [x.lower() for lst in all_tokens for x in lst]
        rows.append(
            {
                "tokenizer": name,
                "avg_tokens_per_doc": round(np.mean([len(x) for x in all_tokens]), 3),
                "oov_rate": round(oov_rate(flat, base_vocab), 4),
                "contraction_token_ratio": round(np.mean([contraction_split_score(x) for x in all_tokens]), 4),
                "roman_urdu_token_hits": int(sum(detect_roman_urdu(x) for x in all_tokens)),
                "processing_speed_ms_for_50_docs": round(elapsed, 2),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "tokenizer_comparison.csv", index=False)


def stopword_experiment(df: pd.DataFrame, out_dir: Path) -> tuple[list[str], dict]:
    default_sw = set(stopwords.words("english"))
    custom_sw = set(default_sw)
    modifications_remove = {
        "not",
        "no",
        "nor",
        "never",
        "against",
        "over",
        "under",
    }
    modifications_add = {
        "said",
        "says",
        "say",
        "would",
        "could",
        "also",
        "one",
        "two",
        "new",
        "news",
        "video",
        "image",
        "report",
        "reports",
        "breaking",
    }
    custom_sw -= modifications_remove
    custom_sw |= modifications_add

    texts = df["clean_text"].tolist()
    labels = df["label"].tolist()

    def remove_sw(text: str, sw: set[str]) -> str:
        toks = regex_tokenizer(text)
        kept = [t for t in toks if t not in sw]
        return " ".join(kept)

    default_texts = [remove_sw(t, default_sw) for t in texts]
    custom_texts = [remove_sw(t, custom_sw) for t in texts]

    default_removed = []
    custom_removed = []
    for t in texts:
        toks = regex_tokenizer(t)
        if toks:
            default_removed.append(sum(1 for x in toks if x in default_sw) / len(toks))
            custom_removed.append(sum(1 for x in toks if x in custom_sw) / len(toks))

    x_train_d, x_test_d, y_train, y_test = train_test_split(
        default_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    x_train_c, x_test_c, _, _ = train_test_split(custom_texts, labels, test_size=0.2, random_state=42, stratify=labels)

    vec_d = TfidfVectorizer(max_features=12000)
    vec_c = TfidfVectorizer(max_features=12000)
    xtr_d = vec_d.fit_transform(x_train_d)
    xte_d = vec_d.transform(x_test_d)
    xtr_c = vec_c.fit_transform(x_train_c)
    xte_c = vec_c.transform(x_test_c)

    model_d = LogisticRegression(max_iter=200)
    model_c = LogisticRegression(max_iter=200)
    model_d.fit(xtr_d, y_train)
    model_c.fit(xtr_c, y_train)
    pred_d = model_d.predict(xte_d)
    pred_c = model_c.predict(xte_c)

    report = {
        "default_stopword_token_removal_rate": round(float(np.mean(default_removed)), 4),
        "custom_stopword_token_removal_rate": round(float(np.mean(custom_removed)), 4),
        "f1_weighted_default_stopwords": round(float(f1_score(y_test, pred_d, average="weighted")), 4),
        "f1_weighted_custom_stopwords": round(float(f1_score(y_test, pred_c, average="weighted")), 4),
        "custom_modifications": {
            "removed_from_stopwords_keep_for_semantics": sorted(modifications_remove),
            "added_domain_stopwords": sorted(modifications_add),
        },
    }
    with (out_dir / "stopword_experiment.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return custom_texts, report


def stemming_vs_lemmatization(df: pd.DataFrame, out_dir: Path) -> None:
    porter = PorterStemmer()
    snowball = SnowballStemmer("english")
    lemmatizer = WordNetLemmatizer()

    sample_tokens = [regex_tokenizer(t) for t in df["clean_text"].head(1000).tolist()]
    sample_tokens = [t for row in sample_tokens for t in row]

    def timed_transform(name: str, fn: Callable[[str], str]) -> dict:
        st = time.perf_counter()
        transformed = [fn(t) for t in sample_tokens]
        elapsed = (time.perf_counter() - st) * 1000
        return {
            "method": name,
            "vocab_size_after": len(set(transformed)),
            "processing_time_ms": round(elapsed, 3),
        }

    rows = [
        timed_transform("porter_stemmer", porter.stem),
        timed_transform("snowball_stemmer", snowball.stem),
        timed_transform("wordnet_lemmatizer", lambda x: lemmatizer.lemmatize(x, pos=wordnet.NOUN)),
    ]

    domain_terms = [
        "misinformation",
        "disinformation",
        "vaccines",
        "elections",
        "governmental",
        "communities",
        "verification",
        "propaganda",
        "journalists",
        "analysis",
        "viral",
        "conspiracy",
        "pandemics",
        "economies",
        "predictions",
        "authorities",
        "credibility",
        "investigations",
        "misleading",
        "reported",
    ]
    term_rows = []
    for t in domain_terms:
        term_rows.append(
            {
                "term": t,
                "porter": porter.stem(t),
                "snowball": snowball.stem(t),
                "lemma": lemmatizer.lemmatize(t),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "stemming_lemmatization_summary.csv", index=False)
    pd.DataFrame(term_rows).to_csv(out_dir / "stemming_lemmatization_terms.csv", index=False)


def plot_top_terms_per_class(vectorizer, x_matrix, labels: list[str], out_path: Path, top_n: int = 30) -> None:
    terms = np.array(vectorizer.get_feature_names_out())
    label_set = sorted(set(labels))
    fig, axes = plt.subplots(len(label_set), 1, figsize=(12, 4 * len(label_set)))
    if len(label_set) == 1:
        axes = [axes]
    for ax, lab in zip(axes, label_set):
        idx = np.array([i for i, y in enumerate(labels) if y == lab])
        class_avg = np.asarray(x_matrix[idx].mean(axis=0)).ravel()
        top_idx = np.argsort(class_avg)[-top_n:][::-1]
        ax.barh(terms[top_idx][::-1], class_avg[top_idx][::-1])
        ax.set_title(f"Top {top_n} terms - {lab}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def tfidf_discriminative_terms(texts: list[str], labels: list[str], out_dir: Path) -> None:
    variants = {
        "standard": TfidfVectorizer(max_features=15000, smooth_idf=False, sublinear_tf=False),
        "smooth_idf": TfidfVectorizer(max_features=15000, smooth_idf=True, sublinear_tf=False),
        "sublinear_tf": TfidfVectorizer(max_features=15000, smooth_idf=True, sublinear_tf=True),
    }
    rows = []
    for name, vec in variants.items():
        x = vec.fit_transform(texts)
        terms = np.array(vec.get_feature_names_out())
        for cls in sorted(set(labels)):
            idx = np.array([i for i, y in enumerate(labels) if y == cls])
            means = np.asarray(x[idx].mean(axis=0)).ravel()
            top_idx = np.argsort(means)[-15:][::-1]
            for rank, i in enumerate(top_idx, start=1):
                rows.append({"variant": name, "class": cls, "rank": rank, "term": terms[i], "mean_score": float(means[i])})
    pd.DataFrame(rows).to_csv(out_dir / "tfidf_discriminative_terms.csv", index=False)


def retrieval_demo(texts: list[str], labels: list[str], out_dir: Path) -> None:
    vec = TfidfVectorizer(max_features=20000, smooth_idf=True, sublinear_tf=True)
    x = vec.fit_transform(texts)
    queries_idx = list(range(min(10, len(texts))))
    sims = cosine_similarity(x[queries_idx], x)
    payload = []
    for qi, row in zip(queries_idx, sims):
        top = np.argsort(row)[-6:][::-1]  # includes self
        top = [int(i) for i in top if int(i) != qi][:5]
        payload.append(
            {
                "query_index": int(qi),
                "query_label": labels[qi],
                "query_text_preview": texts[qi][:140],
                "top_matches": [
                    {
                        "index": j,
                        "label": labels[j],
                        "score": round(float(row[j]), 4),
                        "text_preview": texts[j][:140],
                    }
                    for j in top
                ],
            }
        )
    with (out_dir / "tfidf_retrieval_demo.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _doc_vector(tokens: list[str], model) -> np.ndarray:
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(model.vector_size, dtype=float)
    return np.mean(vecs, axis=0)


def word2vec_and_tsne(custom_texts: list[str], labels: list[str], out_dir: Path, fig_dir: Path) -> dict:
    tokenized = [regex_tokenizer(t) for t in custom_texts]
    if Word2Vec is None:
        return {"status": "skipped", "reason": "gensim not available"}

    cbow = Word2Vec(sentences=tokenized, vector_size=200, window=5, min_count=3, sg=0, workers=1, epochs=10, seed=42)
    skip = Word2Vec(sentences=tokenized, vector_size=200, window=5, min_count=3, sg=1, workers=1, epochs=10, seed=42)

    domain_pairs = [("fake", "news"), ("real", "news"), ("virus", "covid"), ("government", "policy"), ("election", "vote")]
    sims = []
    for a, b in domain_pairs:
        sims.append(
            {
                "pair": f"{a}-{b}",
                "cbow_similarity": float(cbow.wv.similarity(a, b)) if a in cbow.wv and b in cbow.wv else None,
                "skipgram_similarity": float(skip.wv.similarity(a, b)) if a in skip.wv and b in skip.wv else None,
            }
        )

    key_terms = ["fake", "real", "satire", "covid", "election", "government", "policy", "media"]
    neighbors = defaultdict(dict)
    for term in key_terms:
        if term in cbow.wv:
            neighbors[term]["cbow"] = cbow.wv.most_similar(term, topn=5)
        if term in skip.wv:
            neighbors[term]["skipgram"] = skip.wv.most_similar(term, topn=5)

    doc_vec_cbow = np.vstack([_doc_vector(t, cbow) for t in tokenized])
    doc_vec_skip = np.vstack([_doc_vector(t, skip) for t in tokenized])
    doc_vec_concat = np.hstack([doc_vec_cbow, doc_vec_skip])

    # t-SNE visualization using skip-gram vectors for sampled vocabulary
    vocab_terms = [w for w in skip.wv.index_to_key[:1000]]
    vocab_vecs = np.vstack([skip.wv[w] for w in vocab_terms])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    reduced = tsne.fit_transform(vocab_vecs)
    plt.figure(figsize=(12, 8))
    plt.scatter(reduced[:, 0], reduced[:, 1], s=8, alpha=0.6)
    for i in range(min(80, len(vocab_terms))):
        plt.annotate(vocab_terms[i], (reduced[i, 0], reduced[i, 1]), fontsize=6, alpha=0.7)
    plt.title("Word2Vec Skip-gram t-SNE (perplexity=30)")
    plt.tight_layout()
    plt.savefig(fig_dir / "task3_word2vec_tsne.png", dpi=180)
    plt.close()

    x_train_t, x_test_t, y_train, y_test = train_test_split(
        custom_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    idx_train = np.array([custom_texts.index(t) for t in x_train_t])
    idx_test = np.array([custom_texts.index(t) for t in x_test_t])

    tfidf = TfidfVectorizer(max_features=20000, smooth_idf=True, sublinear_tf=True)
    xtr_tfidf = tfidf.fit_transform(x_train_t)
    xte_tfidf = tfidf.transform(x_test_t)
    xtr_w2v = doc_vec_concat[idx_train]
    xte_w2v = doc_vec_concat[idx_test]
    xtr_cat = np.hstack([xtr_tfidf.toarray(), xtr_w2v])
    xte_cat = np.hstack([xte_tfidf.toarray(), xte_w2v])

    clf_tfidf = LogisticRegression(max_iter=200)
    clf_w2v = LogisticRegression(max_iter=200)
    clf_cat = LogisticRegression(max_iter=200)
    clf_tfidf.fit(xtr_tfidf, y_train)
    clf_w2v.fit(xtr_w2v, y_train)
    clf_cat.fit(xtr_cat, y_train)

    metrics = {
        "f1_weighted_tfidf_only": round(float(f1_score(y_test, clf_tfidf.predict(xte_tfidf), average="weighted")), 4),
        "f1_weighted_word2vec_only": round(float(f1_score(y_test, clf_w2v.predict(xte_w2v), average="weighted")), 4),
        "f1_weighted_concat_tfidf_word2vec": round(
            float(f1_score(y_test, clf_cat.predict(xte_cat), average="weighted")), 4
        ),
    }

    with (out_dir / "word2vec_similarity_scores.json").open("w", encoding="utf-8") as f:
        json.dump(sims, f, indent=2)
    with (out_dir / "word2vec_neighbors.json").open("w", encoding="utf-8") as f:
        json.dump(
            {k: {kk: [[w, float(s)] for w, s in vv] for kk, vv in v.items()} for k, v in neighbors.items()},
            f,
            indent=2,
        )
    return {"status": "ok", **metrics}


def main() -> None:
    ensure_nltk_assets()
    root = Path(__file__).resolve().parents[2]
    in_path = root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"
    out_dir = root / "task_3_nlp_processing_pipeline" / "artifacts"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")

    df = pd.read_csv(in_path)
    df = df[["text", "label"]].dropna().copy()
    df["clean_text"] = df["text"].astype(str).map(clean_text)

    # 3.1 Cleaning audit on 200 random records
    audit_df = df.sample(n=min(200, len(df)), random_state=42)[["text", "clean_text", "label"]]
    audit_df.to_csv(out_dir / "cleaning_noise_audit_200.csv", index=False)

    texts = df["clean_text"].tolist()
    labels = df["label"].tolist()

    # 3.2 Tokenization comparison on 50 sampled records
    compare_tokenizers(texts, out_dir)

    # 3.3 Stopwords + F1 comparison
    custom_texts, sw_report = stopword_experiment(df, out_dir)

    # 3.4 Stemming vs Lemmatization
    stemming_vs_lemmatization(df, out_dir)

    # 3.5 BoW
    bow = CountVectorizer(max_features=20000)
    x_bow = bow.fit_transform(custom_texts)
    sparsity = 1.0 - (x_bow.nnz / (x_bow.shape[0] * x_bow.shape[1]))
    bow_meta = {
        "matrix_shape": [int(x_bow.shape[0]), int(x_bow.shape[1])],
        "sparsity": round(float(sparsity), 6),
    }
    with (out_dir / "bow_summary.json").open("w", encoding="utf-8") as f:
        json.dump(bow_meta, f, indent=2)
    plot_top_terms_per_class(bow, x_bow, labels, fig_dir / "task3_bow_top30_terms_per_class.png", top_n=30)

    # 3.5 TF-IDF variants + retrieval
    tfidf_discriminative_terms(custom_texts, labels, out_dir)
    retrieval_demo(custom_texts, labels, out_dir)

    # 3.5 Word2Vec + t-SNE + F1 comparison
    w2v_report = word2vec_and_tsne(custom_texts, labels, out_dir, fig_dir)

    # Meta report
    final_report = {
        "input_rows": int(len(df)),
        "stopword_report": sw_report,
        "word2vec_report": w2v_report,
        "images_generated": [
            str(fig_dir / "task3_bow_top30_terms_per_class.png"),
            str(fig_dir / "task3_word2vec_tsne.png"),
        ],
    }
    with (out_dir / "task3_summary.json").open("w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("Task 3 pipeline completed.")
    print(f"Artifacts directory: {out_dir}")


if __name__ == "__main__":
    main()
