from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+", str(text).lower())


def make_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


class NGramLM:
    def __init__(self, n: int, discount: float = 0.75) -> None:
        self.n = n
        self.discount = discount
        self.ngram_counts: Counter[tuple[str, ...]] = Counter()
        self.context_counts: Counter[tuple[str, ...]] = Counter()
        self.unigram_counts: Counter[tuple[str, ...]] = Counter()
        self.vocab: set[str] = set()
        self.followers_by_context: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.preceders_by_word: dict[str, set[str]] = defaultdict(set)
        self.total_unigrams = 0

    def fit(self, tokenized_docs: Iterable[list[str]]) -> None:
        for doc in tokenized_docs:
            toks = ["<s>"] * (self.n - 1) + doc + ["</s>"]
            self.vocab.update(doc)

            for u in make_ngrams(toks, 1):
                self.unigram_counts[u] += 1
                self.total_unigrams += 1

            for ng in make_ngrams(toks, self.n):
                self.ngram_counts[ng] += 1
                ctx = ng[:-1]
                nxt = ng[-1]
                self.context_counts[ctx] += 1
                self.followers_by_context[ctx].add(nxt)
                if self.n >= 2:
                    self.preceders_by_word[nxt].add(ctx[-1])

    def _continuation_prob(self, word: str) -> float:
        # Kneser-Ney continuation probability for trigram setup.
        uniq_preceders = len(self.preceders_by_word.get(word, set()))
        total_bigrams = len(self.ngram_counts) if self.ngram_counts else 1
        return uniq_preceders / total_bigrams

    def _prob_unigram(self, word: str) -> float:
        count = self.unigram_counts.get((word,), 0)
        v = max(len(self.vocab), 1)
        return (count + 1) / (self.total_unigrams + v)  # Laplace for base

    def _prob_bigram_kn(self, prev_word: str, word: str) -> float:
        ctx = (prev_word,)
        c_ctx = self.context_counts.get(ctx, 0)
        if c_ctx == 0:
            return self._continuation_prob(word) if self.preceders_by_word else self._prob_unigram(word)
        c_bigram = self.ngram_counts.get((prev_word, word), 0)
        unique_followers = len(self.followers_by_context.get(ctx, set()))
        lambda_ctx = (self.discount * unique_followers) / c_ctx
        p_cont = self._continuation_prob(word) if self.preceders_by_word else self._prob_unigram(word)
        return max(c_bigram - self.discount, 0) / c_ctx + lambda_ctx * p_cont

    def _prob_trigram_kn(self, w1: str, w2: str, w3: str) -> float:
        ctx = (w1, w2)
        c_ctx = self.context_counts.get(ctx, 0)
        if c_ctx == 0:
            return self._prob_bigram_kn(w2, w3)
        c_tri = self.ngram_counts.get((w1, w2, w3), 0)
        unique_followers = len(self.followers_by_context.get(ctx, set()))
        lambda_ctx = (self.discount * unique_followers) / c_ctx
        return max(c_tri - self.discount, 0) / c_ctx + lambda_ctx * self._prob_bigram_kn(w2, w3)

    def prob(self, ngram: tuple[str, ...]) -> float:
        if self.n == 1:
            return self._prob_unigram(ngram[0])
        if self.n == 2:
            return self._prob_bigram_kn(ngram[0], ngram[1])
        if self.n == 3:
            return self._prob_trigram_kn(ngram[0], ngram[1], ngram[2])
        raise ValueError("Only n=1,2,3 supported")

    def sentence_perplexity(self, tokens: list[str]) -> float:
        padded = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        ngs = make_ngrams(padded, self.n)
        if not ngs:
            return float("inf")
        log_prob = 0.0
        for ng in ngs:
            p = max(self.prob(ng), 1e-12)
            log_prob += math.log(p)
        avg_neg_log = -log_prob / len(ngs)
        return float(math.exp(avg_neg_log))

    def top_ngrams(self, k: int = 20) -> list[tuple[str, ...] | str]:
        ranked = self.ngram_counts.most_common(k)
        out = []
        for ng, _ in ranked:
            out.append(" ".join(ng))
        return out


def evaluate_binary(y_true: list[str], y_pred: list[str], positive_label: str = "fake") -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=positive_label, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    input_path = root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"
    out_dir = root / "task_4_ngram_language_models" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = df[df["label"].isin(["real", "fake"])].copy()
    df["tokens"] = df["text"].map(tokenize)
    df = df[df["tokens"].map(len) >= 5].reset_index(drop=True)

    train_df, test_df = train_test_split(df, test_size=100, random_state=42, stratify=df["label"])
    real_train_tokens = train_df[train_df["label"] == "real"]["tokens"].tolist()
    fake_train_tokens = train_df[train_df["label"] == "fake"]["tokens"].tolist()

    results = {}
    unique_counts = {}
    top_ngrams_payload = {}
    predictions = {}

    for n in [1, 2, 3]:
        real_lm = NGramLM(n=n)
        fake_lm = NGramLM(n=n)
        real_lm.fit(real_train_tokens)
        fake_lm.fit(fake_train_tokens)

        unique_counts[f"unique_{n}gram_real"] = int(len(real_lm.ngram_counts))
        unique_counts[f"unique_{n}gram_fake"] = int(len(fake_lm.ngram_counts))
        top_ngrams_payload[f"real_top_{n}gram"] = real_lm.top_ngrams(20)
        top_ngrams_payload[f"fake_top_{n}gram"] = fake_lm.top_ngrams(20)

        y_pred = []
        rows = []
        for _, row in test_df.iterrows():
            toks = row["tokens"]
            pp_real = real_lm.sentence_perplexity(toks)
            pp_fake = fake_lm.sentence_perplexity(toks)
            pred = "real" if pp_real < pp_fake else "fake"
            y_pred.append(pred)
            rows.append(
                {
                    "text_preview": row["text"][:160],
                    "true_label": row["label"],
                    "pred_label": pred,
                    "perplexity_real": round(pp_real, 6),
                    "perplexity_fake": round(pp_fake, 6),
                    "n": n,
                }
            )

        predictions[n] = y_pred
        pd.DataFrame(rows).to_csv(out_dir / f"perplexity_predictions_{n}gram.csv", index=False)
        results[f"{n}gram_metrics"] = evaluate_binary(test_df["label"].tolist(), y_pred, positive_label="fake")

    # Comparison against Naive Bayes baseline (Task 5 full scratch model will replace this)
    x_train_txt = train_df["text"].tolist()
    y_train = train_df["label"].tolist()
    x_test_txt = test_df["text"].tolist()
    y_test = test_df["label"].tolist()
    vec = CountVectorizer(max_features=20000)
    xtr = vec.fit_transform(x_train_txt)
    xte = vec.transform(x_test_txt)
    nb = MultinomialNB(alpha=1.0)
    nb.fit(xtr, y_train)
    y_pred_nb = nb.predict(xte).tolist()
    results["naive_bayes_baseline_metrics"] = evaluate_binary(y_test, y_pred_nb, positive_label="fake")

    with (out_dir / "ngram_unique_counts.json").open("w", encoding="utf-8") as f:
        json.dump(unique_counts, f, indent=2)
    with (out_dir / "top_20_ngrams_per_class.json").open("w", encoding="utf-8") as f:
        json.dump(top_ngrams_payload, f, indent=2)
    with (out_dir / "task4_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_size": int(len(test_df)),
                "metrics": results,
                "notes": {
                    "trigram_smoothing": "Kneser-Ney implemented from scratch in NGramLM._prob_trigram_kn",
                    "naive_bayes_compare": "Temporary sklearn baseline; replace with Task 5 scratch NB when ready.",
                },
            },
            f,
            indent=2,
        )

    print("Task 4 completed.")
    print(f"Artifacts written to: {out_dir}")


if __name__ == "__main__":
    main()
