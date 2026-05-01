from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


RANDOM_SEED = 42
random.seed(RANDOM_SEED)


@dataclass(frozen=True)
class SourcePaths:
    root: Path

    @property
    def liar_train(self) -> Path:
        return self.root / "data" / "LIAR_DATASET" / "train.tsv"

    @property
    def liar_valid(self) -> Path:
        return self.root / "data" / "LIAR_DATASET" / "valid.tsv"

    @property
    def liar_test(self) -> Path:
        return self.root / "data" / "LIAR_DATASET" / "test.tsv"

    @property
    def isot_true(self) -> Path:
        return self.root / "data" / "ISOTFAKENEWS" / "True.csv"

    @property
    def isot_fake(self) -> Path:
        return self.root / "data" / "ISOTFAKENEWS" / "Fake.csv"

    @property
    def fakenewsnet_files(self) -> list[Path]:
        base = self.root / "data" / "FAKENEWSNET"
        return [
            base / "PolitiFact_real_news_content.csv",
            base / "PolitiFact_fake_news_content.csv",
            base / "BuzzFeed_real_news_content.csv",
            base / "BuzzFeed_fake_news_content.csv",
        ]


def normalize_text_for_dedup(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_liar(paths: SourcePaths) -> pd.DataFrame:
    cols = [
        "id",
        "label_raw",
        "statement",
        "subject",
        "speaker",
        "job_title",
        "state_info",
        "party_affiliation",
        "barely_true_counts",
        "false_counts",
        "half_true_counts",
        "mostly_true_counts",
        "pants_on_fire_counts",
        "context",
    ]
    parts = [
        pd.read_csv(paths.liar_train, sep="\t", header=None, names=cols),
        pd.read_csv(paths.liar_valid, sep="\t", header=None, names=cols),
        pd.read_csv(paths.liar_test, sep="\t", header=None, names=cols),
    ]
    df = pd.concat(parts, ignore_index=True)

    # Proxy mapping to 3 classes for assignment constraints.
    # 'half-true' is mapped to satire as a weak "partially misleading" proxy.
    label_map = {
        "true": "real",
        "mostly-true": "real",
        "false": "fake",
        "pants-fire": "fake",
        "barely-true": "fake",
        "half-true": "satire",
    }
    df["label"] = df["label_raw"].astype(str).str.strip().map(label_map)
    df["text"] = df["statement"].astype(str)
    df["source_dataset"] = "LIAR"
    return df[["text", "label", "source_dataset"]].dropna()


def load_isot(paths: SourcePaths) -> pd.DataFrame:
    true_df = pd.read_csv(paths.isot_true)
    fake_df = pd.read_csv(paths.isot_fake)

    true_df["label"] = "real"
    fake_df["label"] = "fake"

    merged = pd.concat([true_df, fake_df], ignore_index=True)
    merged["text"] = (
        merged["title"].fillna("").astype(str).str.strip()
        + ". "
        + merged["text"].fillna("").astype(str).str.strip()
    )
    merged["source_dataset"] = "ISOT"
    return merged[["text", "label", "source_dataset"]]


def load_fakenewsnet(paths: SourcePaths) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fpath in paths.fakenewsnet_files:
        df = pd.read_csv(fpath)
        label = "real" if "real" in fpath.name.lower() else "fake"
        df["label"] = label
        df["text"] = (
            df.get("title", "").fillna("").astype(str).str.strip()
            + ". "
            + df.get("text", "").fillna("").astype(str).str.strip()
        )
        df["source_dataset"] = f"FAKENEWSNET:{fpath.stem}"
        frames.append(df[["text", "label", "source_dataset"]])
    return pd.concat(frames, ignore_index=True)


def build_combined_dataset(paths: SourcePaths) -> tuple[pd.DataFrame, float]:
    all_df = pd.concat(
        [
            load_liar(paths),
            load_isot(paths),
            load_fakenewsnet(paths),
        ],
        ignore_index=True,
    )
    all_df["text"] = all_df["text"].fillna("").astype(str).str.strip()
    all_df = all_df[all_df["text"].str.len() > 20].copy()
    all_df["dedup_text"] = all_df["text"].map(normalize_text_for_dedup)
    raw_count = len(all_df)
    dedup_df = all_df.drop_duplicates(subset=["dedup_text"]).drop(columns=["dedup_text"])
    duplicate_rate = (raw_count - len(dedup_df)) / raw_count if raw_count else 0.0
    return dedup_df.reset_index(drop=True), duplicate_rate


def sample_balanced_min_5000(df: pd.DataFrame, min_total: int = 5000) -> pd.DataFrame:
    label_counts = df["label"].value_counts().to_dict()
    smallest = min(label_counts.get("real", 0), label_counts.get("fake", 0), label_counts.get("satire", 0))
    target_per_class = max(min_total // 3, 1)
    if smallest < target_per_class:
        target_per_class = smallest

    sampled = []
    for label in ["real", "fake", "satire"]:
        part = df[df["label"] == label].sample(n=target_per_class, random_state=RANDOM_SEED)
        sampled.append(part)
    out = pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return out


def source_reliability_scorecard() -> pd.DataFrame:
    # Baseline heuristic scores to kickstart Task 1 write-up.
    rows = [
        {
            "source": "LIAR",
            "label_credibility_5": 5,
            "recency_5": 2,
            "pak_domain_relevance_5": 2,
            "class_balance_5": 4,
            "language_consistency_5": 5,
        },
        {
            "source": "ISOT",
            "label_credibility_5": 4,
            "recency_5": 2,
            "pak_domain_relevance_5": 2,
            "class_balance_5": 5,
            "language_consistency_5": 5,
        },
        {
            "source": "FAKENEWSNET",
            "label_credibility_5": 4,
            "recency_5": 3,
            "pak_domain_relevance_5": 2,
            "class_balance_5": 3,
            "language_consistency_5": 4,
        },
    ]
    score_df = pd.DataFrame(rows)
    score_df["total_25"] = score_df[
        [
            "label_credibility_5",
            "recency_5",
            "pak_domain_relevance_5",
            "class_balance_5",
            "language_consistency_5",
        ]
    ].sum(axis=1)
    return score_df


def export_reports(full_df: pd.DataFrame, final_df: pd.DataFrame, out_dir: Path, duplicate_rate: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    full_df.to_csv(out_dir / "combined_dataset_before_sampling.csv", index=False)
    final_df.to_csv(out_dir / "task1_final_dataset.csv", index=False)
    source_reliability_scorecard().to_csv(out_dir / "data_reliability_scorecard.csv", index=False)

    profile = {
        "combined_rows": int(len(full_df)),
        "final_rows": int(len(final_df)),
        "class_distribution_final": final_df["label"].value_counts().to_dict(),
        "class_distribution_final_percent": (
            (final_df["label"].value_counts(normalize=True) * 100).round(2).to_dict()
        ),
        "duplicate_rate_note": "Computed after text normalization and duplicate removal.",
        "approx_duplicate_rate_percent": round(float(duplicate_rate * 100), 4),
        "sources_used": sorted(set(full_df["source_dataset"].str.split(":").str[0].tolist())),
    }
    with open(out_dir / "task1_data_profile.json", "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    paths = SourcePaths(root=repo_root)
    out_dir = repo_root / "task_1_data_sourcing_reliability" / "artifacts"

    full_df, duplicate_rate = build_combined_dataset(paths)
    final_df = sample_balanced_min_5000(full_df, min_total=5000)
    export_reports(full_df, final_df, out_dir, duplicate_rate)

    print(f"Combined dataset rows (deduplicated): {len(full_df)}")
    print(f"Final Task 1 dataset rows: {len(final_df)}")
    print("Final class distribution:")
    print(final_df["label"].value_counts())
    print(f"Outputs saved in: {out_dir}")


if __name__ == "__main__":
    main()
