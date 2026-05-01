from __future__ import annotations

from pathlib import Path

from data_lake_manager import DataLakeManager


def main() -> None:
    manager = DataLakeManager()

    repo_root = Path(__file__).resolve().parents[2]
    raw_sample = repo_root / "data" / "LIAR_DATASET" / "train.tsv"
    processed_sample = repo_root / "task_1_data_sourcing_reliability" / "artifacts" / "task1_final_dataset.csv"

    raw_record = manager.upload_raw(
        local_file_path=str(raw_sample),
        version="v1_raw",
        metadata={"source": "LIAR_DATASET", "format": "tsv"},
    )
    print("RAW registered:")
    print(manager.to_json(raw_record))

    processed_record = manager.upload_processed(
        local_file_path=str(processed_sample),
        version="v1_processed",
        metadata={"pipeline": "task1_build", "format": "csv"},
    )
    print("PROCESSED registered:")
    print(manager.to_json(processed_record))

    print("Version map:", manager.list_versions())
    print("Processed rows for training index:")
    print(manager.fetch_for_training(layer="processed", limit=5))


if __name__ == "__main__":
    main()
