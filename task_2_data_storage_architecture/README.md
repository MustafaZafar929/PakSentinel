# Task 2 - Data Storage Architecture (Supabase Postgres)

This task uses Supabase Postgres as the storage registry for three required layers:
- `raw`
- `processed`
- `embeddings`

Implementation file:
- `task_2_data_storage_architecture/code/data_lake_manager.py`

## Required methods

Implemented methods in `DataLakeManager`:
- `upload_raw()`
- `upload_processed()`
- `fetch_for_training()`
- `list_versions()`

Extra helper:
- `upload_embeddings()`

## Environment setup

Add your DB connection in root `.env`:

```env
DATABASE_URL=postgresql://<user>:<password>@<host>:5432/<db>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick run

Initialize tables / test connection:

```bash
python task_2_data_storage_architecture/code/data_lake_manager.py
```

Register sample assets and query index:

```bash
python task_2_data_storage_architecture/code/example_usage.py
```

## What is stored

For each asset, the manager stores:
- file name
- version tag
- local path
- file size
- SHA-256 hash
- JSON metadata
- timestamp

This provides traceability and versioned retrieval for training pipelines.
