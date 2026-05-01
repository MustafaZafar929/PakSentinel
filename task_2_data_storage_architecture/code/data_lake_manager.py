from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import JSON, TIMESTAMP, Column, Integer, MetaData, String, Table, create_engine, desc, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LayerRecord:
    layer: str
    asset_name: str
    version: str
    local_path: str
    file_size_bytes: int
    file_sha256: str
    metadata: dict[str, Any]
    created_at: datetime


class DataLakeManager:
    """
    Supabase/Postgres-backed storage registry for three Task 2 layers:
    raw, processed, and embeddings.
    """

    def __init__(self, database_url: Optional[str] = None, auto_create: bool = True) -> None:
        load_dotenv()
        resolved_url = database_url or os.getenv("DATABASE_URL")
        if not resolved_url:
            raise ValueError("DATABASE_URL not found. Set it in .env or pass database_url explicitly.")

        self.engine: Engine = create_engine(resolved_url, future=True, pool_pre_ping=True)
        self.meta = MetaData(schema="public")

        json_type = JSONB().with_variant(JSON, "sqlite")
        self.raw_table = Table(
            "task2_raw_assets",
            self.meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("asset_name", String(255), nullable=False),
            Column("version", String(64), nullable=False),
            Column("local_path", String(2048), nullable=False),
            Column("file_size_bytes", Integer, nullable=False),
            Column("file_sha256", String(64), nullable=False),
            Column("metadata_json", json_type, nullable=False),
            Column("created_at", TIMESTAMP(timezone=True), nullable=False, default=_utc_now),
        )
        self.processed_table = Table(
            "task2_processed_assets",
            self.meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("asset_name", String(255), nullable=False),
            Column("version", String(64), nullable=False),
            Column("local_path", String(2048), nullable=False),
            Column("file_size_bytes", Integer, nullable=False),
            Column("file_sha256", String(64), nullable=False),
            Column("metadata_json", json_type, nullable=False),
            Column("created_at", TIMESTAMP(timezone=True), nullable=False, default=_utc_now),
        )
        self.embeddings_table = Table(
            "task2_embedding_assets",
            self.meta,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("asset_name", String(255), nullable=False),
            Column("version", String(64), nullable=False),
            Column("local_path", String(2048), nullable=False),
            Column("file_size_bytes", Integer, nullable=False),
            Column("file_sha256", String(64), nullable=False),
            Column("metadata_json", json_type, nullable=False),
            Column("created_at", TIMESTAMP(timezone=True), nullable=False, default=_utc_now),
        )

        if auto_create:
            self.meta.create_all(self.engine)

    def _register_asset(
        self,
        table: Table,
        layer: str,
        local_file_path: str,
        version: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> LayerRecord:
        path = Path(local_file_path).resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"{layer} file not found: {path}")

        asset_name = path.name
        metadata_payload = metadata or {}
        row = LayerRecord(
            layer=layer,
            asset_name=asset_name,
            version=version,
            local_path=str(path),
            file_size_bytes=path.stat().st_size,
            file_sha256=_file_sha256(path),
            metadata=metadata_payload,
            created_at=_utc_now(),
        )

        insert_values = {
            "asset_name": row.asset_name,
            "version": row.version,
            "local_path": row.local_path,
            "file_size_bytes": row.file_size_bytes,
            "file_sha256": row.file_sha256,
            "metadata_json": row.metadata,
            "created_at": row.created_at,
        }
        with self.engine.begin() as conn:
            conn.execute(table.insert().values(**insert_values))
        return row

    def upload_raw(self, local_file_path: str, version: str, metadata: Optional[dict[str, Any]] = None) -> LayerRecord:
        return self._register_asset(self.raw_table, "raw", local_file_path, version, metadata)

    def upload_processed(
        self, local_file_path: str, version: str, metadata: Optional[dict[str, Any]] = None
    ) -> LayerRecord:
        return self._register_asset(self.processed_table, "processed", local_file_path, version, metadata)

    def upload_embeddings(
        self, local_file_path: str, version: str, metadata: Optional[dict[str, Any]] = None
    ) -> LayerRecord:
        return self._register_asset(self.embeddings_table, "embeddings", local_file_path, version, metadata)

    def fetch_for_training(self, layer: str = "processed", version: Optional[str] = None, limit: int = 50) -> pd.DataFrame:
        table_map = {
            "raw": self.raw_table,
            "processed": self.processed_table,
            "embeddings": self.embeddings_table,
        }
        if layer not in table_map:
            raise ValueError("layer must be one of: raw, processed, embeddings")

        table = table_map[layer]
        stmt = select(
            table.c.asset_name,
            table.c.version,
            table.c.local_path,
            table.c.file_size_bytes,
            table.c.file_sha256,
            table.c.metadata_json,
            table.c.created_at,
        )
        if version:
            stmt = stmt.where(table.c.version == version)
        stmt = stmt.order_by(desc(table.c.created_at)).limit(limit)

        with self.engine.begin() as conn:
            rows = conn.execute(stmt).mappings().all()

        return pd.DataFrame(rows)

    def list_versions(self, layer: Optional[str] = None) -> dict[str, list[str]]:
        table_map = {
            "raw": self.raw_table,
            "processed": self.processed_table,
            "embeddings": self.embeddings_table,
        }
        if layer and layer not in table_map:
            raise ValueError("layer must be None, raw, processed, or embeddings")

        targets = {layer: table_map[layer]} if layer else table_map
        result: dict[str, list[str]] = {}
        with self.engine.begin() as conn:
            for key, table in targets.items():
                stmt = select(table.c.version).distinct().order_by(table.c.version)
                versions = [row[0] for row in conn.execute(stmt).all()]
                result[key] = versions
        return result

    @staticmethod
    def to_json(record: LayerRecord) -> str:
        return json.dumps(
            {
                "layer": record.layer,
                "asset_name": record.asset_name,
                "version": record.version,
                "local_path": record.local_path,
                "file_size_bytes": record.file_size_bytes,
                "file_sha256": record.file_sha256,
                "metadata": record.metadata,
                "created_at": record.created_at.isoformat(),
            },
            indent=2,
        )


if __name__ == "__main__":
    manager = DataLakeManager()
    print("Connected and ensured Task 2 tables exist.")
    print("Available versions:", manager.list_versions())
