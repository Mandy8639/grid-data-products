"""A Delta-Lake-shaped local table store.

Each table is a directory of versioned data files plus a JSON transaction
log, mirroring Delta Lake's model closely enough to demonstrate the ideas
the JD cares about - schema enforcement on write, versioned commits,
time travel by version - without a Spark cluster. The Databricks form of
the same pipeline (``databricks/``) uses real Delta tables.

Layout::

    <root>/<layer>/<table>/v0001/data.jsonl
    <root>/<layer>/<table>/_log.json   [{version, operation, rows, schema, ...}]
"""

from __future__ import annotations

import json
from pathlib import Path


class SchemaError(ValueError):
    """Raised when a write violates the table's declared schema."""


class Lakehouse:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _table_dir(self, layer: str, table: str) -> Path:
        return self.root / layer / table

    def _log_path(self, layer: str, table: str) -> Path:
        return self._table_dir(layer, table) / "_log.json"

    def _read_log(self, layer: str, table: str) -> list[dict]:
        path = self._log_path(layer, table)
        if not path.exists():
            return []
        return json.loads(path.read_text())

    def _check_schema(self, rows: list[dict], schema: dict[str, str]) -> None:
        for row in rows:
            for col, kind in schema.items():
                if col not in row:
                    raise SchemaError(f"missing column {col!r}")
                value = row[col]
                if value is None:
                    continue
                if kind == "string" and not isinstance(value, str):
                    raise SchemaError(f"column {col!r} expected string, got {type(value).__name__}")
                if kind == "number" and not isinstance(value, (int, float)):
                    raise SchemaError(f"column {col!r} expected number, got {type(value).__name__}")

    def write(
        self,
        layer: str,
        table: str,
        rows: list[dict],
        schema: dict[str, str],
        operation: str,
        metadata: dict | None = None,
    ) -> int:
        """Append a new version of a table. Returns the version number."""
        self._check_schema(rows, schema)
        log = self._read_log(layer, table)
        version = (log[-1]["version"] + 1) if log else 1
        table_dir = self._table_dir(layer, table)
        version_dir = table_dir / f"v{version:04d}"
        version_dir.mkdir(parents=True, exist_ok=True)
        with open(version_dir / "data.jsonl", "w") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        entry = {
            "version": version,
            "operation": operation,
            "rows": len(rows),
            "schema": schema,
            "metadata": metadata or {},
        }
        log.append(entry)
        table_dir.mkdir(parents=True, exist_ok=True)
        self._log_path(layer, table).write_text(json.dumps(log, indent=1))
        return version

    def read(self, layer: str, table: str, version: int | None = None) -> list[dict]:
        log = self._read_log(layer, table)
        if not log:
            raise KeyError(f"no such table: {layer}.{table}")
        if version is None:
            version = log[-1]["version"]
        path = self._table_dir(layer, table) / f"v{version:04d}" / "data.jsonl"
        if not path.exists():
            raise KeyError(f"no version {version} for {layer}.{table}")
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def current_version(self, layer: str, table: str) -> int | None:
        log = self._read_log(layer, table)
        return log[-1]["version"] if log else None

    def log(self, layer: str, table: str) -> list[dict]:
        return self._read_log(layer, table)

    def tables(self, layer: str) -> list[str]:
        layer_dir = self.root / layer
        if not layer_dir.exists():
            return []
        return sorted(p.name for p in layer_dir.iterdir() if p.is_dir())
