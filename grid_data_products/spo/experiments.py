"""Append-only experiment log for the SPO layer.

One JSON object per training run: run id, model family, candidate,
parameters, holdout metrics, and the fingerprint of the dataset the
run trained on. The log is the audit trail behind every registry
decision - a promoted model can always be traced to the run and the
data that produced it. Deliberately a plain JSONL file (the
lifecycle layer already demonstrates MLflow elsewhere in this repo).
"""

from __future__ import annotations

import json
from pathlib import Path


class ExperimentLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._seq = 0
        if self.path.exists():
            self._seq = sum(1 for _ in self.path.open())

    def record(self, family: str, candidate: str, params: dict,
               metrics: dict, dataset_hash: str, degraded: bool = False) -> dict:
        self._seq += 1
        entry = {
            "run_id": f"spo-{family}-{self._seq:03d}",
            "family": family,
            "candidate": candidate,
            "degraded": degraded,
            "params": params,
            "metrics": metrics,
            "dataset_sha256": dataset_hash,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()
                if line.strip()]
