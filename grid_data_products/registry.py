"""Lifecycle registry for the AI layer.

MLOps in miniature, with the same honesty rules as the data catalog:
the registry records the retrieval layer's version, the frozen eval it
was measured by, its exact score, and its promotion state. Promotion
is mechanical - an entry is ``promoted`` only when its frozen eval
passed in full; anything less stays a ``candidate`` with the score it
actually got. The registry never rounds a score up and never promotes
on a partial pass.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "registry" / "ai_registry.json"


class AIRegistry:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        if self.path.exists():
            self._state = json.loads(self.path.read_text())
        else:
            self._state = {"entries": []}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._state, indent=1))

    def register(self, *, name: str, version: str, kind: str, eval_suite: str,
                 eval_passed: int, eval_total: int, artifact: str) -> dict:
        state = "promoted" if eval_total > 0 and eval_passed == eval_total else "candidate"
        entry = {
            "name": name,
            "version": version,
            "kind": kind,
            "eval_suite": eval_suite,
            "eval_score": {"passed": eval_passed, "total": eval_total},
            "state": state,
            "artifact": artifact,
            "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._state["entries"] = [e for e in self._state["entries"]
                                  if not (e["name"] == name and e["version"] == version)]
        self._state["entries"].append(entry)
        self._save()
        return entry

    def entries(self) -> list[dict]:
        return [dict(e) for e in self._state["entries"]]

    def get(self, name: str) -> dict | None:
        for e in self._state["entries"]:
            if e["name"] == name:
                return dict(e)
        return None
