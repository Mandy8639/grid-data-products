"""A Unity-Catalog-shaped governance registry.

The catalog is the governed front door to the lakehouse: it records each
data product's owner, contract, schema, published version and freshness,
and it enforces role-based access the way Unity Catalog enforces grants.

Roles:
  * ``data_engineer`` - read every layer, publish new versions.
  * ``data_steward``  - read every layer, approve triage remediations.
  * ``analyst``       - read published gold products only.
  * ``business_user`` - read published gold products only (no quarantine).
"""

from __future__ import annotations

import json
from pathlib import Path

ROLES = ("data_engineer", "data_steward", "analyst", "business_user")
_GOLD_READERS = set(ROLES)
_PRIVILEGED = {"data_engineer", "data_steward"}


class AccessDenied(PermissionError):
    pass


class Catalog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.exists():
            self._state = json.loads(self.path.read_text())
        else:
            self._state = {"products": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._state, indent=1))

    def register(self, contract: dict) -> None:
        name = contract["product"]
        entry = self._state["products"].get(name, {})
        entry.update(
            {
                "product": name,
                "owner": contract["owner"],
                "description": contract["description"],
                "table": contract["table"],
                "schema": contract["schema"],
                "published_version": entry.get("published_version"),
                "status": entry.get("status", "unpublished"),
            }
        )
        self._state["products"][name] = entry
        self._save()

    def publish(self, product: str, version: int) -> None:
        entry = self._state["products"][product]
        entry["published_version"] = version
        entry["status"] = "published"
        self._save()

    def mark_gate_failed(self, product: str) -> None:
        entry = self._state["products"][product]
        entry["status"] = "gate_failed"
        self._save()

    def get(self, product: str) -> dict:
        if product not in self._state["products"]:
            raise KeyError(f"unknown product: {product}")
        return dict(self._state["products"][product])

    def list_products(self, role: str) -> list[dict]:
        self._require_role(role)
        return [dict(e) for e in self._state["products"].values()]

    def _require_role(self, role: str) -> None:
        if role not in ROLES:
            raise AccessDenied(f"unknown role: {role}")

    def can_read(self, role: str, layer: str) -> bool:
        self._require_role(role)
        if layer == "gold":
            return role in _GOLD_READERS
        return role in _PRIVILEGED

    def require_read(self, role: str, layer: str) -> None:
        if not self.can_read(role, layer):
            raise AccessDenied(f"role {role} may not read layer {layer}")

    def require_publish(self, role: str) -> None:
        self._require_role(role)
        if role != "data_engineer":
            raise AccessDenied(f"role {role} may not publish data products")

    def require_approve(self, role: str) -> None:
        self._require_role(role)
        if role not in _PRIVILEGED:
            raise AccessDenied(f"role {role} may not approve remediations")
