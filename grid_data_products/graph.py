"""Knowledge-graph layer over the grid hierarchy.

The hierarchy the source systems deliver is already a graph -
substation -> feeder -> transformer -> meter - plus two more edge
families this layer adds: **lineage** (which gold data products are
built from which silver tables) and **impact** (which graph nodes a
quarantined delivery touches). The graph is built from the same
``grid_hierarchy`` rows the pipeline cleans, so it can never drift from
the lakehouse it describes.

Queries are exact set/sequence lookups - no ranking, no guessing - and
are covered by the frozen exact-match eval in ``eval_graph/``.
"""

from __future__ import annotations

# Product -> silver source tables (the pipeline's actual build inputs).
PRODUCT_LINEAGE = {
    "grid_hierarchy": ["silver.grid_hierarchy"],
    "feeder_load": ["silver.meter_readings", "silver.grid_hierarchy"],
    "outage_reliability": ["silver.outage_events", "silver.grid_hierarchy"],
}


class GridGraph:
    def __init__(self, hierarchy: list[dict]):
        self.meter: dict[str, dict] = {}
        self.transformer_meters: dict[str, list[str]] = {}
        self.feeder_transformers: dict[str, list[str]] = {}
        self.feeder_meters: dict[str, list[str]] = {}
        self.substation_feeders: dict[str, list[str]] = {}
        self.feeder_substation: dict[str, str] = {}
        for r in hierarchy:
            self.meter[r["meter_id"]] = r
            self.transformer_meters.setdefault(r["transformer_id"], []).append(r["meter_id"])
            self.feeder_meters.setdefault(r["feeder_id"], []).append(r["meter_id"])
            if r["transformer_id"] not in self.feeder_transformers.setdefault(r["feeder_id"], []):
                self.feeder_transformers[r["feeder_id"]].append(r["transformer_id"])
            if r["feeder_id"] not in self.substation_feeders.setdefault(r["substation_id"], []):
                self.substation_feeders[r["substation_id"]].append(r["feeder_id"])
            self.feeder_substation[r["feeder_id"]] = r["substation_id"]
        for mapping in (self.transformer_meters, self.feeder_meters,
                        self.feeder_transformers, self.substation_feeders):
            for key in mapping:
                mapping[key] = sorted(mapping[key])

    # -- counts ------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "substations": len(self.substation_feeders),
            "feeders": len(self.feeder_meters),
            "transformers": len(self.transformer_meters),
            "meters": len(self.meter),
            "edges": (
                sum(len(v) for v in self.substation_feeders.values())
                + sum(len(v) for v in self.feeder_transformers.values())
                + sum(len(v) for v in self.transformer_meters.values())
            ),
        }

    # -- traversal -----------------------------------------------------------
    def meters_under_feeder(self, feeder_id: str) -> list[str]:
        return list(self.feeder_meters[feeder_id])

    def meters_under_transformer(self, transformer_id: str) -> list[str]:
        return list(self.transformer_meters[transformer_id])

    def meters_under_substation(self, substation_id: str) -> list[str]:
        out: list[str] = []
        for feeder in self.substation_feeders[substation_id]:
            out.extend(self.feeder_meters[feeder])
        return sorted(out)

    def feeders_under_substation(self, substation_id: str) -> list[str]:
        return list(self.substation_feeders[substation_id])

    def transformers_under_feeder(self, feeder_id: str) -> list[str]:
        return list(self.feeder_transformers[feeder_id])

    def what_feeds_feeder(self, feeder_id: str) -> dict:
        """Upstream view: the substation that feeds a feeder."""
        return {"feeder_id": feeder_id, "substation_id": self.feeder_substation[feeder_id]}

    def lineage_path(self, meter_id: str) -> list[str]:
        """Meter -> transformer -> feeder -> substation, in that order."""
        r = self.meter[meter_id]
        return [r["meter_id"], r["transformer_id"], r["feeder_id"], r["substation_id"]]

    def product_lineage(self, product: str) -> list[str]:
        return list(PRODUCT_LINEAGE[product])

    # -- impact ---------------------------------------------------------------
    def impact_of_quarantine(self, quarantine_rows: list[dict]) -> dict:
        """Which part of the grid a quarantined delivery touches.

        Rows whose meter exists in the graph resolve to their feeder and
        substation; orphan rows (meters the graph has never seen) are
        reported separately - they are impact on *reference data*, not
        on a physical feeder.
        """
        meters, feeders, substations, unknown = set(), set(), set(), set()
        for row in quarantine_rows:
            meter_id = row["meter_id"]
            if meter_id in self.meter:
                meters.add(meter_id)
                feeders.add(self.meter[meter_id]["feeder_id"])
                substations.add(self.meter[meter_id]["substation_id"])
            else:
                unknown.add(meter_id)
        return {
            "meters": sorted(meters),
            "feeders": sorted(feeders),
            "substations": sorted(substations),
            "unknown_meters": sorted(unknown),
            "quarantined_rows": len(quarantine_rows),
        }
