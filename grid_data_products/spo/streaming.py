"""Simulated AMI stream ingestion with exactly-once effect.

This is an in-process simulation - no Kafka, no broker. It models
the two failure modes that make real stream processing hard, and
handles both deterministically:

* **Duplicate delivery** - the same ``event_id`` delivered twice.
  Duplicates are recognised by id and never touch the aggregates,
  so the *effect* of the stream is exactly-once even though the
  delivery is at-least-once.
* **Late records** - a new event whose interval is already closed
  (at or before the watermark). The event is applied, and the
  affected aggregate is *restated*: a restatement record captures
  the before/after values, so downstream consumers can see exactly
  what changed and why. Nothing is silently overwritten.
"""

from __future__ import annotations


class StreamProcessor:
    def __init__(self):
        self._seen: set[str] = set()
        self.aggregates: dict[tuple[str, str], dict] = {}
        self.watermark: str | None = None
        self.received = 0
        self.accepted = 0
        self.duplicates = 0
        self.restatements: list[dict] = []

    def advance_watermark(self, ts: str) -> None:
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts

    def ingest(self, event: dict) -> str:
        """Process one delivery. Returns accepted | duplicate."""
        self.received += 1
        if event["event_id"] in self._seen:
            self.duplicates += 1
            return "duplicate"
        self._seen.add(event["event_id"])
        self.accepted += 1
        key = (event["feeder_id"], event["interval_start"])
        agg = self.aggregates.setdefault(key, {"kwh": 0.0, "readings": 0})
        late = (self.watermark is not None
                and event["interval_start"] <= self.watermark)
        before = round(agg["kwh"], 4)
        agg["kwh"] = round(agg["kwh"] + event["kwh"], 4)
        agg["readings"] += 1
        if late:
            self.restatements.append({
                "feeder_id": key[0],
                "interval_start": key[1],
                "event_id": event["event_id"],
                "before_kwh": before,
                "after_kwh": agg["kwh"],
                "delta_kwh": round(agg["kwh"] - before, 4),
            })
        return "accepted"

    def summary(self) -> dict:
        return {
            "received": self.received,
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "restatements": len(self.restatements),
            "aggregate_keys": len(self.aggregates),
            "watermark": self.watermark,
        }


def reference_aggregates(events: list[dict]) -> dict[tuple[str, str], dict]:
    """Aggregates computed directly from the deduplicated base set.

    The frozen eval asserts the processor's output equals this -
    the stream machinery must be a no-op relative to the truth.
    """
    out: dict[tuple[str, str], dict] = {}
    for e in events:
        key = (e["feeder_id"], e["interval_start"])
        agg = out.setdefault(key, {"kwh": 0.0, "readings": 0})
        agg["kwh"] = round(agg["kwh"] + e["kwh"], 4)
        agg["readings"] += 1
    return out


def run_delivery(delivery: list[dict], manifest: dict) -> StreamProcessor:
    """Drive a processor through a planted delivery (see data.py).

    The watermark advances after the on-time phase, exactly where
    ``stream_delivery`` places the phase boundary.
    """
    proc = StreamProcessor()
    boundary = manifest["on_time_deliveries"]
    for i, event in enumerate(delivery):
        if i == boundary:
            proc.advance_watermark(manifest["watermark_after_first_phase"])
        proc.ingest(event)
    return proc
