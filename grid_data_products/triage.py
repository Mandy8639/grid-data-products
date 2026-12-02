"""AI data-quality triage assistant.

When a quality gate fails, this assistant reads the failure context -
which gates failed, the quarantine reason histogram, freshness lag -
classifies the failure into an operational class, states the signals
behind the classification, and proposes a remediation from a fixed
playbook. It never applies anything itself: every proposal waits for a
human approval (see ``Pipeline.approve_remediation``).

The classifier is deterministic by design. In production this layer is
where an LLM would draft the incident summary over the same structured
context; the classification contract (class + playbook action) is what
the frozen eval in ``eval/`` measures, and it is kept model-free so the
eval is reproducible.
"""

from __future__ import annotations

CLASSES = (
    "DUPLICATE_SURGE",
    "NULL_SPIKE",
    "RANGE_VIOLATION",
    "ORPHAN_RECORDS",
    "LATE_DATA",
    "SCHEMA_DRIFT",
    "FRESHNESS_BREACH",
    "MIXED_QUALITY_REGRESSION",
)

PLAYBOOK = {
    "DUPLICATE_SURGE": {
        "action": "enable_idempotent_ingest",
        "remediation": "Enforce idempotent ingestion on the (meter_id, interval_start) natural key at the source connector, then request a clean redelivery of the affected batch and reprocess.",
    },
    "NULL_SPIKE": {
        "action": "enforce_source_contract",
        "remediation": "Reject null measure values at the source contract, alert the source-system owner, request redelivery of the affected intervals and reprocess.",
    },
    "RANGE_VIOLATION": {
        "action": "fix_source_validation",
        "remediation": "Fix the source-side validation that let out-of-range values through (likely a sign/unit fault in the head-end export), request redelivery and reprocess.",
    },
    "ORPHAN_RECORDS": {
        "action": "register_or_hold_orphans",
        "remediation": "Hold orphan records in quarantine, register the unknown meters in the grid hierarchy if they are legitimate assets, then reprocess; escalate to metering operations if they are not.",
    },
    "LATE_DATA": {
        "action": "repair_watermark_redeliver",
        "remediation": "Repair the delivery watermark/schedule at the source, accept the late records through the late-arrival path with an updated freshness note, and reprocess.",
    },
    "SCHEMA_DRIFT": {
        "action": "review_schema_contract",
        "remediation": "Stop the line: compare the delivered schema against the registered contract, agree the change with the source owner, version the contract, then reprocess. Never silently coerce a drifted schema.",
    },
    "FRESHNESS_BREACH": {
        "action": "repair_pipeline_schedule",
        "remediation": "Repair the pipeline schedule/orchestration failure that breached the freshness SLA, backfill the missed window, and reprocess.",
    },
    "MIXED_QUALITY_REGRESSION": {
        "action": "full_source_redelivery",
        "remediation": "No single dominant cause: request a full clean redelivery from the source system, hold the new version unpublished until gates pass, and open a source-quality review.",
    },
}

_REASON_TO_CLASS = {
    "duplicate": "DUPLICATE_SURGE",
    "null_value": "NULL_SPIKE",
    "range_violation": "RANGE_VIOLATION",
    "orphan_record": "ORPHAN_RECORDS",
    "late_arrival": "LATE_DATA",
}


class TriageAssistant:
    def classify(self, context: dict) -> dict:
        histogram: dict = context.get("quarantine_histogram", {}) or {}
        total_q = sum(histogram.values())
        signals: list[str] = []

        if context.get("schema_errors", 0) > 0:
            signals.append(f"{context['schema_errors']} schema errors on ingest")
            return self._verdict("SCHEMA_DRIFT", signals, context)

        if total_q == 0 and context.get("freshness_lag_hours", 0) > context.get("freshness_sla_hours", 24):
            signals.append(
                f"freshness lag {context['freshness_lag_hours']}h exceeds SLA {context.get('freshness_sla_hours', 24)}h with a clean quarantine"
            )
            return self._verdict("FRESHNESS_BREACH", signals, context)

        if total_q > 0:
            dominant_reason, dominant_count = max(histogram.items(), key=lambda kv: kv[1])
            share = dominant_count / total_q
            signals.append(f"dominant quarantine reason {dominant_reason}: {dominant_count}/{total_q} ({share:.0%})")
            if share >= 0.5 and dominant_reason in _REASON_TO_CLASS:
                return self._verdict(_REASON_TO_CLASS[dominant_reason], signals, context)
            signals.append("no single reason reaches 50% of quarantined rows")
            return self._verdict("MIXED_QUALITY_REGRESSION", signals, context)

        signals.append("gate failed without quarantine or freshness signals")
        return self._verdict("MIXED_QUALITY_REGRESSION", signals, context)

    def _verdict(self, classification: str, signals: list[str], context: dict) -> dict:
        play = PLAYBOOK[classification]
        return {
            "classification": classification,
            "action": play["action"],
            "remediation": play["remediation"],
            "signals": signals,
            "root_cause_hypothesis": self._hypothesis(classification, context),
            "requires_human_approval": True,
        }

    def _hypothesis(self, classification: str, context: dict) -> str:
        product = context.get("product", "the product")
        return {
            "DUPLICATE_SURGE": f"A redelivery or retry at the source connector resent records for {product}'s inputs; ingestion is not idempotent on the natural key.",
            "NULL_SPIKE": f"The source export for {product}'s inputs began emitting empty measure fields - a source-side contract break, not a pipeline fault.",
            "RANGE_VIOLATION": f"Out-of-range values in {product}'s inputs point to a sign/unit fault in the source export rather than real consumption.",
            "ORPHAN_RECORDS": f"Records arrived for meters missing from the grid hierarchy - either unregistered new assets or a wrong source extract for {product}.",
            "LATE_DATA": f"Records for an earlier window arrived in this batch - the source delivery schedule or watermark slipped.",
            "SCHEMA_DRIFT": f"The delivered schema no longer matches the registered contract for {product}'s inputs.",
            "FRESHNESS_BREACH": f"No data-quality fault: the pipeline or its schedule failed, so {product} breached its freshness SLA.",
            "MIXED_QUALITY_REGRESSION": f"Several independent quality faults hit {product}'s inputs at once - treat as a source-system regression, not a single bug.",
        }[classification]

    def open_item(self, product: str, gate_report: dict, quarantine_histogram: dict,
                  source_rows: int, quarantined_rows: int, batch: str) -> dict:
        context = {
            "product": product,
            "quarantine_histogram": quarantine_histogram,
            "source_rows": source_rows,
            "quarantined_rows": quarantined_rows,
        }
        verdict = self.classify(context)
        failed = [g["type"] for g in gate_report["gates"] if not g["passed"]]
        return {
            "id": f"triage-{product}-{batch}",
            "product": product,
            "batch": batch,
            "failed_gates": failed,
            "status": "awaiting_approval",
            **verdict,
        }
