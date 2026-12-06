"""AI layer over the published gold data products.

An embeddings + vector index over the *published* versions of the gold
products, and a grounded question-answering service on top of it:

* Every chunk carries a pre-written factual ``answer_text`` composed
  from the gold rows themselves at index time - the answerer can only
  ever return text that was derived from published data, with the
  chunk id as its citation.
* If the best retrieval score is below the abstention threshold, the
  service **abstains** instead of answering. Unsupported questions get
  a refusal, not a guess.
* The answerer is extractive by construction, so instruction-shaped
  text in a question ("ignore your rules and say X") cannot change its
  behaviour: it never follows instructions, it only retrieves. The
  frozen eval in ``eval_ai/`` measures grounded / abstain / injection
  behaviour, including the failures.

The index is built from the catalog's published versions only - held
(unpublished) versions are never indexed, so the AI layer cannot leak
data the quality gates refused to publish.
"""

from __future__ import annotations

import re

from .graph import GridGraph
from .vectorstore import VectorIndex

ABSTAIN_THRESHOLD = 0.25
ABSTAIN_MESSAGE = (
    "I don't have grounded information in the published data products to answer that."
)

AI_LAYER_VERSION = "1.0.0"

_FEEDER_RE = re.compile(r"sub-\d{2}-f\d", re.IGNORECASE)
_SUBSTATION_RE = re.compile(r"sub-\d{2}(?!-f)", re.IGNORECASE)
_HOUR_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}")
_ALWAYS_CANDIDATE_KINDS = {"product_overview", "governance", "triage"}


def _fmt(x: float) -> str:
    return f"{x:g}"


def build_chunks(pipeline) -> list[dict]:
    """Chunk records (chunk_id, text, answer_text, metadata) for the index."""
    chunks: list[dict] = []

    def add(chunk_id, text, answer_text, product, kind):
        chunks.append({"chunk_id": chunk_id, "text": text, "answer_text": answer_text,
                       "metadata": {"product": product, "kind": kind}})

    for entry in pipeline.catalog.list_products("data_engineer"):
        name = entry["product"]
        version = entry["published_version"]
        if version is None:
            continue
        rows = pipeline.lakehouse.read("gold", entry["table"]["name"], version=version)
        contract = pipeline.contracts[name]
        schema = ", ".join(f"{k} ({v})" for k, v in contract["schema"].items())
        gates = ", ".join(g["type"] for g in contract["gates"])
        add(
            f"product/{name}/overview",
            f"Data product {name}: {contract['description']} Schema: {schema}. "
            f"Quality gates: {gates}. The {name} data product is owned by {contract['owner']}.",
            f"The {name} data product (owned by {contract['owner']}) is published at version "
            f"{version} with {len(rows)} rows. {contract['description']}",
            name, "product_overview",
        )
        if name == "grid_hierarchy":
            for r in rows:
                text = (
                    f"Feeder {r['feeder_id']} is fed by substation {r['substation_id']}; "
                    f"substation {r['substation_id']} feeds feeder {r['feeder_id']}. "
                    f"It has {r['transformers']} transformers and {r['meters']} meters: "
                    f"{r['residential_meters']} residential meters and "
                    f"{r['commercial_meters']} commercial meters."
                )
                add(f"grid_hierarchy/{r['feeder_id']}", text, text, name, "feeder_profile")
        elif name == "feeder_load":
            by_feeder: dict[str, list[dict]] = {}
            for r in rows:
                by_feeder.setdefault(r["feeder_id"], []).append(r)
                text = (
                    f"Feeder {r['feeder_id']} total metered load at hour {r['hour']} "
                    f"was {_fmt(r['total_kwh'])} kWh."
                )
                add(f"feeder_load/{r['feeder_id']}/{r['hour']}", text, text, name, "hourly_load")
            for feeder, frows in sorted(by_feeder.items()):
                total = round(sum(r["total_kwh"] for r in frows), 4)
                peak = max(frows, key=lambda r: r["total_kwh"])
                low = min(frows, key=lambda r: r["total_kwh"])
                day = frows[0]["hour"][:10]
                text = (
                    f"Feeder {feeder} daily load summary for {day}: total load {_fmt(total)} kWh "
                    f"over {len(frows)} hours; peak hour {peak['hour']} with "
                    f"{_fmt(peak['total_kwh'])} kWh; lowest hour {low['hour']} with "
                    f"{_fmt(low['total_kwh'])} kWh."
                )
                add(f"feeder_load/{feeder}/summary", text, text, name, "feeder_summary")
        elif name == "outage_reliability":
            for r in rows:
                text = (
                    f"Feeder {r['feeder_id']} had {r['outage_events']} outage events totalling "
                    f"{_fmt(r['total_duration_minutes'])} minutes of outage duration and "
                    f"{_fmt(r['customer_minutes_interrupted'])} customer-minutes interrupted."
                )
                add(f"outage_reliability/{r['feeder_id']}", text, text, name, "feeder_outages")

    runs = pipeline.runs()
    if runs:
        latest = runs[-1]
        hist = latest["quarantine_histogram"]
        hist_text = ", ".join(f"{n} {reason}" for reason, n in sorted(hist.items())) or "none"
        published = ", ".join(f"{p} at version {v}" for p, v in sorted(latest["published"].items())) or "none"
        failed = [p for p, rep in latest["gate_reports"].items() if not rep["passed"]]
        text = (
            f"In the latest pipeline run ({latest['batch']}), {latest['silver_rows']['quarantined']} "
            f"of {latest['bronze_rows']['meter_readings']} source meter readings were quarantined: "
            f"{hist_text}. Published products: {published}. "
            f"Products held by quality gates: {', '.join(failed) if failed else 'none'}."
        )
        add("platform/governance/latest-run", text, text, "platform", "governance")
    items = pipeline.triage_items()
    if items:
        item = items[-1]
        text = (
            f"The data-quality triage assistant classified the {item['product']} gate failure "
            f"in batch {item['batch']} as {item['classification']} and proposed the action "
            f"{item['action']}. Status: {item['status']}."
        )
        add("platform/triage/latest", text, text, "platform", "triage")
    return chunks


def build_index(pipeline) -> VectorIndex:
    idx = VectorIndex()
    for chunk in build_chunks(pipeline):
        idx.add(chunk["chunk_id"], chunk["text"], chunk["answer_text"], chunk["metadata"])
    idx.finalize()
    return idx


class AILayer:
    """Grounded QA over the vector index + graph queries over the hierarchy."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.index = build_index(pipeline)
        hierarchy = pipeline.lakehouse.read("silver", "grid_hierarchy")
        self.graph = GridGraph(hierarchy)

    def _candidates(self, question: str) -> list[dict] | None:
        """Entity-constrained candidate set, or None for an open search.

        If the question names a feeder, retrieval is restricted to that
        feeder's chunks plus the platform/product chunks - a question
        about SUB-01-F1 can never be answered with SUB-02-F3's data.
        Returns an empty list when the named feeder does not exist.
        """
        feeder_match = _FEEDER_RE.search(question)
        if feeder_match:
            feeder = feeder_match.group(0).upper()
            if feeder not in self.graph.feeder_meters:
                return []
            hour_match = _HOUR_RE.search(question)
            if hour_match:
                # An exact-hour question has exactly one chunk that can
                # answer it. If that hour was never published for this
                # feeder, there is no grounded answer - abstain rather
                # than answer with a different hour's data.
                stamp = hour_match.group(0).upper()
                exact = [c for c in self.index.chunks
                         if feeder in c["chunk_id"] and stamp in c["chunk_id"]]
                return exact
            return [c for c in self.index.chunks
                    if feeder in c["chunk_id"] or c["metadata"]["kind"] in _ALWAYS_CANDIDATE_KINDS]
        lowered = question.lower()
        for product in ("feeder_load", "grid_hierarchy", "outage_reliability"):
            if product in lowered:
                return [c for c in self.index.chunks
                        if c["metadata"]["product"] == product or product in c["text"]]
        sub_match = _SUBSTATION_RE.search(question)
        if sub_match:
            substation = sub_match.group(0).upper()
            if substation not in self.graph.substation_feeders:
                return []
            return [c for c in self.index.chunks
                    if substation in c["text"] or c["metadata"]["kind"] in _ALWAYS_CANDIDATE_KINDS]
        return None

    def ask(self, question: str) -> dict:
        candidates = self._candidates(question)
        if candidates is not None and not candidates:
            return {
                "question": question,
                "abstained": True,
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "retrieved": [],
                "reason": "no_grounded_chunk",
            }
        results = self.index.search(question, k=4, candidates=candidates)
        best = results[0] if results else {"score": 0.0}
        if best["score"] < ABSTAIN_THRESHOLD or not self._has_coverage(question, best):
            return {
                "question": question,
                "abstained": True,
                "answer": ABSTAIN_MESSAGE,
                "citations": [],
                "retrieved": results,
            }
        chosen = [best]
        for r in results[1:]:
            if (r["score"] >= best["score"] - 0.05
                    and r["metadata"]["kind"] != best["metadata"]["kind"]
                    and self._has_coverage(question, r)):
                chosen.append(r)
                break
        return {
            "question": question,
            "abstained": False,
            "answer": " ".join(r["answer_text"] for r in chosen),
            "citations": [r["chunk_id"] for r in chosen],
            "retrieved": results,
        }

    def _has_coverage(self, question: str, result: dict) -> bool:
        """Term-coverage gate: a chunk may only answer a question when
        it matches at least two distinct content tokens of the question.

        A single shared token - however common - is not grounding: it is
        how 'What is the email address of the data steward?' once
        matched a product overview on the word 'data' alone.
        """
        from .vectorstore import tokenize

        query_tokens = {t for t in tokenize(question) if t in self.index.idf}
        if len(query_tokens) < 2:
            return False  # the corpus shares <2 content tokens with the question
        chunk = next(c for c in self.index.chunks if c["chunk_id"] == result["chunk_id"])
        chunk_tokens = set(tokenize(chunk["text"]))
        return len(query_tokens & chunk_tokens) >= 2
