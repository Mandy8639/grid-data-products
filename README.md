# Grid Data Products

A Databricks-style **data-products platform** for utility grid data: a bronze → silver → gold
**medallion lakehouse**, governed **data products** published under **data contracts** with
**quality gates**, a Unity-Catalog-shaped registry with **role-based access**, a **FastAPI**
service and web dashboard, and an **AI data-quality triage assistant** whose remediations stay
behind a **human approval gate** — all measured by tests and a frozen eval.

**Live demo:** https://mandy8639.github.io/grid-data-products/
(static snapshot of a real pipeline run — no server)

Built for a Southern Company *Application Developer – AI & Data Products* posting. That team's
own published model (Data + AI Summit, "Powering the Grid") is a Databricks lakehouse run as
**data products** — "defined schema + business meaning, governed access + quality controls,
reusable transformation logic" — including a Grid Hierarchy Data Product. This repo implements
that operating model end to end on synthetic data.

## The story the demo tells

1. **Day 1 (clean delivery):** 5,184 AMI readings land in bronze, clean through silver, and all
   three gold data products publish at v1.
2. **Day 2 (defect delivery):** the same feed arrives with 39 planted defects — duplicates,
   nulls, negative readings, unknown ("orphan") meters, late records. Silver **quarantines
   every bad row with a machine-readable reason**; nothing is silently dropped.
3. **The gate holds the line:** the `feeder_load` contract caps a delivery's quarantine rate at
   0.5%. Day 2 breaches it (39 / 5,207 = 0.75%), so the new version is **not published** —
   consumers keep reading v1 — and a triage item opens.
4. **AI triage, human gate:** the assistant classifies the failure
   (`MIXED_QUALITY_REGRESSION` — five defect classes, none dominant), states its signals and a
   root-cause hypothesis, and proposes the playbook remediation. **Nothing is applied until a
   data steward approves it.** Approval triggers a corrected redelivery and reprocess; every
   gate passes and `feeder_load` publishes at v3.

## Architecture

```
source batches ──► BRONZE ──► SILVER ──► GOLD ──► CATALOG ──► API / dashboard
 (AMI, assets,      raw,       cleaned,   3 data    governed    FastAPI +
  outages)          as-is      quarantined products  registry    static demo
                                  │          │          │
                                  └──── quality gates (data contracts) ────┘
                                             │ fail
                                             ▼
                                  AI TRIAGE ASSISTANT ──► human approval ──► redelivery + reprocess
```

| Layer / piece | Where | What it does |
|---|---|---|
| Synthetic sources | `grid_data_products/generate.py` | Deterministic (seeded) grid hierarchy — 3 substations → 9 feeders → 36 transformers → 216 meters — AMI interval readings, outage events, and a defect batch with an exact manifest |
| Lakehouse store | `grid_data_products/lakehouse.py` | Delta-shaped tables: versioned data files + a JSON transaction log, schema enforcement on write, time-travel reads |
| Medallion pipeline | `grid_data_products/pipeline.py` | Bronze ingest → silver cleaning + quarantine → gold product builds → contract gates → publish or hold |
| Data contracts | `contracts/*.json`, `grid_data_products/contracts.py` | Per-product schema + gates: completeness, uniqueness, range, referential, row count, quarantine rate |
| Governance | `grid_data_products/catalog.py` | Unity-Catalog-shaped registry; roles (`data_engineer`, `data_steward`, `analyst`, `business_user`) gate layer reads, publishing, and approvals |
| Triage assistant | `grid_data_products/triage.py` | Deterministic classifier over the failure context (8 classes, fixed remediation playbook); every verdict requires human approval |
| Service | `grid_data_products/api.py` | FastAPI: catalog, product data (published-version reads for consumers, versioned reads for engineers), quarantine audit, quality report, pipeline runs, triage queue + approve |
| Databricks form | `databricks/` | The same pipeline as a Databricks notebook (Spark + Delta + Unity Catalog) plus a Jobs API definition (daily schedule, failure notifications) |
| Demo | `docs/` | Static GitHub Pages snapshot exported from a real run by `scripts/export_snapshot.py` |

### The three data products

| Product | Contents | Contract highlights |
|---|---|---|
| `grid_hierarchy` | One row per feeder: substation, transformer and meter counts by service type | row count, feeder uniqueness |
| `feeder_load` | Hourly aggregated metered load per feeder | completeness, uniqueness, non-negative, **quarantine rate ≤ 0.5%** |
| `outage_reliability` | Per-feeder outage events, duration, customer-minutes interrupted (SAIDI/SAIFI inputs) | row count, uniqueness, non-negative |

## How the JD keywords map to this build

| Posting language | In this repo |
|---|---|
| "data products: trusted, reusable, well-governed data assets" | The catalog + contracts + publish rule above |
| "applications and pipelines that deliver them" | Medallion pipeline; Databricks job form in `databricks/` |
| "Databricks applications" | Databricks notebook + Jobs definition mirroring the local pipeline |
| "web applications, APIs, integrations" | FastAPI service; the Pages dashboard; multi-source ingestion (AMI head-end, asset registry, outage system) |
| "reimagine them, using AI and automation" | Triage assistant automating data-quality incident handling |
| "more trustworthy through better data quality" | Silver quarantine with reasons + contract quality gates |
| "intelligent, self-monitoring solutions" | Gate failures open triage items automatically; the run/quality endpoints are the monitoring surface |
| "70% development / 30% production support" | The triage queue *is* the production-support workflow: classify, propose, approve, reprocess |
| "full technology stack… secure backend services" | Role-based access on every read path; versioned reads restricted |
| "Agile… DevOps" | GitHub Actions CI (tests + frozen eval on every push) |

## Frozen eval — 40/40

`eval/cases.json` is frozen (v1, 2026-12-02): 40 labelled failure contexts, 5 per class across
the assistant's 8 classes (duplicate surge, null spike, range violation, orphan records, late
data, schema drift, freshness breach, mixed regression). Each case checks the classification
**and** the playbook action. Run: `.venv/bin/python -m eval.run_eval`.

## Tests — 54 passing

`.venv/bin/python -m pytest tests/ -q` — generator determinism and defect-manifest exactness,
lakehouse versioning/schema enforcement, every gate type, the catalog access matrix, the full
pipeline story (publish → hold → approve → republish), the triage classifier, and the API
surface including its 403s.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m grid_data_products.cli demo --root platform_data   # clean + defect runs, JSON summary
.venv/bin/python -m uvicorn grid_data_products.api:app --port 8000     # API + triage queue
.venv/bin/python -m eval.run_eval                                      # frozen eval
.venv/bin/python scripts/export_snapshot.py                            # regenerate the demo snapshot
```

## Honesty notes

- **All data is synthetic** and generated deterministically; no real utility, customer, or
  operational data is used, and there is no affiliation with Southern Company or Databricks.
- The local engine is a dependency-light stand-in that mirrors Databricks semantics (Delta-style
  versioned tables, medallion layers, catalog governance) so the whole platform runs anywhere;
  `databricks/` carries the same pipeline in Databricks form. This repo does **not** claim
  production Databricks operation.
- The triage classifier is deterministic by design: in production an LLM would draft the
  incident narrative over the same structured context, but the classification contract the eval
  measures is kept model-free so the eval is reproducible.
