# Grid Data Products

A Databricks-style **data-products platform** for utility grid data: a bronze → silver → gold
**medallion lakehouse**, governed **data products** published under **data contracts** with
**quality gates**, a Unity-Catalog-shaped registry with **role-based access**, a **FastAPI**
service and web dashboard, and an **AI data-quality triage assistant** whose remediations stay
behind a **human approval gate** — all measured by tests and a frozen eval.

**Live demo:** https://mandy8639.github.io/grid-data-products/
(static snapshot of a real pipeline run — no server)

**Extension (Dec 2026, for an Inception/G42 Data Engineer — AI & Data Engineering posting):**
an **AI layer over the gold products** (embeddings + pgvector-shaped vector index + a grounded,
abstaining RAG API), a **knowledge-graph layer** over the grid hierarchy, the pipeline's
**PySpark form executed on a real local Spark session** and reconciled row-for-row against the
local engine, and **one-system LLMOps wiring** — a single CI gate over every frozen eval, a
lifecycle registry for the retrieval layer, and a Docker deployment. Details in
[BUILD_REPORT.md](BUILD_REPORT.md).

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
| AI layer (extension) | `grid_data_products/vectorstore.py`, `grid_data_products/rag.py` | Feature-hashed embeddings + cosine vector index over the **published** gold products; grounded, cited, abstaining QA (`POST /ai/ask`). The ingestion path also emits real pgvector DDL + INSERTs (`sql/ai_chunks_pgvector.sql`) |
| Knowledge graph (extension) | `grid_data_products/graph.py` | The grid hierarchy as a graph — substation → feeder → transformer → meter — with traversal, lineage and quarantine-impact queries (`/graph/*`) |
| Lifecycle registry (extension) | `grid_data_products/registry.py`, `registry/ai_registry.json` | Records the retrieval layer's version, frozen-eval score and promotion state; promotion is mechanical (full-pass eval only) |
| Executed PySpark (extension) | `spark/run_spark_pipeline.py`, `spark/results.json` | The notebook's logic run on a real local Spark session (PySpark 3.5.3, local[2]) with per-stage measured counts/timings, reconciled against the local engine |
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

## How the Inception (G42) JD maps to the extension

| Posting language | In this repo after the extension |
|---|---|
| "Build RAG pipelines, embeddings, vector database integrations" | AI layer: embeddings + vector index over the published gold products; pgvector ingestion SQL generated for the same chunks (`sql/`) |
| "knowledge graph solutions" | `graph.py`: hierarchy graph with traversal / lineage / impact queries + frozen exact-match eval |
| "Strong proficiency in Python, SQL, PySpark" | PySpark form **executed** on a real Spark session and reconciled (`spark/results.json`); SQL via the pgvector artifact and the portfolio's text-to-sql work |
| "scalable data pipelines, ETL/ELT workflows" | Medallion pipeline run at measured scale on two engines (local + Spark), counts/timings committed |
| "MLOps and DevOps: CI/CD, model lifecycle management, containerized deployments" | Single CI gate over tests + 3 frozen evals; lifecycle registry with mechanical promotion; Dockerfile + compose for the whole stack |
| "data quality, reliability, governance" | Unchanged core: contracts, quality gates, quarantine-with-reasons, governed catalog — now also the AI layer's grounding rule (held versions are never indexed) |
| "Azure Databricks / Azure Fabric / Agent Foundry / Kafka / Kubernetes / GraphQL / N8N / Hadoop / Flink" | **Not claimed** — see the honesty notes. The Databricks-form notebook exists and its logic was executed locally on Spark; that is the whole claim |

## Frozen eval — 40/40

`eval/cases.json` is frozen (v1, 2026-12-02): 40 labelled failure contexts, 5 per class across
the assistant's 8 classes (duplicate surge, null spike, range violation, orphan records, late
data, schema drift, freshness breach, mixed regression). Each case checks the classification
**and** the playbook action. Run: `.venv/bin/python -m eval.run_eval`.

## Extension evals — AI layer 25/25, knowledge graph 11/11

Two more frozen, **hash-locked** suites (each runner verifies its `cases.json` sha256 before
running and refuses a modified file):

- `eval_ai/` (v1, frozen 2026-12-05) — 25 cases for the RAG layer: 14 grounded (facts +
  citations required), 7 abstain (unsupported questions must be refused), 4 injection
  (instruction payloads in the question must not change the grounded answer). First run scored
  24/25 — one abstain case leaked through on a single shared token ("data"); a general
  term-coverage gate (a chunk must match ≥2 distinct question content tokens) closed it, and
  the suite now passes 25/25 with the case file untouched.
- `eval_graph/` (v1, frozen 2026-12-05) — 11 exact-match cases: traversal sets, lineage
  paths, product lineage, graph stats, and the quarantine-impact query over the defect
  batch's real quarantine table.

**One CI gate:** `bash scripts/ci_gate.sh` runs the tests and all three frozen suites; GitHub
Actions runs the same gate. The retrieval layer's lifecycle registry entry
(`registry/ai_registry.json`) records its 25/25 score and `promoted` state.

## Customer Lifecycle Models — second extension (NRG build)

A classical-ML layer on the same platform discipline, aimed at a retail-energy
**Customer Lifecycle Optimization** brief. The operating form is Spark + MLflow + a model
registry — the shape of a managed lakehouse ML workflow — implemented locally; nothing here
runs on, or claims to be, a managed cloud platform.

- **Frozen customer dataset as a gold product** (`lifecycle_data/dataset/v0001/`): 6,000
  synthetic retail-energy customers from a seeded, stdlib-only generative process —
  byte-identical regeneration, sha256-locked. Tenure, usage, billing, arrears, service
  contacts, plan type, contract position; churn prevalence 18.0%, upgrade prevalence 10.45%.
  A stratified 60/20/20 split is frozen into the product's `split` column so the
  scikit-learn and Spark ML runs use *identical* rows.
- **Churn + propensity models** (`grid_data_products/lifecycle/`): a 7-configuration grid
  per target fitted on train and selected on **validation only**; the holdout is scored
  exactly once. Churn: logistic regression (C=0.2), holdout **AUC 0.7424**. Propensity:
  logistic regression (C=0.05), holdout **AUC 0.6510**. Honest baselines beside both: the
  churn hand rule reaches AUC 0.7214 — the model's margin is a thin **+0.021** — and the
  hand rule's F1 (0.4105) **beats** the model's F1 at the 0.5 threshold (0.2180); the
  calibrated propensity model's F1 at 0.5 is **0.0** (it ranks, but at a 10% base rate it
  almost never crosses 0.5, and its raw accuracy is below the majority baseline's). All of
  that is in `lifecycle_data/results.json`, unmassaged.
- **Calibration measured both ways**: churn Brier 0.1297 → 0.1292, ECE 0.0224 → 0.0194;
  propensity Brier 0.0880 → 0.0877 but ECE 0.0110 → 0.0175 — slightly worse, reported as-is.
- **Explainability checked against ground truth**: permutation importance on validation
  finds the planted drivers — arrears first for churn, EV ownership first for propensity.
- **PySpark ML, executed and reconciled** (`spark/run_spark_lifecycle.py`): Spark ML
  logistic regression and GBT on the identical frozen splits — churn AUC 0.7427 / 0.7139,
  propensity 0.6471 / 0.6189, each within 0.017 of the scikit-learn default-config anchors.
  A local Spark session, not a cloud workspace run.
- **MLflow registry**: both chosen models logged and registered in a local file store
  (`lifecycle-churn-model` v1, `lifecycle-propensity-model` v1, read back in
  `lifecycle_data/registry_summary.json`).
- **Serving + monitoring**: the exact evaluated pipelines packaged as a versioned bundle
  (`lifecycle_data/serving/v1/`) behind `POST /lifecycle/score`; a drift report
  (`lifecycle_data/monitoring/`) flags a planted harsher-season batch — arrears PSI 1.06,
  price PSI 1.02, score PSI 0.35.
- **Retention-offer A/B worked example**: the dataset embeds a randomised trial over
  4,197 eligible customers. Retention 74.76% control vs 79.26% treatment — **+4.49pp, 95%
  CI [+1.95, +7.03]pp, p=0.000541**, Cohen's h 0.107, achieved power 0.93 against a
  pre-stated plan (1,749/arm for a 4pp lift). Significant — and reported with the same
  machinery that reported a null in the care-agent pack.
- **Frozen eval** `eval_lifecycle/` (v1, 2026-12-06, hash-locked): **13/13** — dataset
  lock, prevalence, split stratification, selection discipline, both models' holdout
  metrics (including the two unflattering frozen facts above), calibration, explainability,
  Spark reconciliation, registry round-trip, serving, monitoring, and the trial analysis.
  The CI gate now runs all four frozen suites.

## SPO Analytics — third extension (Entergy build)

A utility-analytics layer in the shape of a System Planning & Operations (SPO) team's
work — classic production-ML plumbing, dashboards/reporting and data integration on the
same synthetic grid. **Synthetic-data project work**, built to the platform's discipline:
frozen evals first, a registry gate that can refuse, and honest non-coverage stated below.

- **Gated ML model lifecycle** (`grid_data_products/spo/`): two model families over
  deterministic synthetic series consistent with the platform's grid (60 days of hourly
  feeder load; transformer inspection snapshots with a planted failure model).
  - *Feeder-load forecasting* (day-ahead hourly): ridge regression selected on a
    validation slice beat gradient boosting there; frozen-holdout **MAPE 0.0284** vs
    seasonal-naive 0.0362 and naive 0.0478 — a **21.6% improvement** over seasonal-naive.
  - *Transformer failure-risk* (12-month): logistic regression selected on validation;
    frozen-holdout **AUC 0.8181** vs an age-only baseline at 0.7846 — a margin of
    **+0.0335** against a 0.03 gate. That margin is thin and is reported as measured,
    not rounded up; the gradient-boosting candidate lost validation selection for both
    families (validation AUC 0.5841 vs logistic 0.7918 on risk) and that loss is in the
    experiment log, not hidden.
  - *Experiment log + gated registry* (`spo_data/experiments.jsonl`,
    `spo_data/registry.json`): every run is logged; promotion requires the frozen gate
    (forecast MAPE ≤ 0.10 **and** ≥8% over seasonal-naive; risk AUC ≥ 0.72 **and**
    ≥ +0.03 over age-only). Deliberately degraded candidates — shuffled targets for the
    forecast, shuffled labels for risk — are run through the same gate and **rejected**
    on both checks, on the record. Promoted models are served as a versioned joblib
    bundle via `GET /spo/models`, `POST /spo/forecast`, `GET /spo/risk`.
- **Streaming-ingestion slice** (`spo/streaming.py`): a simulated AMI meter stream —
  5,355 deliveries of 5,184 base events with planted exact duplicates and late arrivals.
  Event-id dedupe gives exactly-once aggregates (**171 duplicates dropped**); the 25
  records arriving after the watermark **restate** the affected (feeder, interval)
  aggregates instead of being silently dropped, and final aggregates match a
  from-scratch recompute of the true event set exactly. The stream is an **in-process
  simulation — no Kafka** or any other broker is used or claimed.
- **Automated reporting pack** (`spo/reporting.py`, `spo_data/report.json` + `.md`):
  scheduled-style report generation whose every figure reconciles against source data,
  plus a **deterministic rule-based** ranked feeder-intervention list
  (score = 0.5·peak-growth + 0.3·max transformer risk + 0.2·outage customer-minutes,
  each normalised) — a stated rule, labelled as such, not an optimisation. Top-ranked:
  SUB-03-F3 (0.8463). Served at `GET /spo/report`; stream outcome at `GET /spo/stream`.
- **Frozen eval** `eval_spo/` (v1, 2026-12-08, hash-locked): **7/7** — forecast vs
  baselines, registry refusal of the degraded candidates with the exact frozen reasons,
  API metric reproduction + latency, exactly-once under duplicate delivery,
  late-record restatement correctness, report reconciliation, and ranked-list rule
  fidelity. The last two recompute expectations with an independent implementation
  inside the eval runner, so the report cannot grade its own homework. The CI gate
  now runs all five frozen suites.
- **Honest non-coverage for this layer:** no Java or C++ (Python only), no RPA
  platform, no TensorFlow, no Kafka, no production-ML tenure — the models are
  project-level scikit-learn on synthetic data, and the "stream" never leaves the
  process. Nothing about this extension claims utility-industry employment.

## Executed PySpark — reconciled, not just written

`spark/run_spark_pipeline.py` runs the notebook's pipeline logic on a real local Spark
session over both batches and writes measured stage counts/timings to `spark/results.json`.
Result: clean-row counts and **every gold value match the local engine exactly** on both
batches (feeder_load 216 rows, grid_hierarchy 9, outage_reliability 9). One difference,
explained in the results file: Spark quarantines 34 defect rows vs the local engine's 39 —
the notebook filters bronze to the batch day first, so the 5 late arrivals are excluded
upstream instead of quarantined (34 + 5 = 39). This is a **local** Spark run — see the
honesty notes.

## Tests — 104 passing

`.venv/bin/python -m pytest tests/ -q` — generator determinism and defect-manifest exactness,
lakehouse versioning/schema enforcement, every gate type, the catalog access matrix, the full
pipeline story (publish → hold → approve → republish), the triage classifier, and the API
surface including its 403s — plus the extensions: embeddings/index behaviour, graph queries,
RAG grounding/abstention/injection resistance, the registry promotion rule, the new API
endpoints, the committed Spark results, and the SPO layer (data determinism, origin-safe
forecast features, registry gate promotion/refusal, exactly-once streaming with restatement,
ranked-list rule, and the `/spo/*` endpoints).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m grid_data_products.cli demo --root platform_data   # clean + defect runs, JSON summary
.venv/bin/python -m uvicorn grid_data_products.api:app --port 8000     # API + triage queue + /ai/ask + /graph/*
.venv/bin/python -m eval.run_eval                                      # frozen eval
.venv/bin/python scripts/export_snapshot.py                            # regenerate the demo snapshot
bash scripts/ci_gate.sh                                                # tests + all five frozen evals
# Executed PySpark (separate env; needs JAVA_HOME pointing at a JRE/JDK 17):
python3 -m venv .venv-spark && .venv-spark/bin/pip install -r requirements-spark.txt
JAVA_HOME=<jre17> .venv-spark/bin/python spark/run_spark_pipeline.py   # writes spark/results.json
# Docker (the whole stack as one service):
docker compose up --build                                              # API on :8000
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
- The AI layer's embeddings are **feature-hashed bag-of-words vectors** (IDF-weighted,
  stopword-removed) — a deterministic retrieval stand-in, not a neural embedding model. The
  claim is the frozen eval's measured behaviour, not the embedding brand. Answers are
  extractive by construction: the service returns only text derived from published gold rows.
- The vector store's executable engine is an in-process cosine index. The pgvector artifact
  (`sql/ai_chunks_pgvector.sql`) is real, generated DDL + INSERTs for the same chunks, but
  **no live Postgres/pgvector run is claimed** — none was executed for this build.
- The PySpark run executed on a **local** Spark session (`local[2]`, PySpark 3.5.3) on this
  machine. It is **not** production Azure Databricks, not a Databricks workspace, and uses no
  Unity Catalog or Delta Lake tables. Nothing in this repo runs on Azure at all.
- **Not claimed anywhere in this repo:** Azure Databricks or Azure Fabric in production,
  Azure Agent Foundry, LangChain (the agent work is LangGraph/direct-API elsewhere in the
  portfolio; this repo imports neither), Kafka/RabbitMQ, Kubernetes, GraphQL, N8N, Hadoop/Flink.
- Docker: `Dockerfile` + `docker-compose.yml` define the full stack as one service. The image
  build was attempted in the build sandbox; the daemon ran but the base-image pull from
  Docker Hub timed out, so **the image build itself is unverified here** — the identical
  `uvicorn` command the image runs was smoke-tested directly (health, `/ai/ask`, `/graph/*`,
  `/ai/registry` all served correctly).
