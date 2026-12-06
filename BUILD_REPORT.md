# BUILD REPORT — grid-data-products EXTENSION

**Target role:** Data Engineer (AI & Data Engineering) — Inception (G42), Abu Dhabi
**Pipeline step:** v2 Step 7 (FULL EXTEND build, approved by Mani Dec 5, 2026)
**Base commit:** `df59096` · **Extension commit:** `dde647e` (this report is committed on top)
**Spend:** $0 — everything executed locally (Spark on a local JVM, no cloud, no APIs)
**Demo:** https://mandy8639.github.io/grid-data-products/

---

## 1. What was built

All additive. No existing module's behaviour changed; the only pre-existing source file
modified is `grid_data_products/api.py` (new endpoints appended), plus CI, the snapshot
exporter, README and the demo page.

### 1a. AI layer over the lakehouse (`grid_data_products/vectorstore.py`, `rag.py`)
- **Embeddings:** deterministic feature-hashed bag-of-words vectors (1024-dim, signed
  hashing, stopword removal, crude suffix stemming, corpus IDF weighting, the full hour
  stamp kept as a single token). A local retrieval stand-in — no model downloads, no
  network — labelled as such everywhere.
- **Vector index:** in-process cosine index with the pgvector contract. The ingestion path
  generates **real pgvector DDL + INSERTs** for the exact chunks served locally:
  `sql/ai_chunks_pgvector.sql` (248 chunks, `CREATE EXTENSION vector`, `vector(1024)`,
  ivfflat cosine index). Generated and committed; **no live Postgres run is claimed**.
- **Chunks (248)** are built from the **published** gold versions only — product overviews,
  per-feeder profiles, per-feeder-hour load rows (216), per-feeder daily summaries,
  per-feeder outage rollups, plus platform governance and triage chunks. The held
  feeder_load v2 is never indexed (a test asserts every hourly chunk is from the published
  v1 day).
- **Answering is extractive by construction:** every chunk carries an `answer_text` composed
  from the gold rows at index time; the service can only return those texts, with chunk-id
  citations. Retrieval is entity-constrained (a question naming a feeder searches only that
  feeder's chunks; an exact-hour question can only be answered by that hour's chunk; an
  unknown feeder or unpublished hour abstains before scoring). Below a 0.25 cosine
  threshold, or failing the term-coverage gate (≥2 distinct question content tokens must
  match the chunk), the service **abstains**.

### 1b. Knowledge-graph layer (`grid_data_products/graph.py`)
Graph over the same hierarchy rows the pipeline cleans: 3 substations, 9 feeders,
36 transformers, 216 meters, 261 containment edges, plus product-lineage edges
(product → silver source tables). Queries: meters under feeder/transformer/substation,
feeders under substation, transformers under feeder, what-feeds-a-feeder, meter lineage
path, product lineage, and **quarantine impact** (known meters/feeders/substations a
quarantined delivery touches, with orphan meters reported separately). Exposed at
`/graph/*`.

### 1c. Executed PySpark (`spark/run_spark_pipeline.py`, `spark/results.json`)
The Databricks notebook's pipeline logic (same cleaning order: batch-day filter →
orphan anti-join → Window-function dedup → null → range; same gold builders) executed on a
**real local Spark session** — PySpark 3.5.3, Spark 3.5.3, OpenJDK 17.0.21.1, master
`local[2]` — over both synthetic batches, with per-stage measured counts and timings, and
a full reconciliation against the local Python engine (see §3). **Not** a Databricks
workspace run: no Unity Catalog, no Delta tables, no cluster — stated in the results file,
the README, and the demo.

### 1d. One-system LLMOps wiring
- **Single CI gate** `scripts/ci_gate.sh`: pytest + all three frozen eval suites; the
  GitHub Actions workflow runs the same gate.
- **Lifecycle registry** (`grid_data_products/registry.py`, `registry/ai_registry.json`):
  the retrieval layer `gold-products-rag v1.0.0` is registered with its frozen-eval score;
  promotion is mechanical — only a full-pass eval promotes. Final state: **promoted, 25/25**.
- **Docker:** `Dockerfile` + `docker-compose.yml` run the whole stack as one service
  (uvicorn on :8000, platform data on a volume). See §5 for the honest build status.
- **API additions:** `POST /ai/ask`, `GET /ai/index`, `GET /ai/registry`,
  `GET /graph/stats|feeders/{id}|meters|lineage/{meter}|impact/quarantine`
  (impact is role-gated like the other silver reads).

## 2. Eval design + scores

| Suite | State | Score |
|---|---|---|
| Triage eval v1 (2026-12-02, pre-existing) | **byte-identical** to base commit (sha256 `3bd814f2…` before and after) | **40/40** |
| AI-layer eval v1 (frozen 2026-12-05, hash-locked) | new | **25/25** (grounded 14/14, abstain 7/7, injection 4/4) |
| Graph eval v1 (frozen 2026-12-05, hash-locked) | new | **11/11** exact-match |

Both new runners verify their `cases.json` sha256 against `cases.sha256` before running
and refuse a modified file (exit 2).

**AI-layer eval — the one failure, and what closed it.** The first full run scored
**24/25**: case AI-A06 ("What is the email address of the data steward?") was answered
instead of abstained — the grid_hierarchy overview chunk scored 0.389 on essentially the
single shared token "data". The fix was a general retrieval rule, not a case patch: the
**term-coverage gate** (a chunk may answer only if it matches ≥2 distinct content tokens
of the question). The case file was never modified (the hash lock passed on every run);
the suite then passed 25/25, and the registry promotion followed mechanically. The
progression is also recorded in the README so the 24/25 first run is not hidden.

**Graph eval** covers traversal sets (24/6/72 meters), feeder/transformer lists, a lineage
path, product lineage ×2, graph stats, and GR-11: quarantine impact over the defect
batch's real quarantine table (31 known meters, all 9 feeders, 3 substations, 6 orphan
meters, 39 rows — exact match).

## 3. Spark run measurements (from `spark/results.json`, executed 2026-12-06)

| Batch | Stage | Rows in | Rows out | Seconds |
|---|---|---|---|---|
| batch_clean | bronze_ingest | — | 5,184 | 1.294 |
| batch_clean | silver_clean | 5,184 | 5,184 clean / 0 quarantined | 11.135 |
| batch_clean | gold_build | — | 216 feeder_load / 9 hierarchy / 9 outage | 5.036 |
| batch_defect | bronze_ingest | — | 5,207 | 0.195 |
| batch_defect | silver_clean | 5,207 | 5,168 clean / 34 quarantined (12 dup, 9 null, 7 range, 6 orphan) + 5 excluded by the batch-day filter | 3.946 |
| batch_defect | gold_build | — | 216 feeder_load / 9 hierarchy / 9 outage | 2.356 |

**Reconciliation vs the local engine: FULL MATCH.** Clean-row counts identical; every
feeder_load, grid_hierarchy and outage_reliability value identical (0 mismatches) on both
batches. One difference, by design and explained in the results file: Spark quarantines 34
rows vs the local engine's 39 — the notebook filters bronze to the batch day before
cleaning, so the 5 late arrivals are excluded upstream instead of quarantined with reason
`late_arrival` (34 + 5 = 39). First Spark run also surfaced a real bug — `unix_timestamp`
without a format pattern returned nulls on the generator's ISO-8601 offsets, zeroing the
outage durations; fixed with an explicit format and re-run to the full match above.

## 4. Tests

**54 → 85 passing** (`pytest tests/ -q`). New: vectorstore (7), graph (6), RAG (6),
registry (3), API extension endpoints (6), committed Spark results (3). The single CI gate
(`bash scripts/ci_gate.sh`) reports **ALL GREEN**: 85 tests + 40/40 + 25/25 + 11/11.

## 5. Docker — honest status

`Dockerfile` + `docker-compose.yml` are committed. In this sandbox the Docker daemon was
started (with `--bridge=none --iptables=false`; the default network setup is not permitted
here) and `docker build` was attempted twice: both attempts failed at pulling
`python:3.12-slim` — **TLS handshake timeout to Docker Hub** — so the image build itself is
**UNVERIFIED in this environment** (registry network access, not a Dockerfile error; the
build context was accepted and step 1/11 was reached both times). The identical command the
image runs (`python -m uvicorn grid_data_products.api:app`, with `GRID_DATA_ROOT` set) was
smoke-tested directly: `/health`, `/ai/ask` (grounded answer + citation), `/graph/stats`
and `/ai/registry` all served correctly.

## 6. Demo

https://mandy8639.github.io/grid-data-products/ — the existing static snapshot demo
(plain HTML + `snapshot.json`, relative fetch, no build step) extended with three sections:
AI layer (chunk count, live demo Q&A exported from a real run — including a displayed
abstention — eval summary, registry state), knowledge graph (stats, a lineage path, the
defect batch's quarantine impact), and executed PySpark (stage table + the reconciliation
verdict). The snapshot's AI layer is built over the export run's final published state
(feeder_load v3, post-remediation) and says so; the frozen eval_ai suite measures the API
bootstrap state. Verified live after push by fetching the page and `snapshot.json` from
GitHub Pages and checking the extension keys and figures against the local export.

## 7. Standing non-claims (also in the README)

- PySpark executed **locally** is not production Azure Databricks; no Azure service is used
  anywhere in this repo (no Azure Databricks, no Azure Fabric, no Azure Agent Foundry).
- Embeddings are feature-hashed stand-ins, not a neural embedding model; the claim is the
  frozen eval's measured behaviour.
- pgvector: real generated DDL + INSERTs; no live Postgres/pgvector execution claimed.
- No LangChain, Kafka/RabbitMQ, Kubernetes, GraphQL, N8N, or Hadoop/Flink anywhere in this
  repo, and none is claimed.
- All data is synthetic; no affiliation with Southern Company, Databricks, G42 or Inception.
