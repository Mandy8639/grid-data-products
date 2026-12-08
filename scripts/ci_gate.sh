#!/usr/bin/env bash
# The single CI gate for the whole platform: unit/integration tests
# plus ALL frozen eval suites (triage v1, AI layer v1, graph v1,
# lifecycle v1, SPO v1). Every suite must pass in full; the gate
# exits non-zero otherwise and names the failing suite. This is the
# same gate GitHub Actions runs.
#
# NOT run here, by design: the two Spark executions
# (spark/run_spark_pipeline.py, spark/run_spark_lifecycle.py) need a
# JVM and the separate pyspark venv (requirements-spark.txt), which
# the CI image does not install. Their outputs are committed
# artifacts (spark/results.json, spark/lifecycle_results.json) and
# are asserted by the pytest suite and by eval_lifecycle case LC-09,
# so a stale or fabricated Spark result still fails this gate.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="python3"

fail=0
run() {
  local name="$1"
  shift
  echo "=== $name ==="
  if "$@"; then echo "PASS: $name"; else echo "FAIL: $name"; fail=1; fi
}

run "pytest"            "$PY" -m pytest tests/ -q
run "frozen triage eval" "$PY" -m eval.run_eval
run "frozen AI-layer eval" "$PY" -m eval_ai.run_eval
run "frozen graph eval" "$PY" -m eval_graph.run_eval
run "frozen lifecycle eval" "$PY" -m eval_lifecycle.run_eval
run "frozen SPO eval" "$PY" -m eval_spo.run_eval

if [ "$fail" -eq 0 ]; then echo "CI GATE: ALL GREEN"; else echo "CI GATE: RED"; fi
exit "$fail"
