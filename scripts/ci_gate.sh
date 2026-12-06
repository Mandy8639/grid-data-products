#!/usr/bin/env bash
# The single CI gate for the whole platform: unit/integration tests
# plus ALL frozen eval suites (triage v1, AI layer v1, graph v1).
# Every suite must pass in full; the gate exits non-zero otherwise and
# names the failing suite. This is the same gate GitHub Actions runs.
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

if [ "$fail" -eq 0 ]; then echo "CI GATE: ALL GREEN"; else echo "CI GATE: RED"; fi
exit "$fail"
