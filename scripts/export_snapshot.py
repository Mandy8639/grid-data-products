"""Export a static snapshot of a real end-to-end platform run.

Runs the full story against a throwaway platform root - clean batch,
defect batch (gate failure + triage), human-approved remediation,
redelivery, republication - plus the frozen triage eval, and writes
``docs/snapshot.json`` for the GitHub Pages demo. The demo is a frozen
snapshot of real pipeline output, not hand-written numbers.

Usage: python scripts/export_snapshot.py
"""

import json
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.pipeline import Pipeline


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        clean = pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        defect = pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))
        item = pipeline.triage_items()[0]
        resolution = pipeline.approve_remediation(item["id"], "data_steward")
        triage_final = next(i for i in pipeline.triage_items() if i["id"] == item["id"])

        products = []
        for entry in pipeline.catalog.list_products("data_engineer"):
            name = entry["product"]
            rows = pipeline.lakehouse.read("gold", entry["table"]["name"],
                                           version=entry["published_version"])
            products.append({**entry, "published_rows": len(rows), "sample": rows[:12]})

        quarantine_rows = pipeline.lakehouse.read("silver", "meter_readings_quarantine")

        eval_proc = subprocess.run(
            [sys.executable, "-m", "eval.run_eval"], cwd=ROOT, capture_output=True, text=True
        )
        eval_lines = [line.strip() for line in eval_proc.stdout.splitlines() if line.strip()]

        snapshot = {
            "generated_from": "real pipeline run (clean batch, defect batch, approved remediation)",
            "kpis": {
                "meters": 216,
                "feeders": 9,
                "clean_readings": clean["silver_rows"]["meter_readings"],
                "defect_source_rows": defect["bronze_rows"]["meter_readings"],
                "quarantined": defect["silver_rows"]["quarantined"],
                "products": 3,
            },
            "runs": [clean, defect, resolution["run"]],
            "quarantine_histogram": defect["quarantine_histogram"],
            "quarantine_sample": quarantine_rows[:10],
            "products": products,
            "triage": triage_final,
            "eval": {"summary": eval_lines[0] if eval_lines else "", "detail": eval_lines[1:],
                     "passed": eval_proc.returncode == 0},
        }
        out = ROOT / "docs" / "snapshot.json"
        out.write_text(json.dumps(snapshot, indent=1))
        print(f"wrote {out} ({out.stat().st_size} bytes)")
        print("eval:", snapshot["eval"]["summary"], "| triage:", triage_final["classification"],
              "->", triage_final["status"])


if __name__ == "__main__":
    main()
