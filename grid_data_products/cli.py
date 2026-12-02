"""CLI: run the platform end to end and print a JSON summary.

Usage:
    python -m grid_data_products.cli demo --root platform_data
    python -m grid_data_products.cli approve --root platform_data --id <triage-id>
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from . import generate
from .contracts import load_contracts
from .pipeline import Pipeline

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"


def main() -> None:
    parser = argparse.ArgumentParser(prog="grid_data_products")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo")
    demo.add_argument("--root", default="platform_data")
    approve = sub.add_parser("approve")
    approve.add_argument("--root", default="platform_data")
    approve.add_argument("--id", required=True)
    approve.add_argument("--role", default="data_steward")
    args = parser.parse_args()

    pipeline = Pipeline(args.root, load_contracts(CONTRACTS_DIR))
    if args.cmd == "demo":
        reports = []
        if not pipeline.runs():
            reports.append(pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30)))
            reports.append(pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1)))
        print(json.dumps({"runs": reports, "triage": pipeline.triage_items()}, indent=1))
    elif args.cmd == "approve":
        print(json.dumps(pipeline.approve_remediation(args.id, args.role), indent=1))


if __name__ == "__main__":
    main()
