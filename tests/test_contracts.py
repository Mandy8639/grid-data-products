import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid_data_products.contracts import check_gate, load_contracts

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


def test_all_contracts_load():
    contracts = load_contracts(CONTRACTS)
    assert set(contracts) == {"grid_hierarchy", "feeder_load", "outage_reliability"}


def test_completeness_gate():
    gate = {"type": "completeness", "column": "kwh", "min_rate": 0.99}
    rows = [{"kwh": 1.0}] * 98 + [{"kwh": None}] * 2
    assert check_gate(gate, rows, {})["passed"] is False
    assert check_gate(gate, [{"kwh": 1.0}] * 99 + [{"kwh": None}], {})["passed"] is True
    assert check_gate(gate, [{"kwh": 1.0}] * 100, {})["passed"] is True


def test_uniqueness_gate():
    gate = {"type": "uniqueness", "columns": ["a", "b"]}
    assert check_gate(gate, [{"a": 1, "b": 1}, {"a": 1, "b": 2}], {})["passed"] is True
    assert check_gate(gate, [{"a": 1, "b": 1}, {"a": 1, "b": 1}], {})["passed"] is False


def test_range_gate():
    gate = {"type": "range", "column": "kwh", "min": 0}
    assert check_gate(gate, [{"kwh": -1.0}], {})["passed"] is False
    assert check_gate(gate, [{"kwh": 0.0}, {"kwh": 3.2}], {})["passed"] is True


def test_quarantine_rate_gate():
    gate = {"type": "quarantine_rate", "max_rate": 0.005}
    assert check_gate(gate, [], {"source_rows": 5000, "quarantined_rows": 20})["passed"] is True
    assert check_gate(gate, [], {"source_rows": 5000, "quarantined_rows": 39})["passed"] is False


def test_referential_gate():
    gate = {"type": "referential", "column": "meter_id"}
    ctx = {"reference_values": ["M1", "M2"]}
    assert check_gate(gate, [{"meter_id": "M1"}], ctx)["passed"] is True
    assert check_gate(gate, [{"meter_id": "GHOST"}], ctx)["passed"] is False


def test_row_count_gate():
    gate = {"type": "row_count", "min_rows": 3}
    assert check_gate(gate, [{}, {}], {})["passed"] is False
    assert check_gate(gate, [{}, {}, {}], {})["passed"] is True
