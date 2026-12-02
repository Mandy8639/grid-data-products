import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from grid_data_products.lakehouse import Lakehouse, SchemaError

SCHEMA = {"id": "string", "value": "number"}


@pytest.fixture
def lh(tmp_path):
    return Lakehouse(tmp_path / "lake")


def test_write_read_roundtrip(lh):
    rows = [{"id": "a", "value": 1.5}, {"id": "b", "value": 2.5}]
    version = lh.write("bronze", "t", rows, SCHEMA, "ingest")
    assert version == 1
    assert lh.read("bronze", "t") == rows


def test_versions_increment_and_time_travel(lh):
    lh.write("bronze", "t", [{"id": "a", "value": 1}], SCHEMA, "ingest")
    lh.write("bronze", "t", [{"id": "a", "value": 2}], SCHEMA, "ingest")
    assert lh.current_version("bronze", "t") == 2
    assert lh.read("bronze", "t", version=1)[0]["value"] == 1
    assert lh.read("bronze", "t")[0]["value"] == 2
    log = lh.log("bronze", "t")
    assert [e["version"] for e in log] == [1, 2]


def test_schema_enforcement_missing_column(lh):
    with pytest.raises(SchemaError):
        lh.write("bronze", "t", [{"id": "a"}], SCHEMA, "ingest")


def test_schema_enforcement_wrong_type(lh):
    with pytest.raises(SchemaError):
        lh.write("bronze", "t", [{"id": "a", "value": "not-a-number"}], SCHEMA, "ingest")


def test_read_missing_table_raises(lh):
    with pytest.raises(KeyError):
        lh.read("bronze", "nope")
