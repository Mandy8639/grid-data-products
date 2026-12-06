import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from grid_data_products import generate
from grid_data_products.graph import GridGraph


@pytest.fixture(scope="module")
def graph():
    return GridGraph(generate.grid_hierarchy())


def test_stats(graph):
    assert graph.stats() == {"substations": 3, "feeders": 9, "transformers": 36,
                             "meters": 216, "edges": 261}


def test_traversal_sets(graph):
    assert len(graph.meters_under_feeder("SUB-01-F1")) == 24
    assert len(graph.meters_under_transformer("SUB-02-F3-T2")) == 6
    assert len(graph.meters_under_substation("SUB-01")) == 72
    assert graph.feeders_under_substation("SUB-03") == ["SUB-03-F1", "SUB-03-F2", "SUB-03-F3"]
    assert graph.transformers_under_feeder("SUB-01-F2") == [
        "SUB-01-F2-T1", "SUB-01-F2-T2", "SUB-01-F2-T3", "SUB-01-F2-T4"]


def test_lineage_path(graph):
    assert graph.lineage_path("SUB-02-F3-T2-M5") == [
        "SUB-02-F3-T2-M5", "SUB-02-F3-T2", "SUB-02-F3", "SUB-02"]
    assert graph.what_feeds_feeder("SUB-03-F1") == {
        "feeder_id": "SUB-03-F1", "substation_id": "SUB-03"}


def test_product_lineage(graph):
    assert graph.product_lineage("feeder_load") == [
        "silver.meter_readings", "silver.grid_hierarchy"]


def test_impact_splits_known_and_unknown_meters(graph):
    rows = [{"meter_id": "SUB-01-F1-T1-M1"}, {"meter_id": "SUB-02-F2-T4-M6"},
            {"meter_id": "GHOST-001"}]
    impact = graph.impact_of_quarantine(rows)
    assert impact["meters"] == ["SUB-01-F1-T1-M1", "SUB-02-F2-T4-M6"]
    assert impact["feeders"] == ["SUB-01-F1", "SUB-02-F2"]
    assert impact["substations"] == ["SUB-01", "SUB-02"]
    assert impact["unknown_meters"] == ["GHOST-001"]
    assert impact["quarantined_rows"] == 3


def test_unknown_node_raises(graph):
    with pytest.raises(KeyError):
        graph.meters_under_feeder("SUB-99-F9")
