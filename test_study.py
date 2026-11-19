import pandas as pd
import pytest

from study import ranking, rfm, simulate_ab, split


def test_cutoff_and_first_complete_basket():
    purchases = pd.DataFrame({
        "customer": [1, 1, 1, 1, 2],
        "invoice": ["old", "first", "first", "later", "new"],
        "timestamp": pd.to_datetime(["2011-09-30", "2011-10-01", "2011-10-01", "2011-10-02", "2011-10-01"]),
        "item": ["a", "b", "c", "d", "e"],
        "net_sales": [12, 4, 5, 6, 7],
    })
    historical, baskets = split(purchases)
    assert historical.item.to_list() == ["a"]
    assert set(baskets.item) == {"b", "c", "e"}
    counts = rfm(historical).set_index("segment")
    assert counts.loc["Recent occasional", "customers"] == 1


def test_ranking_penalizes_unavailable_targets_and_discounts_order():
    recall, ndcg = ranking(["wrong", "matched"], {"matched", "new"})
    assert recall == 0.5
    assert ndcg == pytest.approx(1 / (1 + 1.58496250072))


def test_simulated_experiment_is_labeled_and_repeatable():
    study = simulate_ab()
    assert study == simulate_ab()
    assert study["kind"] == "SIMULATED"
    assert all(row["orders"] <= row["clicks"] <= row["views"] for row in study["arms"])
    lo, hi = study["wald_ci95"]
    assert lo < study["difference"] < hi
