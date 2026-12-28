import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import run
from fraud.data import make_sample, time_split
from fraud.decide import (APPROVE, DECLINE, REVIEW, Costs, actual_costs, best_cutoff, decide,
                          review_bar, total)
from fraud.drift import psi
from fraud.features import HISTORY, add_history, card_key
from fraud.model import MODELS


@pytest.fixture(scope="module")
def raw():
    return make_sample(4_000)


def test_history_matches_a_slow_and_obvious_version(raw):
    fast = add_history(raw)
    key = card_key(raw)
    checked = 0
    for i in np.flatnonzero(raw["isFraud"])[:40]:
        now = raw.iloc[i]
        past = raw.iloc[:i][key.iloc[:i].to_numpy() == key.iloc[i]]
        recent = past[past["TransactionDT"] >= now["TransactionDT"] - 86_400]
        hour = past[past["TransactionDT"] >= now["TransactionDT"] - 3_600]
        got = fast.iloc[i]
        assert (got["past_count"], got["count_24h"], got["count_1h"]) == (len(past), len(recent), len(hour))
        assert got["spent_24h"] == pytest.approx(recent["TransactionAmt"].sum(), abs=0.01)
        if len(past):
            checked += 1
            assert got["amount_vs_usual"] == pytest.approx(
                now["TransactionAmt"] / past["TransactionAmt"].mean(), rel=1e-3)
        else:
            assert np.isnan(got["amount_vs_usual"])
    assert checked > 5


def test_features_cannot_see_the_future(raw):
    whole = add_history(raw)[HISTORY].iloc[:2_000]
    cut = add_history(raw.iloc[:2_000])[HISTORY]
    pd.testing.assert_frame_equal(whole, cut)


def test_features_ignore_the_fraud_label(raw):
    flipped = raw.assign(isFraud=1 - raw["isFraud"])
    pd.testing.assert_frame_equal(add_history(raw)[HISTORY], add_history(flipped)[HISTORY])


def test_split_is_in_time_order(raw):
    old, val, test = time_split(raw)
    assert old["TransactionDT"].max() < val["TransactionDT"].min()
    assert val["TransactionDT"].max() < test["TransactionDT"].min()
    assert len(old) + len(val) + len(test) == len(raw)


def test_decisions_by_hand():
    costs = Costs(chargeback_fee=25, margin=0.1, annoyance=15, review=4, review_catch=0.85)
    # p=0.10, $200: approve costs 0.1*225=22.50, decline costs 0.9*35=31.50,
    # review costs 4+0.15*22.50=7.375, so review saves 15.125.
    assert decide([0.1], [200], costs)[0] == APPROVE
    assert decide([0.1], [200], costs, bar=15)[0] == REVIEW
    assert decide([0.1], [200], costs, bar=16)[0] == APPROVE
    # The same chance of fraud on a bigger payment is worth declining.
    assert decide([0.15], [20], costs)[0] == APPROVE
    assert decide([0.15], [2_000], costs)[0] == DECLINE


def test_best_cutoff_beats_every_other_cutoff():
    rng = np.random.default_rng(1)
    p = rng.random(500).round(1)                # many ties
    y = (rng.random(500) < p).astype(int)
    amount, costs = rng.uniform(5, 500, 500), Costs()
    cost = lambda cut: total(np.where(p >= cut, DECLINE, APPROVE), y, amount, costs).sum()
    assert cost(best_cutoff(p, amount, y, costs)) == pytest.approx(
        min(cost(c) for c in [*np.unique(p), np.inf]))


def test_no_cutoff_when_declining_never_pays():
    assert best_cutoff([0.1, 0.9], [10, 10], [0, 0], Costs()) == np.inf


def test_review_respects_the_limit():
    rng = np.random.default_rng(2)
    p, amount = rng.beta(1, 20, 10_000), rng.uniform(5, 500, 10_000)
    costs = Costs(review_share=0.02)
    share = (decide(p, amount, costs, review_bar(p, amount, costs)) == REVIEW).mean()
    assert 0 < share <= 0.0201


def test_costs_when_the_truth_is_known():
    table = actual_costs([1, 0], [100, 100], Costs())
    assert table[0].tolist() == pytest.approx([125, 4 + 0.15 * 125, 0])
    assert table[1].tolist() == pytest.approx([0, 4, 25])


def test_psi():
    rng = np.random.default_rng(3)
    a, b = pd.Series(rng.normal(size=5_000)), pd.Series(rng.normal(size=5_000))
    assert psi(a, b) < 0.02 < 0.2 < psi(a, b + 1)
    assert psi(pd.Series([None] * 50, dtype=float), pd.Series([None] * 50, dtype=float)) == 0
    assert psi(pd.Series(["x", None] * 50), pd.Series(["x", None] * 50)) == 0


def test_whole_run_and_report(tmp_path, monkeypatch):
    """Train from a Kaggle-style file, then check the README is filled in."""
    (tmp_path / "raw").mkdir()
    make_sample(12_000).to_csv(tmp_path / "raw" / "train_transaction.csv", index=False)
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- results -->\nold\n<!-- /results -->\nbottom\n")
    common = ["--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--readme", str(readme)]
    results = run.main(["train", *common])
    rows = run.main(["stress", *common])
    run.main(["report", *common])
    text = readme.read_text()
    assert text.startswith("top") and text.endswith("bottom\n") and "old" not in text
    assert "boosted trees, priced + review" in text
    assert results["policies"]["approve everything"]["saved"] == 0
    # With unchanged costs, the stress test must repeat the main table.
    for who, name in (("model", "boosted trees"), ("rules", "simple rules")):
        assert rows[0][who] == pytest.approx(
            results["policies"][f"{name}, priced + review"]["cost_per_1000"])
    assert "No reviewers at all" in text
    # The average score should land near the real fraud rate.
    assert results["average_score_on_test"] == pytest.approx(results["test_fraud_rate"], rel=0.4)


def test_simple_rules_are_a_real_opponent():
    """A baseline that cannot beat chance would make any model look good."""
    old, val, test = time_split(add_history(make_sample(20_000)))
    scores = MODELS["simple rules"]().fit(old).calibrate(val).predict(test)
    assert roc_auc_score(test["isFraud"], scores) > 0.6


def test_missing_data_message(tmp_path):
    with pytest.raises(SystemExit, match="Kaggle"):
        run.main(["train", "--raw", str(tmp_path)])
