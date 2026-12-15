"""Decision curve arithmetic on synthetic data."""
import numpy as np
import pytest

from diabetes_risk.evaluation import decision_curve as dc
from diabetes_risk.evaluation.test_evaluation import boot_indices

Y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])


def test_net_benefit_by_hand():
    flag = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])  # 1 found case, 2 needless tests, 10 people
    assert dc.net_benefit(Y, flag, 0.2) == pytest.approx(1 / 10 - 2 / 10 * 0.25)


def test_reference_strategies():
    c = dc.curves(Y, {"champion": np.where(Y == 1, 0.9, 0.0)}, np.array([0.1, 0.2, 0.3]))
    assert c["test_none"] == [0.0, 0.0, 0.0]
    assert c["test_all"][1] == pytest.approx(0.0)  # at a cut-off equal to the prevalence, testing everyone is neutral
    assert c["champion"] == [0.2, 0.2, 0.2]  # perfect model: the prevalence


def test_needless_tests_avoided_counts_false_positives():
    t, all_, perfect = 0.1, dc.net_benefit(Y, np.ones(10), 0.1), dc.net_benefit(Y, Y, 0.1)
    assert dc.needless_tests_avoided(perfect, all_, t) == pytest.approx(80)  # 8 of 10 people


def test_count_bootstrap_matches_row_bootstrap():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.15).astype(int)
    a, b = rng.random(4000) < 0.2 + 0.5 * y, rng.random(4000) < 0.3 + 0.2 * y
    diffs = [dc.net_benefit(y[i], a[i], 0.15) - dc.net_benefit(y[i], b[i], 0.15) for i in boot_indices(4000, 800, 1)]
    np.testing.assert_allclose(dc.paired_bootstrap(y, a, b, 0.15, 4000, 1), np.percentile(diffs, [2.5, 97.5]), atol=0.002)
