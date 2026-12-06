import pytest

import api


@pytest.mark.parametrize(
    "risk, expected",
    [
        (0.0, "none"),
        (0.29, "none"),
        (0.30, "low"),
        (0.50, "medium"),
        (0.70, "high"),
        (0.90, "critical"),
        (1.0, "critical"),
    ],
)
def test_get_risk_level_boundaries(risk, expected):
    assert api.get_risk_level(risk) == expected


@pytest.mark.parametrize(
    "risk, expected",
    [
        (0.95, "blocked"),
        (0.75, "manual_review"),
        (0.50, "flagged"),
        (0.49, "approved"),
    ],
)
def test_get_status_with_threshold_half(risk, expected):
    assert api.get_status(risk, 0.5) == expected


def test_simulated_score_is_a_probability():
    txn = api.Transaction(amount=100, time=1000, v_features=[0.0] * 28)
    for _ in range(20):
        assert 0.0 <= api.simulate_risk_score(txn) <= 1.0
