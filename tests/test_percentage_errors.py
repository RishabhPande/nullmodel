import numpy as np
import pytest

from nullmodel.metrics import score


def test_smape_counts_a_zero_predicted_as_zero_as_an_exact_hit():
    assert score("smape", [0, 10], [0, 10]) == 0.0
    assert score("smape", [0, 10], [0, 11]) == pytest.approx(100 * (2 / 21) / 2)


def test_mape_with_a_zero_true_value_is_rejected_instead_of_infinite():
    with pytest.raises(ValueError, match="zero"):
        score("mape", [0, 10], [1, 11])


def test_ordinary_values_are_unchanged():
    y, p = np.array([10.0, 20.0]), np.array([11.0, 18.0])
    assert score("mape", y, p) == pytest.approx(10.0)
    assert score("smape", y, p) == pytest.approx(100 * (2 / 21 + 4 / 38) / 2)
