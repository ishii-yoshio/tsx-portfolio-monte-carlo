import numpy as np
import pandas as pd
import pytest

from mcportfolio.backtest import max_drawdown, run_backtest, split_returns, walk_forward


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2018-01-01", periods=750)          # about 3 years of weekdays
    data = rng.normal(loc=[0.0008, 0.0004, 0.0006], scale=[0.02, 0.01, 0.015], size=(750, 3))
    return pd.DataFrame(data, index=dates, columns=["AAA", "BBB", "CCC"])


def test_split_does_not_overlap(returns):
    train, test = split_returns(returns, "2019-06-30")
    assert train.index.max() < test.index.min()
    assert len(train) + len(test) == len(returns)


def test_max_drawdown_by_hand():
    values = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown(values) == pytest.approx(-0.25)      # 120 to 90 is a 25% drop


def test_weights_ignore_the_future(returns):
    original = run_backtest(returns, "2019-06-30", risk_free_rate=0.03)

    future_changed = returns.copy()
    future_changed.loc["2019-07-01":] *= -1
    changed = run_backtest(future_changed, "2019-06-30", risk_free_rate=0.03)
    
    pd.testing.assert_frame_equal(original["weights"], changed["weights"])


def test_walk_forward_covers_the_right_years(returns):
    result = walk_forward(returns, lookback_years=1, risk_free_rate=0.03)
    # Data runs 2018 → late 2020, so with 1 year of history the tests are 2019 and 2020
    assert list(result["weights"]) == [2019, 2020]
    assert result["daily"].index.min().year == 2019


def test_walk_forward_ignores_the_future(returns):
    original = walk_forward(returns, lookback_years=1, risk_free_rate=0.03)

    future_changed = returns.copy()
    future_changed.loc["2020-01-01":] *= -1
    changed = walk_forward(future_changed, lookback_years=1, risk_free_rate=0.03)

    pd.testing.assert_frame_equal(original["weights"][2020], changed["weights"][2020])