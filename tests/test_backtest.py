import numpy as np
import pandas as pd
import pytest

from mcportfolio.backtest import max_drawdown, run_backtest, split_returns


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
    assert max_drawdown(values) == pytest.approx(-0.25)      # 120 → 90 is a 25% fall


def test_weights_ignore_the_future(returns):
    original = run_backtest(returns, "2019-06-30", risk_free_rate=0.03)

    future_changed = returns.copy()
    future_changed.loc["2019-07-01":] *= -1
    changed = run_backtest(future_changed, "2019-06-30", risk_free_rate=0.03)
    
    pd.testing.assert_frame_equal(original["weights"], changed["weights"])