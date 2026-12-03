import numpy as np
import pandas as pd
import pytest

from mcportfolio.metrics import daily_returns, portfolio_stats


def test_daily_returns_by_hand():
    prices = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]})
    result = daily_returns(prices)
    # 100 → 110 is +10%, then 110 → 99 is −10%
    assert result["AAA"].tolist() == pytest.approx([0.10, -0.10])

def test_weight_order_does_not_matter():
    returns = pd.DataFrame({
        "AAA": [0.01, -0.03, 0.02, 0.00],
        "BBB": [-0.02, 0.01, 0.00, 0.03], 
    })

    w1 = pd.Series({"AAA": 0.7, "BBB": 0.3})
    w2 = pd.Series({"BBB": 0.3, "AAA": 0.7})

    stats1 = portfolio_stats(returns, w1, risk_free_rate=0.03)
    stats2 = portfolio_stats(returns, w2, risk_free_rate=0.03)

    assert stats1["sharpe"] == pytest.approx(stats2["sharpe"])