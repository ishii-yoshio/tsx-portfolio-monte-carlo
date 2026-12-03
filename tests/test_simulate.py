import numpy as np
import pandas as pd
import pytest

from mcportfolio.metrics import portfolio_stats
from mcportfolio.simulate import random_weights, simulate_portfolios


def test_random_weights_are_valid():
    w = random_weights(1000, ["AAA", "BBB", "CCC"], seed=42)
    assert np.allclose(w.sum(axis=1), 1.0)   # every row adds to 1
    assert (w >= 0).all().all()              # no negative weights (no short selling)


def test_matches_portfolio_stats():
    returns = pd.DataFrame({
        "AAA": [0.01, -0.03, 0.02, 0.00],
        "BBB": [-0.02, 0.01, 0.00, 0.03],
    })

    results = simulate_portfolios(returns, n_portfolios=5, risk_free_rate=0.03, seed=1)
    row = results.iloc[0]
    weights = row[returns.columns]

    expected = portfolio_stats(returns, weights, risk_free_rate=0.03)

    assert row["sharpe"] == pytest.approx(expected["sharpe"])