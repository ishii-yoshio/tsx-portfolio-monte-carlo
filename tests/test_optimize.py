import numpy as np
import pandas as pd
import pytest

from mcportfolio.metrics import portfolio_stats
from mcportfolio.optimize import efficient_frontier, max_sharpe_weights, min_volatility_weights
from mcportfolio.simulate import simulate_portfolios


@pytest.fixture
def returns():
    # 500 days of fake returns for 3 stocks with different average returns and risk
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[0.0008, 0.0004, 0.0006], scale=[0.02, 0.01, 0.015], size=(500, 3))
    return pd.DataFrame(data, columns=["AAA", "BBB", "CCC"])


def test_optimal_weights_are_valid(returns):
    w = max_sharpe_weights(returns, risk_free_rate=0.03)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


def test_optimizer_beats_every_random_portfolio(returns):
    w = max_sharpe_weights(returns, risk_free_rate=0.03)
    optimal = portfolio_stats(returns, w, risk_free_rate=0.03)
    random = simulate_portfolios(returns, n_portfolios=10_000, risk_free_rate=0.03, seed=1)
    assert optimal["sharpe"] >= random["sharpe"].max() - 1e-6


def test_min_volatility_beats_every_random_portfolio(returns):
    w = min_volatility_weights(returns)
    optimal = portfolio_stats(returns, w, risk_free_rate=0.03)
    random = simulate_portfolios(returns, n_portfolios=10_000, risk_free_rate=0.03, seed=1)
    assert optimal["volatility"] <= random["volatility"].min() + 1e-6


def test_frontier_starts_at_min_volatility(returns):
    frontier = efficient_frontier(returns)
    lowest = portfolio_stats(returns, min_volatility_weights(returns), risk_free_rate=0.03)
    assert frontier["volatility"].iloc[0] == pytest.approx(lowest["volatility"], rel=1e-4)