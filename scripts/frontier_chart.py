from pathlib import Path

import pandas as pd

from mcportfolio.config import RISK_FREE_RATE, SEED, START, TICKERS
from mcportfolio.data import load_prices
from mcportfolio.metrics import daily_returns, portfolio_stats
from mcportfolio.optimize import efficient_frontier, max_sharpe_weights, min_volatility_weights
from mcportfolio.plots import plot_efficient_frontier
from mcportfolio.simulate import simulate_portfolios

Path("images").mkdir(exist_ok=True)

returns = daily_returns(load_prices(TICKERS, START))
simulated = simulate_portfolios(returns, 10_000, RISK_FREE_RATE, SEED)
frontier = efficient_frontier(returns)

equal = pd.Series(1 / len(returns.columns), index=returns.columns)
marked = {
    "Max Sharpe": portfolio_stats(returns, max_sharpe_weights(returns, RISK_FREE_RATE), RISK_FREE_RATE),
    "Min volatility": portfolio_stats(returns, min_volatility_weights(returns), RISK_FREE_RATE),
    "Equal weight": portfolio_stats(returns, equal, RISK_FREE_RATE),
}

plot_efficient_frontier(simulated, frontier, marked, "images/efficient_frontier.png")
print("Saved images/efficient_frontier.png")