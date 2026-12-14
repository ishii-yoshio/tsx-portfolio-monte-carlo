from pathlib import Path

import pandas as pd

from mcportfolio.config import SEED, START, TICKERS
from mcportfolio.data import load_prices, load_risk_free_rate
from mcportfolio.metrics import daily_returns, portfolio_stats, rate_for
from mcportfolio.optimize import efficient_frontier, max_sharpe_weights, min_volatility_weights
from mcportfolio.plots import plot_efficient_frontier
from mcportfolio.simulate import simulate_portfolios

Path("images").mkdir(exist_ok=True)

returns = daily_returns(load_prices(TICKERS, START))
risk_free = load_risk_free_rate(START)
print(f"Average 3-month T-bill yield over the period: {rate_for(risk_free, returns.index):.2%}")

simulated = simulate_portfolios(returns, 10_000, risk_free, SEED)
frontier = efficient_frontier(returns)

portfolios = {
    "Max Sharpe": max_sharpe_weights(returns, risk_free),
    "Min volatility": min_volatility_weights(returns),
    "Equal weight": pd.Series(1 / len(returns.columns), index=returns.columns),
}
stats = {name: portfolio_stats(returns, w, risk_free) for name, w in portfolios.items()}

print(pd.DataFrame(stats).T.round(3))
plot_efficient_frontier(simulated, frontier, stats, "images/efficient_frontier.png")
print("Saved images/efficient_frontier.png")
