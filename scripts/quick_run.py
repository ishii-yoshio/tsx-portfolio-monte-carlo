import pandas as pd

from mcportfolio.data import load_prices
from mcportfolio.metrics import daily_returns, portfolio_stats
from mcportfolio.optimize import max_sharpe_weights, min_volatility_weights
from mcportfolio.simulate import simulate_portfolios

TICKERS = ["RY.TO", "BMO.TO", "ENB.TO", "CNQ.TO", "CNR.TO",
           "BCE.TO", "L.TO", "AEM.TO", "FTS.TO", "CSU.TO"]
RISK_FREE_RATE = 0.03   # placeholder

prices = load_prices(TICKERS, "2014-01-01")
returns = daily_returns(prices)

results = simulate_portfolios(returns, n_portfolios=10_000,
                              risk_free_rate=RISK_FREE_RATE, seed=42)
best_random = results.loc[results["sharpe"].idxmax(), returns.columns]

portfolios = {
    "Equal weight": pd.Series(1 / len(returns.columns), index=returns.columns),
    "Best random": best_random,
    "Max Sharpe": max_sharpe_weights(returns, RISK_FREE_RATE),
    "Min volatility": min_volatility_weights(returns),
}

stats = pd.DataFrame({name: portfolio_stats(returns, w, RISK_FREE_RATE)
                      for name, w in portfolios.items()}).T
weights = pd.DataFrame(portfolios)

print(stats.round(3))
print()
print((weights * 100).round(1))