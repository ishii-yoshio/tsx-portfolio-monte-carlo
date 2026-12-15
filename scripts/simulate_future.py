from pathlib import Path

import pandas as pd

from mcportfolio.config import SEED, START, TICKERS
from mcportfolio.data import load_prices
from mcportfolio.forecast import fan_bands, risk_summary, simulate_paths
from mcportfolio.metrics import daily_returns
from mcportfolio.plots import plot_fan

HORIZON_YEARS = 5
N_PATHS = 5_000

Path("images").mkdir(exist_ok=True)

returns = daily_returns(load_prices(TICKERS, START))

# Equal weight: the strategy that held up best in the out-of-sample tests
weights = pd.Series(1 / len(returns.columns), index=returns.columns)
daily = returns @ weights

rows = {}
for method in ("normal", "bootstrap"):
    paths = simulate_paths(daily, HORIZON_YEARS * 252, N_PATHS, method, seed=SEED)
    one_year = risk_summary(paths[:, :253])          # first 252 trading days
    full = risk_summary(paths)
    rows[method] = {
        "1y VaR 95%": one_year["VaR"],
        "1y CVaR 95%": one_year["CVaR"],
        "1y P(loss)": one_year["prob. of loss"],
        f"{HORIZON_YEARS}y median": full["median"],
        f"{HORIZON_YEARS}y 5th pct": full["5th percentile"],
        f"{HORIZON_YEARS}y P(loss)": full["prob. of loss"],
    }
    if method == "bootstrap":
        bands = fan_bands(paths)

print(f"Equal-weight portfolio, {N_PATHS:,} simulated paths (all figures in %)")
print((pd.DataFrame(rows).T * 100).round(1).to_string())

plot_fan(bands,
         f"Equal-weight portfolio: {N_PATHS:,} simulated {HORIZON_YEARS}-year futures (block bootstrap)",
         "images/simulated_futures.png")
print("\nSaved images/simulated_futures.png")