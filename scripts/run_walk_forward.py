from pathlib import Path

from mcportfolio.backtest import walk_forward
from mcportfolio.config import LOOKBACK_YEARS, START, TICKERS
from mcportfolio.data import load_prices, load_risk_free_rate
from mcportfolio.metrics import daily_returns
from mcportfolio.plots import plot_growth

Path("images").mkdir(exist_ok=True)

returns = daily_returns(load_prices(TICKERS, START))
risk_free = load_risk_free_rate(START)
results = walk_forward(returns, LOOKBACK_YEARS, risk_free)

by_year = results["by_year"]
first, last = by_year.index.min(), by_year.index.max()

print(f"WALK-FORWARD {first}–{last}: weights re-chosen each January "
      f"from the previous {LOOKBACK_YEARS} years")
print(results["stats"].round(3))
print()
print("Calendar-year returns (%)")
print((by_year * 100).round(1))

wins = (by_year["Max Sharpe"] > by_year["Equal weight"]).sum()
print(f"\nMax Sharpe beat Equal weight in {wins} of {len(by_year)} years")

plot_growth(results["growth"],
            f"Walk-forward: $10,000 from {first}, weights re-chosen every January",
            "images/walk_forward_growth.png")
print("Saved images/walk_forward_growth.png")