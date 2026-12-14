from pathlib import Path

from mcportfolio.backtest import run_backtest
from mcportfolio.config import SPLIT_DATE, START, TICKERS
from mcportfolio.data import load_prices, load_risk_free_rate
from mcportfolio.metrics import daily_returns
from mcportfolio.plots import plot_growth

Path("images").mkdir(exist_ok=True)

returns = daily_returns(load_prices(TICKERS, START))
risk_free = load_risk_free_rate(START)
results = run_backtest(returns, SPLIT_DATE, risk_free)

print("IN SAMPLE (2014–2019): what each strategy looked like when chosen")
print(results["in_sample"].round(3))
print()
print("OUT OF SAMPLE (2020 onward): what actually happened")
print(results["out_of_sample"].round(3))
print()
print("Weights chosen using 2014–2019 data (%)")
print((results["weights"] * 100).round(1))

plot_growth(results["growth"],
            "Out of sample: $10,000 invested Jan 2020, weights chosen on 2014–2019",
            "images/out_of_sample_growth.png")
print("\nSaved images/out_of_sample_growth.png")