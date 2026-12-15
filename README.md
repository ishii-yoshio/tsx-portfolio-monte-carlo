# Does Portfolio Optimization Beat Equal Weighting? A Monte Carlo Study on TSX Stocks

![tests](https://github.com/ishii-yoshio/tsx-portfolio-monte-carlo/actions/workflows/tests.yml/badge.svg)

Mean-variance optimization looks impressive in a backtest. Does it still work once you remove hindsight? This project builds a tested Python package to find out, using 10 large TSX stocks (2014–2026), Bank of Canada T-bill yields, Monte Carlo simulation and walk-forward backtesting.

![Efficient frontier](images/efficient_frontier.png)

## Key findings

- **With hindsight, the optimizer looks clearly better.** The max-Sharpe portfolio beats equal weight by 0.29 Sharpe over 2014–2026 (1.35 vs 1.06).
- **Without hindsight, the edge disappears.** Re-optimizing each January using only the previous three years, the edge falls to 0.01 (0.95 vs 0.94). The optimizer beat equal weight in 6 of 10 years, no better than a coin flip.
- **Its higher returns came from higher risk.** Walk-forward, it returned 17.3% a year vs 15.2%, but with 16.0% vs 14.1% volatility.
- **Minimum variance didn't reduce risk out of sample.** Its realized volatility (13.9%) was barely below equal weight's (14.1%), and it had the lowest Sharpe ratio in every test.
- **The normal (GBM) model understates tail risk.** Simulating with real historical returns gives a 1-year 95% CVaR of 15.5%, about 28% worse than the normal model's 12.1%, even though their VaR is similar.

| Test | Max Sharpe | Equal weight | Edge |
|---|---|---|---|
| In-sample, with hindsight (2014–2026) | 1.353 | 1.064 | +0.289 |
| Single split: chosen on 2014–2019, tested 2020+ | 0.975 | 0.922 | +0.053 |
| Walk-forward, 3-year lookback (2017–2026) | 0.952 | 0.938 | +0.014 |

*The more honest the test, the smaller the edge.* A 5-year lookback window (tested with a flat 3% risk-free rate) reached the same conclusion.

![Walk-forward growth](images/walk_forward_growth.png)

## Method

**Universe.** Ten TSX large caps across sectors: RY and BMO (banks), ENB and CNQ (energy), CNR (rail), BCE (telecom), L (grocery), AEM (gold), FTS (utility), CSU (software). Daily adjusted prices from Yahoo Finance, so splits and dividends are included.

**Risk-free rate.** Government of Canada 3-month T-bill yields from the Bank of Canada Valet API. Each period is judged against the average yield over its own dates (about 0.9% in 2014–2019 and 2.4% from 2020), not one fixed rate.

**Monte Carlo portfolio search.** 10,000 long-only portfolios sampled from a Dirichlet distribution and scored with vectorized NumPy. Dirichlet sampling covers all weight combinations evenly; the common approach of normalizing random numbers clusters portfolios near equal weight. Results are benchmarked against a scipy (SLSQP) optimizer for the max-Sharpe and minimum-volatility portfolios and the efficient frontier. Random search came within about 2% of the optimal Sharpe ratio; the gap exists because optimal portfolios hold exactly 0% of several stocks, which random sampling almost never produces.

**Backtests.**
- *Single split:* weights chosen on 2014–2019, evaluated on 2020 onward.
- *Walk-forward:* each January, weights are re-chosen from the previous three years and held for that year.
- Portfolios are rebalanced daily to their target weights with no transaction costs.
- A unit test guards against look-ahead bias: changing future returns must not change weights chosen before them.

**Simulating future outcomes.** 5,000 five-year paths for the equal-weight portfolio, using two methods: a normal (GBM-style) model, and a block bootstrap that stitches together random 20-day blocks of real returns, preserving crashes and fat tails.

| Method | 1y VaR 95% | 1y CVaR 95% | 1y P(loss) | 5y median | 5y 5th pct | 5y P(loss) |
|---|---|---|---|---|---|---|
| Normal (GBM) | 7.1% | 12.1% | 13.3% | +116.8% | +31.0% | 0.7% |
| Block bootstrap | 7.8% | 15.5% | 10.8% | +117.1% | +29.7% | 0.9% |

The bootstrap shows fewer losing years but deeper losses when they happen, which reflects the negative skew of real equity returns that a symmetric normal model cannot capture.

![Simulated futures](images/simulated_futures.png)

## Limitations

- **Small universe:** 10 stocks in one market over one 12-year period that was strong for these names.
- **Survivorship bias:** the stocks were chosen in 2026, knowing they all survived and grew.
- **No trading costs or taxes,** and daily rebalancing. Costs would hurt the optimizer more, since its weights change more.
- **Optimistic centre:** the simulations assume future returns average like 2014–2026, so the 5-year outcomes are optimistic. The *shape* of the risk is more reliable than its *level*.
- **One crash:** the optimizer's smaller max drawdown (about −27% vs −33%) comes largely from a single event, March 2020.

## Project structure

```
src/mcportfolio/
    config.py      tickers, dates and settings
    data.py        price and T-bill downloads, cleaning
    metrics.py     returns, volatility, Sharpe ratio
    simulate.py    vectorized Monte Carlo portfolio search
    optimize.py    max-Sharpe, min-volatility, efficient frontier
    backtest.py    single-split and walk-forward backtests
    forecast.py    future-path simulation, VaR and CVaR
    plots.py       charts
scripts/           one script per analysis; each saves a chart to images/
tests/             pytest suite (runs offline on synthetic data)
```

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest

python scripts/frontier_chart.py
python scripts/run_backtest.py
python scripts/run_walk_forward.py
python scripts/simulate_future.py
```

## Acknowledgements

This project started from the capstone of [Python Programming Fundamentals] (CFA Institute). It is an independent rewrite and extension; no course code, data or materials are included. Beyond the course: Dirichlet sampling, vectorization, the scipy optimizer and efficient frontier, out-of-sample and walk-forward testing, Bank of Canada risk-free rates, future-outcome simulation with VaR and CVaR, and a unit-test suite.

## License

MIT © 2026 [AARON ISHII-DUNCAN]