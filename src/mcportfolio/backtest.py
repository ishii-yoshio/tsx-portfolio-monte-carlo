import numpy as np
import pandas as pd

from mcportfolio.metrics import TRADING_DAYS, portfolio_stats, rate_for
from mcportfolio.optimize import max_sharpe_weights, min_volatility_weights


def split_returns(returns: pd.DataFrame, split_date: str):
    """Training data up to and including split_date; test data strictly after it."""
    cutoff = pd.Timestamp(split_date)
    return returns.loc[returns.index <= cutoff], returns.loc[returns.index > cutoff]


def choose_weights(train: pd.DataFrame, risk_free_rate: float) -> pd.DataFrame:
    """Each strategy's weights, chosen using ONLY the training data."""
    return pd.DataFrame({
        "Equal weight": pd.Series(1 / train.shape[1], index=train.columns),
        "Max Sharpe": max_sharpe_weights(train, risk_free_rate),
        "Min volatility": min_volatility_weights(train),
    })


def growth_of(returns: pd.DataFrame, weights: pd.DataFrame, start_value: float = 10_000):
    """Value of each portfolio over time (rebalanced daily back to its target weights)."""
    daily = returns @ weights                       # one column of daily returns per strategy
    return start_value * (1 + daily).cumprod()


def max_drawdown(values: pd.Series) -> float:
    """Worst peak-to-trough fall, e.g. -0.35 means a 35% drop from a previous high."""
    return (values / values.cummax() - 1).min()


def run_backtest(returns: pd.DataFrame, split_date: str, risk_free_rate: float) -> dict:
    """Pick weights on the training period, then score them on both periods."""
    train, test = split_returns(returns, split_date)
    weights = choose_weights(train, risk_free_rate)
    growth = growth_of(test, weights)

    def score(data):
        return pd.DataFrame({name: portfolio_stats(data, weights[name], risk_free_rate)
                             for name in weights.columns}).T

    out_of_sample = score(test)
    out_of_sample["max drawdown"] = [max_drawdown(growth[name]) for name in weights.columns]

    return {
        "weights": weights,
        "in_sample": score(train),
        "out_of_sample": out_of_sample,
        "growth": growth,
    }


# ---------------------------------------------------------------------------
# Step 6b: walk-forward test (re-choose the weights every January)
# ---------------------------------------------------------------------------

def summarize(daily: pd.DataFrame, risk_free_rate: float) -> pd.DataFrame:
    """Annual return, volatility, Sharpe and max drawdown for each column of daily returns."""
    annual_return = daily.mean() * TRADING_DAYS
    annual_vol = daily.std() * np.sqrt(TRADING_DAYS)
    growth = (1 + daily).cumprod()
    return pd.DataFrame({
        "return": annual_return,
        "volatility": annual_vol,
        "sharpe": (annual_return - rate_for(risk_free_rate, daily.index)) / annual_vol,
        "max drawdown": growth.apply(max_drawdown),
    })


def walk_forward(returns: pd.DataFrame, lookback_years: int, risk_free_rate: float) -> dict:
    """Each January, choose weights from the previous `lookback_years` years only,
    then hold them for that calendar year. Repeat for every year with enough history."""
    years = returns.index.year
    first_year = years.min() + lookback_years

    yearly_weights = {}
    daily_pieces = []
    for year in range(first_year, years.max() + 1):
        train = returns.loc[(years >= year - lookback_years) & (years < year)]
        test = returns.loc[years == year]

        weights = choose_weights(train, risk_free_rate)
        yearly_weights[year] = weights
        daily_pieces.append(test @ weights)

    daily = pd.concat(daily_pieces)
    return {
        "weights": yearly_weights,                                  # {year: weights table}
        "daily": daily,                                             # strategy daily returns
        "growth": 10_000 * (1 + daily).cumprod(),
        "stats": summarize(daily, risk_free_rate),
        "by_year": (1 + daily).groupby(daily.index.year).prod() - 1,  # calendar-year returns
    }