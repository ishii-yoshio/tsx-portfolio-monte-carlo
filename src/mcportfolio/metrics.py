import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Percentage change from one day to the next (0.01 = 1%)."""
    return prices.pct_change().dropna()


def rate_for(risk_free_rate, index: pd.DatetimeIndex) -> float:
    """The risk-free rate to use for a period.

    A plain number is used as-is. A Series of daily rates is averaged over
    the dates in `index`, so each period is judged against the rates of its own time.
    """
    if not isinstance(risk_free_rate, pd.Series):
        return risk_free_rate

    if index.tz is not None:                       # matches time-zone-free rate dates
        index = index.tz_localize(None)
    period = risk_free_rate.loc[index.min():index.max()]
    if period.empty:
        raise ValueError("No risk-free rate data covers this period")
    return float(period.mean())


def portfolio_stats(returns: pd.DataFrame, weights: pd.Series, risk_free_rate) -> dict:
    """Annualized return, volatility and Sharpe ratio for one set of weights."""
    # Lines the weights up with the return columns by name and not by position
    w = weights.reindex(returns.columns)
    if w.isna().any():
        raise ValueError(f"Missing weights for: {list(w[w.isna()].index)}")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights sum to {w.sum():.4f}, not 1")

    rf = rate_for(risk_free_rate, returns.index)
    annual_return = (w @ returns.mean()) * TRADING_DAYS
    annual_vol = np.sqrt(w @ returns.cov() @ w * TRADING_DAYS)
    sharpe = (annual_return - rf) / annual_vol

    return {"return": annual_return, "volatility": annual_vol, "sharpe": sharpe}