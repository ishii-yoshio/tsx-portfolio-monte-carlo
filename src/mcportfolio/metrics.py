import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Percentage change from one day to the next (0.01 = 1%)."""
    return prices.pct_change().dropna()


def portfolio_stats(returns: pd.DataFrame, weights: pd.Series, risk_free_rate: float) -> dict:
    """Annualized return, volatility and Sharpe ratio for one set of weights."""
    # Line weights up with the return columns BY NAME, not by position
    w = weights.reindex(returns.columns)
    if w.isna().any():
        raise ValueError(f"Missing weights for: {list(w[w.isna()].index)}")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights sum to {w.sum():.4f}, not 1")

    annual_return = (w @ returns.mean()) * TRADING_DAYS
    annual_vol = np.sqrt(w @ returns.cov() @ w * TRADING_DAYS)
    sharpe = (annual_return - risk_free_rate) / annual_vol

    return {"return": annual_return, "volatility": annual_vol, "sharpe": sharpe}