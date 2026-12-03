import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mcportfolio.metrics import TRADING_DAYS


def _optimize(returns: pd.DataFrame, objective) -> pd.Series:
    """Find the long-only weights (each 0–100%, summing to 1) that minimize `objective`."""
    n = returns.shape[1]
    result = minimize(
        objective,
        x0=np.full(n, 1 / n),                       # start from equal weights
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,                    # no short selling, no leverage
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")

    w = np.clip(result.x, 0, None)                  # tidy tiny negatives like -1e-17
    return pd.Series(w / w.sum(), index=returns.columns)


def max_sharpe_weights(returns: pd.DataFrame, risk_free_rate: float) -> pd.Series:
    """The portfolio with the highest possible Sharpe ratio."""
    mean = returns.mean().to_numpy() * TRADING_DAYS
    cov = returns.cov().to_numpy() * TRADING_DAYS

    def negative_sharpe(w):
        return -(w @ mean - risk_free_rate) / np.sqrt(w @ cov @ w)

    return _optimize(returns, negative_sharpe)


def min_volatility_weights(returns: pd.DataFrame) -> pd.Series:
    """The portfolio with the lowest possible volatility."""
    cov = returns.cov().to_numpy() * TRADING_DAYS

    def volatility(w):
        return np.sqrt(w @ cov @ w)

    return _optimize(returns, volatility)