import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mcportfolio.metrics import TRADING_DAYS, rate_for


def _annualized(returns: pd.DataFrame):
    """Annual mean return per stock and annual covariance matrix, as NumPy arrays."""
    return returns.mean().to_numpy() * TRADING_DAYS, returns.cov().to_numpy() * TRADING_DAYS


def _optimize(returns: pd.DataFrame, objective, extra_constraints=()) -> pd.Series:
    """Find the long-only weights (each 0–100%, summing to 1) that minimize `objective`."""
    n = returns.shape[1]
    result = minimize(
        objective,
        x0=np.full(n, 1 / n),                       # start from equal weights
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,                    # no short selling, no leverage
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_constraints],
    )
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")

    w = np.clip(result.x, 0, None)                  # tidy tiny negatives like -1e-17
    return pd.Series(w / w.sum(), index=returns.columns)


def max_sharpe_weights(returns: pd.DataFrame, risk_free_rate: float) -> pd.Series:
    """The portfolio with the highest possible Sharpe ratio."""
    mean, cov = _annualized(returns)
    rf = rate_for(risk_free_rate, returns.index)

    def negative_sharpe(w):
        return -(w @ mean - rf) / np.sqrt(w @ cov @ w)

    return _optimize(returns, negative_sharpe)


def min_volatility_weights(returns: pd.DataFrame) -> pd.Series:
    """The portfolio with the lowest possible volatility."""
    _, cov = _annualized(returns)

    def volatility(w):
        return np.sqrt(w @ cov @ w)

    return _optimize(returns, volatility)


def efficient_frontier(returns: pd.DataFrame, n_points: int = 40) -> pd.DataFrame:
    """The lowest possible volatility for each target return, from the
    min-volatility portfolio up to the single best-returning stock."""
    mean, cov = _annualized(returns)

    def volatility(w):
        return np.sqrt(w @ cov @ w)

    lowest = min_volatility_weights(returns).to_numpy() @ mean
    targets = np.linspace(lowest, mean.max(), n_points)

    points = []
    for target in targets:
        hit_target = {"type": "eq", "fun": lambda w, t=target: w @ mean - t}
        w = _optimize(returns, volatility, [hit_target]).to_numpy()
        points.append({"return": w @ mean, "volatility": volatility(w)})
    return pd.DataFrame(points)