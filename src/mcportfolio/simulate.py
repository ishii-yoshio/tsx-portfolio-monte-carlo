import numpy as np
import pandas as pd

from mcportfolio.metrics import TRADING_DAYS, rate_for


def random_weights(n_portfolios: int, tickers, seed: int | None = None) -> pd.DataFrame:
    """Random long-only weights, spread evenly over all possible mixes (Dirichlet)."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(tickers)), size=n_portfolios)
    return pd.DataFrame(w, columns=list(tickers))


def simulate_portfolios(
    returns: pd.DataFrame,
    n_portfolios: int = 10_000,
    risk_free_rate: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Score many random portfolios at once.

    Returns one row per portfolio: its weights plus return, volatility and Sharpe.
    """
    weights = random_weights(n_portfolios, returns.columns, seed)
    W = weights.to_numpy()                                  # 10,000 × n_stocks

    mean = returns.mean().to_numpy() * TRADING_DAYS         # annual return per stock
    cov = returns.cov().to_numpy() * TRADING_DAYS           # annual covariance

    port_return = W @ mean                                  # one number per portfolio
    port_vol = np.sqrt(np.sum((W @ cov) * W, axis=1))       # w·Σ·w for every row at once

    results = weights.copy()
    results["return"] = port_return
    results["volatility"] = port_vol
    results["sharpe"] = (port_return - rate_for(risk_free_rate, returns.index)) / port_vol
    return results