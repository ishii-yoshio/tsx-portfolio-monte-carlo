import numpy as np
import pandas as pd


def simulate_paths(
    daily: pd.Series,
    horizon_days: int,
    n_paths: int = 5_000,
    method: str = "bootstrap",
    block_size: int = 20,
    start_value: float = 10_000,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate future portfolio values from a history of daily portfolio returns.

    method="normal":    draw each day from a normal distribution with the
                        historical mean and volatility (the classic GBM-style model).
    method="bootstrap": stitch together random blocks of REAL past days, which keeps
                        the crashes, fat tails and calm/volatile spells of real markets.

    Returns an array of shape (n_paths, horizon_days + 1); column 0 is the start value.
    """
    rng = np.random.default_rng(seed)
    history = daily.to_numpy()

    if method == "normal":
        sampled = rng.normal(history.mean(), history.std(), size=(n_paths, horizon_days))
    elif method == "bootstrap":
        n_blocks = -(-horizon_days // block_size)                   # round up
        starts = rng.integers(0, len(history) - block_size + 1, size=(n_paths, n_blocks))
        days = (starts[:, :, None] + np.arange(block_size)).reshape(n_paths, -1)
        sampled = history[days[:, :horizon_days]]
    else:
        raise ValueError(f"Unknown method: {method!r} (use 'normal' or 'bootstrap')")

    growth = np.cumprod(1 + sampled, axis=1)
    return start_value * np.hstack([np.ones((n_paths, 1)), growth])


def risk_summary(paths: np.ndarray, confidence: float = 0.95) -> dict:
    """Outcome statistics at the end of the simulated paths.

    VaR:  the loss you exceed only (1 - confidence) of the time, e.g. the worst 5%.
    CVaR: the AVERAGE loss within that worst 5%: how bad the bad cases are.
    Both are returned as positive fractions of the starting value (0.20 = a 20% loss).
    """
    total_return = paths[:, -1] / paths[:, 0] - 1
    cutoff = np.quantile(total_return, 1 - confidence)
    return {
        "median": np.median(total_return),
        "5th percentile": np.quantile(total_return, 0.05),
        "95th percentile": np.quantile(total_return, 0.95),
        "prob. of loss": (total_return < 0).mean(),
        "VaR": -cutoff,
        "CVaR": -total_return[total_return <= cutoff].mean(),
    }


def fan_bands(paths: np.ndarray, percentiles=(5, 25, 50, 75, 95)) -> pd.DataFrame:
    """Value at each percentile on each simulated day; one column per percentile."""
    values = np.percentile(paths, percentiles, axis=0).T
    return pd.DataFrame(values, columns=list(percentiles))