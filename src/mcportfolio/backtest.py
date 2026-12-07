import pandas as pd

from mcportfolio.metrics import portfolio_stats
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