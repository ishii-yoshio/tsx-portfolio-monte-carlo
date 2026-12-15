import numpy as np
import pandas as pd
import pytest

from mcportfolio.forecast import fan_bands, risk_summary, simulate_paths


@pytest.fixture
def daily():
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0.0005, 0.01, size=1000))


@pytest.mark.parametrize("method", ["normal", "bootstrap"])
def test_paths_have_the_right_shape(daily, method):
    paths = simulate_paths(daily, horizon_days=252, n_paths=100, method=method, seed=1)
    assert paths.shape == (100, 253)          # 100 paths, start + 252 days
    assert (paths[:, 0] == 10_000).all()      # every path starts at $10,000


def test_bootstrap_only_uses_real_days():
    history = pd.Series([0.01, -0.02, 0.03])
    paths = simulate_paths(history, horizon_days=50, n_paths=20, block_size=1, seed=1)
    simulated_days = paths[:, 1:] / paths[:, :-1] - 1
    assert np.isin(simulated_days.round(10), history.round(10)).all()


def test_cvar_is_at_least_var(daily):
    paths = simulate_paths(daily, horizon_days=252, n_paths=2000, seed=1)
    summary = risk_summary(paths)
    assert summary["CVaR"] >= summary["VaR"]  # average of the worst 5% ≥ the 5% cutoff


def test_prob_of_loss_by_hand():
    paths = np.array([[100.0, 90.0], [100.0, 110.0], [100.0, 120.0], [100.0, 80.0]])
    result = risk_summary(paths)
    assert result["prob. of loss"] == pytest.approx(0.5)