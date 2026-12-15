import numpy as np
import pandas as pd
import pytest

from mcportfolio.data import clean_prices, parse_valet


def test_drops_dates_with_missing_prices():
    # Fake data: stock BBB has no price on Jan 3
    prices = pd.DataFrame(
        {"AAA": [10.0, 11.0, 12.0], "BBB": [20.0, np.nan, 22.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )

    result = clean_prices(prices)

    assert len(result) == 2                                  # one date removed
    assert pd.Timestamp("2024-01-03") not in result.index    # the right one

def test_raises_for_ticker_with_no_data():
    # SET UP: AAA is normal, BAD has no data at all
    prices = pd.DataFrame(
        {"AAA": [10.0, 11.0, 12.0], "BAD": [np.nan, np.nan, np.nan]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )

    # RUN + CHECK: clean_prices should raise a ValueError
    with pytest.raises(ValueError):
        clean_prices(prices)


def test_parse_valet_converts_percent_and_skips_blanks():
    data = {"observations": [
        {"d": "2024-01-03", "TB.CDN.90D.MID": {"v": "5.00"}},
        {"d": "2024-01-02", "TB.CDN.90D.MID": {"v": "4.90"}},
        {"d": "2024-01-04", "TB.CDN.90D.MID": {"v": ""}},
    ]}
    rate = parse_valet(data, "TB.CDN.90D.MID")
    assert rate.tolist() == pytest.approx([0.049, 0.05])     # percent → decimal, blank skipped
    assert rate.index[0] == pd.Timestamp("2024-01-02")       # sorted by date