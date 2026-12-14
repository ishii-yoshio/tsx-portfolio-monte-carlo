import json
import urllib.request

import pandas as pd
import yfinance as yf

BOC_URL = "https://www.bankofcanada.ca/valet/observations/{series}/json?start_date={start}"
THREE_MONTH_TBILL = "TB.CDN.90D.MID"   # Government of Canada 3-month treasury bill yield


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Check for empty tickers and drop dates with any missing price."""
    empty = prices.columns[prices.isna().all()]
    if len(empty) > 0:
        raise ValueError(f"No data returned for: {list(empty)}")

    return prices.dropna()


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted closing prices.

    Returns a DataFrame indexed by date, with one column per ticker.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    return clean_prices(raw["Close"])


def parse_valet(data: dict, series: str) -> pd.Series:
    """Turn a Bank of Canada Valet JSON response into a Series of annual rates (0.03 = 3%)."""
    rates = {}
    for observation in data["observations"]:
        value = observation.get(series, {}).get("v")
        if value not in (None, ""):                 # skip days with no published value
            rates[observation["d"]] = float(value) / 100

    rate = pd.Series(rates, dtype=float)
    rate.index = pd.to_datetime(rate.index)
    return rate.sort_index()


def load_risk_free_rate(start: str, series: str = THREE_MONTH_TBILL) -> pd.Series:
    """Download daily Canadian T-bill yields from the Bank of Canada."""
    url = BOC_URL.format(series=series, start=start)
    with urllib.request.urlopen(url, timeout=30) as response:
        data = json.load(response)
    return parse_valet(data, series)