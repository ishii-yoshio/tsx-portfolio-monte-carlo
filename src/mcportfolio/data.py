import pandas as pd
import yfinance as yf


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted closing prices.

    Returns a DataFrame indexed by date, with one column per ticker.
    """
    
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    prices = raw["Close"]

    empty = prices.columns[prices.isna().all()]
    if len(empty) > 0:
        raise ValueError(f"No data returned for: {list(empty)}")

    prices = prices.dropna()

    return prices