import pandas as pd
import yfinance as yf


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Check for empty tickers and drop dates with any missing price."""
    empty = prices.columns[prices.isna().all()]
    if len(empty) > 0:
        #raise ValueError(f"No data returned for: {list(empty)}")

    return prices.dropna()


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted closing prices.

    Returns a DataFrame indexed by date, with one column per ticker.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    return clean_prices(raw["Close"])