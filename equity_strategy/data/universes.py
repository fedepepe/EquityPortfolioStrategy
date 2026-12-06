"""Constituent lists of the supported stock universes."""
import io
import urllib.request
from functools import cache

import pandas as pd

from equity_strategy.config import dataset_dir
from equity_strategy.data import stoxx
from equity_strategy.definitions import StockUniverses

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia rejects requests without a descriptive User-Agent (HTTP 403)
HTTP_USER_AGENT = "equity-strategy/1.0 (research backtesting script)"
HTTP_TIMEOUT = 60
STOXXE600_INDEX_SYMBOL = "SXXP"


def get_tickers(dataset: str) -> list[str]:
    """Current constituents of ``dataset`` as listed by the index provider.

    Raises ``RuntimeError`` rather than returning an empty list, so that no download runs without tickers.
    """
    if dataset == StockUniverses.STOXXE600:
        # already Yahoo symbols, resolved from the STOXX selection list (see stoxx.py)
        tickers = stoxx.constituents(STOXXE600_INDEX_SYMBOL, dataset_dir(StockUniverses.STOXXE600))
    elif dataset == StockUniverses.SP500:
        tickers = fetch_sp500_tickers()
    else:
        raise ValueError(f"Unknown stock universe: {dataset!r}")
    if not tickers:
        raise RuntimeError(f"No constituents found for {dataset}; nothing was downloaded.")
    return tickers


def to_yahoo_symbol(symbol: str) -> str:
    """Map an index-provider symbol to its Yahoo Finance ticker (Swiss ``.S`` becomes ``.SW``)."""
    if symbol.endswith(".S"):
        return f"{symbol[:-2]}.SW"
    return symbol


def fetch_sp500_tickers() -> list[str]:
    """S&P 500 constituents from the Wikipedia list (fetched once per process)."""
    return list(_cached_sp500_tickers())


@cache
def _cached_sp500_tickers() -> tuple[str, ...]:
    request = urllib.request.Request(SP500_WIKIPEDIA_URL, headers={"User-Agent": HTTP_USER_AGENT})
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
        page_html = response.read().decode("utf-8")
    constituents = pd.read_html(io.StringIO(page_html), header=0)[0]
    return tuple(constituents["Symbol"])
