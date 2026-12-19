"""Download Yahoo Finance data for a stock universe and load it from the on-disk cache.

Cached files, all under ``<PROJECT_ROOT>/<dataset>/``:

- ``prices_intraday_<date>.pkl``  raw intraday OHLCV downloads
- ``close_intraday_adj.pkl``      merged, back-adjusted intraday closes, keyed by day
- ``prices_daily.pkl``            daily OHLCV (dividend/split adjusted)
- ``stk_data_<date>.pkl`` / ``stk_data.pkl``  ``yf.Ticker.info`` snapshots
- ``mktcap.pkl``                  market caps from 2021-03-25 to 2022-03, kept by an older version (read only)
- ``retvol_daily_<date>.pkl``     daily returns / realized volatility / market cap (recomputed daily)
- ``mkt_data_<date>.pkl``         benchmark index and returns (re-downloaded daily)
"""
import datetime as dt
import logging
import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yfinance as yf

from equity_strategy.config import YMD_DATE_FORMAT, dataset_dir
from equity_strategy.data import yahoo_tools
from equity_strategy.data.universes import get_tickers, to_yahoo_symbol
from equity_strategy.definitions import StockUniverses

logger = logging.getLogger(__name__)

BENCHMARK_SYMBOLS = {
    StockUniverses.SP500: "^SP500TR",
    StockUniverses.STOXXE600: "^STOXX",
}

# Yahoo Finance serves 1-minute bars for the last 30 days and 5-minute bars for the last 60 days,
# and refuses a whole request whose start is older than that
ONE_MINUTE_HISTORY_DAYS = 30
FIVE_MINUTE_HISTORY_DAYS = 60
# 1-minute bars are only requested for days this many days inside the limit: a full download takes
# several minutes, and a request planned at the limit would cross it before it is sent
ONE_MINUTE_SAFETY_DAYS = 1
# A request with fewer tickers than this fraction of the best request is reported as incomplete
MIN_REQUEST_TICKER_FRACTION = 0.5
DEFAULT_INTRADAY_LOOKBACK_DAYS = 59
# Days with a smaller fraction of valid intraday prices are discarded
MIN_VALID_INTRADAY_FRACTION = 0.4
STOCK_INFO_DOWNLOAD_ATTEMPTS = 5
STOCK_INFO_RETRY_SECONDS = 10
# yfinance returns an empty table instead of raising when a download fails: benchmark data covering
# fewer of the trading days than this fraction is treated as a failed download, retried and never cached
MIN_BENCHMARK_COVERAGE = 0.9
BENCHMARK_DOWNLOAD_ATTEMPTS = 3
BENCHMARK_RETRY_SECONDS = 5


class StockData(NamedTuple):
    close: pd.DataFrame  # daily adjusted closes
    returns: pd.DataFrame  # daily simple returns
    volatility: pd.DataFrame  # daily realized volatility
    market_cap: pd.DataFrame
    close_intraday: yahoo_tools.IntradayPrices


class MarketData(NamedTuple):
    returns: pd.Series
    index: pd.Series


def _save_pickle(obj: Any, path: Path) -> None:
    with open(path, "wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


class IntradayRequest(NamedTuple):
    start: dt.date  # first day downloaded
    end: dt.date  # day after the last day downloaded
    interval: str  # "1m" or "5m"


def _first_day_within(now: dt.datetime, days: int) -> dt.date:
    """First day whose midnight is at most ``days`` days before ``now``."""
    limit = now - dt.timedelta(days=days)
    return limit.date() if limit.time() == dt.time() else limit.date() + dt.timedelta(days=1)


def plan_intraday_requests(first_day: dt.date, now: dt.datetime, end_day: dt.date | None = None
                           ) -> list[IntradayRequest]:
    """Yahoo requests covering whole trading days from ``first_day`` to the day before ``end_day``.

    Every request covers one trading week, Monday to Friday, from midnight to midnight; Yahoo
    reads these dates in each exchange's own time zone, so no request starts or ends inside a
    trading session and requests never overlap. ``end_day`` defaults to today: the current day,
    possibly still trading, is never downloaded, while a download on a weekend gets the whole
    week, whatever the time of day.

    Days fully inside the 1-minute window (with a safety margin) get 1-minute bars, older days
    5-minute bars; a week crossing the window edge is split there. Days older than the 5-minute
    window cannot be downloaded and are skipped.
    """
    end_day = min(end_day or now.date(), now.date())
    one_minute_from = _first_day_within(now, ONE_MINUTE_HISTORY_DAYS - ONE_MINUTE_SAFETY_DAYS)
    five_minute_from = _first_day_within(now, FIVE_MINUTE_HISTORY_DAYS - ONE_MINUTE_SAFETY_DAYS)
    first_day = max(first_day, five_minute_from)

    requests = []
    monday = first_day - dt.timedelta(days=first_day.weekday())
    while monday < end_day:
        start = max(monday, first_day)
        end = min(monday + dt.timedelta(days=5), end_day)  # Saturday, or today
        for part_start, part_end in ((start, min(end, one_minute_from)), (max(start, one_minute_from), end)):
            if part_start < part_end:
                interval = "1m" if part_start >= one_minute_from else "5m"
                requests.append(IntradayRequest(part_start, part_end, interval))
        monday += dt.timedelta(days=7)
    return requests


class YahooDataDownloader:
    def __init__(self, dataset: str, data_dir: Path | None = None):
        self.dataset = dataset
        self.data_dir = data_dir if data_dir is not None else dataset_dir(dataset)

        self.close_intraday_file = self.data_dir / "close_intraday_adj.pkl"
        self.prices_daily_file = self.data_dir / "prices_daily.pkl"
        self.stock_info_file = self.data_dir / "stk_data.pkl"
        self.market_cap_file = self.data_dir / "mktcap.pkl"
        self.download_lock_file = self.data_dir / "download_in_progress.lock"

        self.prices_intraday_prefix = self.data_dir / "prices_intraday_"
        self.stock_info_prefix = self.data_dir / "stk_data_"
        self.returns_volatility_prefix = self.data_dir / "retvol_daily_"
        self.market_data_prefix = self.data_dir / "mkt_data_"

        self.start_date: dt.datetime | None = None
        self.end_date: dt.datetime | None = None

    @staticmethod
    def _dated_file(prefix: Path, date: dt.date | None = None) -> Path:
        date = date if date is not None else dt.date.today()
        return prefix.with_name(f"{prefix.name}{date.strftime(YMD_DATE_FORMAT)}.pkl")

    @staticmethod
    def _delete_stale_files(prefix: Path, keep: Path) -> None:
        for path in prefix.parent.glob(f"{prefix.name}*.pkl"):
            if path.resolve() != keep.resolve():
                path.unlink()

    # ----- Downloading -----

    def download_latest_data(self, last_stored_day: str | dt.date | None = None) -> None:
        """Download new intraday prices and stock info, then rebuild the adjusted price datasets.

        While it runs, a ``download_in_progress.lock`` file in the data folder tells a backup not to start.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.download_lock_file.write_text(f"Download started at {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        try:
            prices = self.download_intraday_prices(last_stored_day)
            if prices is not None:
                tickers = list(prices["Close"].columns)
            else:
                tickers = [to_yahoo_symbol(symbol) for symbol in get_tickers(self.dataset)]
            self.download_stock_info(tickers)
            self.update_daily_prices()

            # force fresh returns/volatility and benchmark data on the next load
            self._dated_file(self.returns_volatility_prefix).unlink(missing_ok=True)
            self._dated_file(self.market_data_prefix).unlink(missing_ok=True)
        finally:
            self.download_lock_file.unlink(missing_ok=True)

    def download_intraday_prices(self,
                                 last_stored_day: str | dt.date | None = None,
                                 end_day: str | dt.date | None = None,
                                 output_file: Path | None = None) -> pd.DataFrame | None:
        """Download the whole trading days after ``last_stored_day``; ``None`` if already up to date.

        See :func:`plan_intraday_requests` for how the period is split into requests.

        :param last_stored_day: last day already downloaded (default: the last day in the intraday dataset)
        :param end_day: day after the last day to download (default and maximum: today)
        :param output_file: where to save the raw download (default: ``prices_intraday_<today>.pkl``)
        """
        now = dt.datetime.today()
        if last_stored_day is None:
            if self.close_intraday_file.is_file():
                last_stored_day = max(pd.read_pickle(self.close_intraday_file))
            else:
                last_stored_day = (now - dt.timedelta(days=DEFAULT_INTRADAY_LOOKBACK_DAYS)).date()
        last_stored_day, end_day = (pd.Timestamp(day).date() if day is not None else None
                                    for day in (last_stored_day, end_day))
        first_day = last_stored_day + dt.timedelta(days=1)

        requests = plan_intraday_requests(first_day, now, end_day)
        oldest_available = _first_day_within(now, FIVE_MINUTE_HISTORY_DAYS - ONE_MINUTE_SAFETY_DAYS)
        if first_day < oldest_available:
            logger.warning("Intraday prices from %s to %s are no longer available on Yahoo Finance.",
                           first_day, oldest_available - dt.timedelta(days=1))
        if not requests:
            logger.info("Intraday prices are up to date.")
            return None

        logger.info("Downloading intraday stock prices from %s to %s...",
                    requests[0].start, requests[-1].end - dt.timedelta(days=1))
        downloads = []
        for request in requests:
            start, end = (dt.datetime.combine(day, dt.time()) for day in (request.start, request.end))
            downloads.append((request, yahoo_tools.download_stock_data(self.dataset, start, end, request.interval)))

        # Yahoo can refuse a request for most tickers without raising
        n_tickers = {request: frame["Close"].shape[1] if not frame.empty else 0 for request, frame in downloads}
        for request, count in n_tickers.items():
            if count < MIN_REQUEST_TICKER_FRACTION * max(n_tickers.values()):
                logger.warning("Only %d tickers have %s prices from %s to %s; those days may be incomplete.",
                               count, request.interval, request.start, request.end - dt.timedelta(days=1))
        frames = [frame for _, frame in downloads if not frame.empty]
        if not frames:
            logger.warning("No intraday prices were downloaded.")
            return None

        prices = pd.concat(frames)
        prices.index = pd.to_datetime(prices.index.to_series(), utc=True)
        # a minute returned by two requests keeps the prices of both, not only the first copy
        prices = prices.groupby(level=0, sort=True).first()

        _save_pickle(prices, output_file or self._dated_file(self.prices_intraday_prefix))
        return prices

    def update_daily_prices(self) -> None:
        """Download daily prices over the intraday history and back-adjust the intraday prices with them."""
        close_by_day = yahoo_tools.merge_stock_prices(self.close_intraday_file, self.prices_intraday_prefix)

        days = sorted(close_by_day)
        self.start_date = dt.datetime.strptime(days[0], YMD_DATE_FORMAT)
        self.end_date = dt.datetime.strptime(days[-1], YMD_DATE_FORMAT) + dt.timedelta(days=1)
        prices_daily = yahoo_tools.download_stock_data(self.dataset, self.start_date, self.end_date, "1d")
        if prices_daily.empty or "Close" not in prices_daily.columns.get_level_values(0):
            raise RuntimeError(f"Yahoo Finance returned no daily prices for {self.dataset}; "
                               f"{self.prices_daily_file.name} and {self.close_intraday_file.name} were kept "
                               "unchanged. Try again later.")

        prices_daily.index = pd.to_datetime(prices_daily.index.to_series(), utc=True)
        prices_daily = self._keep_stored_daily_prices(prices_daily.sort_index()).ffill(limit=3)
        _save_pickle(prices_daily, self.prices_daily_file)

        close_adjusted = yahoo_tools.adjust_stk_prices(close_by_day, prices_daily["Close"])
        _save_pickle(close_adjusted, self.close_intraday_file)

    def _keep_stored_daily_prices(self, prices_daily: pd.DataFrame) -> pd.DataFrame:
        """Add the stored daily prices of current constituents missing from a new download.

        The daily prices are re-downloaded in full each time, so a ticker whose download failed
        would otherwise lose its whole history until the next download.
        """
        if not self.prices_daily_file.is_file():
            return prices_daily
        stored = pd.read_pickle(self.prices_daily_file)
        constituents = {to_yahoo_symbol(symbol) for symbol in get_tickers(self.dataset)}
        downloaded = set(prices_daily.columns.get_level_values(1))
        kept = [ticker for ticker in stored.columns.get_level_values(1).unique()
                if ticker in constituents and ticker not in downloaded]
        if not kept:
            return prices_daily
        logger.warning("No new daily prices for %s; their stored daily prices were kept.", ", ".join(kept))
        stored = stored.loc[:, stored.columns.get_level_values(1).isin(kept)]
        return pd.concat([prices_daily, stored.reindex(prices_daily.index)], axis=1)

    def download_stock_info(self, tickers: Sequence[str]) -> None:
        """Download a ``yf.Ticker.info`` snapshot for each ticker and merge it into the history."""
        logger.info("Downloading stock information for %d tickers...", len(tickers))
        rows = []
        for ticker in tickers:
            for _ in range(STOCK_INFO_DOWNLOAD_ATTEMPTS):
                try:
                    rows.append(pd.Series(yf.Ticker(ticker).info).rename(ticker))
                    time.sleep(0.5)  # throttle requests to Yahoo Finance
                    break
                except Exception as error:  # yfinance raises a variety of network/parsing errors
                    logger.warning("Stock info download for %s failed: %s", ticker, error)
                    time.sleep(STOCK_INFO_RETRY_SECONDS)  # e.g. while the network comes back after sleep
        if not rows:
            logger.warning("No stock information was downloaded; the stock info history was kept unchanged.")
            return
        stock_info = pd.concat(rows, axis=1).transpose()

        today = dt.date.today()
        _save_pickle([stock_info, today], self._dated_file(self.stock_info_prefix, today))

        merged = yahoo_tools.merge_stk_data(self.stock_info_file, self.stock_info_prefix)
        _save_pickle(merged, self.stock_info_file)

    # ----- Loading -----

    def market_cap_history(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Market capitalization of each ticker on each of ``dates``: the last value observed before that day.

        The observations are the ``marketCap`` field of the stock-info snapshots (``stk_data.pkl``) and,
        before the first snapshot, the market caps kept by an older version of the code (``mktcap.pkl``).
        A value is used from the day after its download and carried forward until the ticker's next
        observation. Nothing is filled backwards: before a ticker's first observation it has no market cap.
        """
        rows = {}
        if self.stock_info_file.is_file():
            for day, info in pd.read_pickle(self.stock_info_file).items():
                if "marketCap" in info.columns:
                    caps = info["marketCap"]
                    rows[pd.Timestamp(day)] = caps[~caps.index.duplicated(keep="last")]
        observations = pd.DataFrame(rows).T
        if self.market_cap_file.is_file():
            older = pd.read_pickle(self.market_cap_file)
            older.index = pd.DatetimeIndex(pd.to_datetime(older.index)).tz_localize(None)
            if not observations.empty:
                older = older[older.index < observations.index.min()]
            observations = pd.concat([older, observations])
        if observations.empty:
            return pd.DataFrame(index=dates, dtype=float)

        observations = observations.apply(pd.to_numeric, errors="coerce").sort_index()
        observations.index = observations.index.normalize() + pd.Timedelta(days=1)  # usable from the next day
        observations = observations[~observations.index.duplicated(keep="last")].ffill()
        if dates.tz is not None:
            observations.index = observations.index.tz_localize(dates.tz)
        return observations.reindex(observations.index.union(dates)).ffill().reindex(dates)

    def get_stock_data(self) -> StockData:
        """Load prices and derived daily returns/volatility, recomputing the latter once per day."""
        close_intraday = pd.read_pickle(self.close_intraday_file)
        close = yahoo_tools.correct_data_anomalies(pd.read_pickle(self.prices_daily_file)["Close"])

        cache_file = self._dated_file(self.returns_volatility_prefix)
        if cache_file.is_file():
            logger.info("Loading stock data from %s.", cache_file.name)
            returns, volatility, market_cap = pd.read_pickle(cache_file)
        else:
            logger.info("Computing daily returns and realized volatility...")
            close_intraday = {day: prices for day, prices in close_intraday.items()
                              if prices.size == 0 or prices.notna().to_numpy().mean() >= MIN_VALID_INTRADAY_FRACTION}
            returns, volatility = yahoo_tools.get_returns_volat(close_intraday, close)
            market_cap = self.market_cap_history(returns.index)
            _save_pickle([returns, volatility, market_cap], cache_file)

        self._delete_stale_files(self.returns_volatility_prefix, keep=cache_file)

        if self.start_date is None:
            self.start_date = close.index[0]
        if self.end_date is None:
            self.end_date = close.index[-1] + dt.timedelta(days=1)

        return StockData(close, returns, volatility, market_cap, close_intraday)

    def get_currencies(self) -> pd.Series:
        """Currency each ticker is quoted in (Yahoo's ``currency``, e.g. ``USD``, ``EUR``, ``GBp`` for pence),
        from the most recent stock info snapshot that has one; empty without stock info.
        """
        currencies = pd.Series(dtype=object, name="Currency")
        if not self.stock_info_file.is_file():
            return currencies
        snapshots = pd.read_pickle(self.stock_info_file)
        for day in sorted(snapshots):
            info = snapshots[day]
            if "currency" in info.columns:
                latest = info["currency"].dropna()
                currencies = latest[~latest.index.duplicated(keep="last")].combine_first(currencies)
        return currencies.rename("Currency")

    def get_market_data(self, index: pd.DatetimeIndex) -> MarketData:
        """Benchmark index level and daily returns aligned to ``index``, downloaded once per day.

        A failed download is retried and never cached; a cache file without benchmark data (written
        by an earlier failed download) is ignored and the benchmark is downloaded again.
        """
        cache_file = self._dated_file(self.market_data_prefix)

        market_data = None
        if cache_file.is_file():
            returns, index_level = pd.read_pickle(cache_file)
            if index_level.notna().mean() >= MIN_BENCHMARK_COVERAGE:
                logger.info("Loading market data from %s.", cache_file.name)
                market_data = MarketData(returns, index_level)
            else:
                logger.warning("Ignoring %s: it contains no benchmark data.", cache_file.name)
        if market_data is None:
            market_data = self._download_market_data(index)
            _save_pickle([market_data.returns, market_data.index], cache_file)

        self._delete_stale_files(self.market_data_prefix, keep=cache_file)
        return market_data

    def _download_market_data(self, index: pd.DatetimeIndex) -> MarketData:
        if self.dataset not in BENCHMARK_SYMBOLS:
            raise ValueError(f"No benchmark index defined for {self.dataset!r}.")
        symbol = BENCHMARK_SYMBOLS[self.dataset]
        start_date = index[0] - dt.timedelta(days=3)
        end_date = index[-1] + dt.timedelta(days=1)

        for attempt in range(1, BENCHMARK_DOWNLOAD_ATTEMPTS + 1):
            logger.info("Downloading market data (%s)...", symbol)
            try:
                data = yf.download(symbol, start=start_date, end=end_date, interval="1d",
                                   auto_adjust=False, actions=False, threads=False)
                index_level_raw = yahoo_tools.squeeze_to_series(data["Close"])
            except Exception as error:  # yfinance raises a variety of network/parsing errors
                logger.warning("Download of %s failed: %s", symbol, error)
                index_level_raw = pd.Series(dtype=float)

            if index_level_raw.notna().any():
                index_level = yahoo_tools.reindex_by_date(index_level_raw, index)
                coverage = index_level.notna().mean()
                if coverage >= MIN_BENCHMARK_COVERAGE:
                    returns_raw = index_level_raw.pct_change(fill_method=None)
                    returns = yahoo_tools.reindex_by_date(returns_raw, index).fillna(0)
                    return MarketData(returns, index_level.ffill())
                logger.warning("%s covers only %.0f%% of the trading days.", symbol, 100 * coverage)
            else:
                logger.warning("Yahoo Finance returned no prices for %s.", symbol)

            if attempt < BENCHMARK_DOWNLOAD_ATTEMPTS:
                logger.info("Retrying in %d s (attempt %d of %d).",
                            BENCHMARK_RETRY_SECONDS, attempt + 1, BENCHMARK_DOWNLOAD_ATTEMPTS)
                time.sleep(BENCHMARK_RETRY_SECONDS)

        raise RuntimeError(f"Could not download the benchmark {symbol} from Yahoo Finance after "
                           f"{BENCHMARK_DOWNLOAD_ATTEMPTS} attempts; try again later.")
