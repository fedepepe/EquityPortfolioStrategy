import datetime as dt
import logging

import pandas as pd
import pytest

from equity_strategy.data import downloader
from equity_strategy.data.downloader import (
    FIVE_MINUTE_HISTORY_DAYS,
    ONE_MINUTE_HISTORY_DAYS,
    ONE_MINUTE_SAFETY_DAYS,
    IntradayRequest,
    YahooDataDownloader,
    plan_intraday_requests,
)

D = dt.date


@pytest.mark.parametrize("now", [dt.datetime(2026, 11, 8, 11, 0), dt.datetime(2026, 11, 8, 23, 30),
                                 dt.datetime(2026, 11, 7, 0, 5)])
def test_weekend_download_gets_the_whole_week_whatever_the_time(now):
    # last stored day: Friday 2026-10-30; download on Saturday or Sunday
    assert plan_intraday_requests(D(2026, 10, 31), now) == [IntradayRequest(D(2026, 11, 2), D(2026, 11, 7), "1m")]


def test_one_request_per_trading_week_from_the_first_missing_day():
    requests = plan_intraday_requests(D(2026, 10, 21), dt.datetime(2026, 11, 8, 11, 0))

    assert requests == [IntradayRequest(D(2026, 10, 21), D(2026, 10, 24), "1m"),  # Wednesday to Friday
                        IntradayRequest(D(2026, 10, 26), D(2026, 10, 31), "1m"),
                        IntradayRequest(D(2026, 11, 2), D(2026, 11, 7), "1m")]


def test_weekday_download_stops_before_the_current_day():
    # Wednesday afternoon: Monday and Tuesday only
    requests = plan_intraday_requests(D(2026, 11, 7), dt.datetime(2026, 11, 11, 15, 0))

    assert requests == [IntradayRequest(D(2026, 11, 9), D(2026, 11, 11), "1m")]


def test_week_crossing_the_one_minute_window_is_split_at_midnight():
    now = dt.datetime(2026, 11, 11, 18, 5)  # 29 days earlier: Tuesday 2026-10-13 18:05

    requests = plan_intraday_requests(D(2026, 10, 12), now)

    assert requests[:2] == [IntradayRequest(D(2026, 10, 12), D(2026, 10, 14), "5m"),
                            IntradayRequest(D(2026, 10, 14), D(2026, 10, 17), "1m")]
    assert {request.interval for request in requests[2:]} == {"1m"}


def test_days_beyond_the_five_minute_window_are_skipped():
    now = dt.datetime(2026, 11, 8, 11, 0)

    requests = plan_intraday_requests(D(2026, 7, 1), now)

    oldest_allowed = now - dt.timedelta(days=FIVE_MINUTE_HISTORY_DAYS - ONE_MINUTE_SAFETY_DAYS)
    assert dt.datetime.combine(requests[0].start, dt.time()) >= oldest_allowed
    assert requests[0].interval == "5m"


def test_nothing_to_download_when_up_to_date():
    # Friday already stored, download on Saturday; and an end day before the first missing day
    assert plan_intraday_requests(D(2026, 11, 7), dt.datetime(2026, 11, 7, 10, 0)) == []
    assert plan_intraday_requests(D(2026, 11, 2), dt.datetime(2026, 11, 8), end_day=D(2026, 11, 2)) == []


def test_requests_cover_whole_weekdays_without_overlap_for_any_download_time():
    first_day = D(2026, 9, 25)
    for now in pd.date_range("2026-10-01", "2026-12-31", freq="7h"):
        now = now.to_pydatetime()
        requests = plan_intraday_requests(first_day, now)
        one_minute_from = now - dt.timedelta(days=ONE_MINUTE_HISTORY_DAYS - ONE_MINUTE_SAFETY_DAYS)

        days = [request.start + dt.timedelta(days=i) for request in requests
                for i in range((request.end - request.start).days)]
        assert days == sorted(set(days)), "requests overlap or are out of order"
        assert all(day.weekday() < 5 for day in days), "a request contains a weekend day"
        assert all(day < now.date() for day in days), "the current day is requested"
        assert all(request.end - request.start <= dt.timedelta(days=5) for request in requests)
        assert all(dt.datetime.combine(request.start, dt.time()) >= one_minute_from
                   for request in requests if request.interval == "1m")
        # every weekday between the first requested day and yesterday is covered
        if days:
            expected = [day.date() for day in pd.bdate_range(days[0], now.date() - dt.timedelta(days=1))]
            assert days == expected


# ----- download_intraday_prices, with a stubbed Yahoo -----

def _close_frame(tickers, minutes):
    columns = pd.MultiIndex.from_tuples(("Close", ticker) for ticker in tickers)
    return pd.DataFrame(1.0, index=pd.DatetimeIndex(minutes, tz="UTC"), columns=columns)


TODAY = dt.date.today()


def test_download_merges_minutes_returned_by_two_requests_and_saves_to_output_file(tmp_path, monkeypatch):
    calls = []

    def fake_download(dataset, start, end, interval):
        calls.append((start, end, interval))
        # both requests return the same minute, each for different tickers (as Yahoo did)
        tickers = ["A.DE", "B.DE"] if len(calls) == 1 else ["C.DE"]
        return _close_frame(tickers, ["2026-01-05 16:16"])

    monkeypatch.setattr(downloader.yahoo_tools, "download_stock_data", fake_download)
    output_file = tmp_path / "prices_intraday_recovery.pkl"
    last_stored = TODAY - dt.timedelta(days=15)

    prices = YahooDataDownloader("STOXXE600", data_dir=tmp_path).download_intraday_prices(
        last_stored, output_file=output_file)

    assert len(calls) >= 2
    assert all(start.time() == dt.time() and end.time() == dt.time() for start, end, _ in calls)
    assert len(prices) == 1 and prices["Close"].notna().all().all()  # one row with all three tickers
    assert output_file.is_file() and not list(tmp_path.glob("prices_intraday_2*.pkl"))


def test_download_reports_requests_refused_for_most_tickers(tmp_path, monkeypatch, caplog):
    tickers = [f"T{i}.DE" for i in range(10)]
    calls = []

    def fake_download(dataset, start, end, interval):
        calls.append(start)
        return _close_frame(tickers[:2] if len(calls) == 1 else tickers, [start + dt.timedelta(hours=10)])

    monkeypatch.setattr(downloader.yahoo_tools, "download_stock_data", fake_download)

    with caplog.at_level(logging.WARNING, logger=downloader.logger.name):
        YahooDataDownloader("STOXXE600", data_dir=tmp_path).download_intraday_prices(
            TODAY - dt.timedelta(days=15), output_file=tmp_path / "out.pkl")

    assert "Only 2 tickers have" in caplog.text


def test_download_skips_when_up_to_date_and_warns_about_days_out_of_reach(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(downloader.yahoo_tools, "download_stock_data",
                        lambda dataset, start, end, interval: _close_frame(["A.DE"], [start]))
    loader = YahooDataDownloader("STOXXE600", data_dir=tmp_path)

    assert loader.download_intraday_prices(TODAY - dt.timedelta(days=1)) is None

    with caplog.at_level(logging.WARNING, logger=downloader.logger.name):
        # a recent start, possibly on a weekend, is not reported
        loader.download_intraday_prices(TODAY - dt.timedelta(days=10), output_file=tmp_path / "out.pkl")
        assert "no longer available" not in caplog.text
        loader.download_intraday_prices(TODAY - dt.timedelta(days=120), output_file=tmp_path / "out.pkl")
    assert "no longer available" in caplog.text


# ----- nothing empty overwrites stored data -----

def test_empty_daily_download_keeps_the_stored_files(tmp_path, monkeypatch):
    loader = YahooDataDownloader("STOXXE600", data_dir=tmp_path)
    stored = {"2026-11-27": _close_frame(["A.DE"], ["2026-11-27 10:00"])["Close"]}
    monkeypatch.setattr(downloader.yahoo_tools, "merge_stock_prices", lambda *args: stored)
    monkeypatch.setattr(downloader.yahoo_tools, "download_stock_data", lambda *args: pd.DataFrame())
    for path in (loader.prices_daily_file, loader.close_intraday_file):
        path.write_bytes(b"stored data")

    with pytest.raises(RuntimeError, match="no daily prices"):
        loader.update_daily_prices()

    assert loader.prices_daily_file.read_bytes() == loader.close_intraday_file.read_bytes() == b"stored data"


def test_daily_prices_of_tickers_that_fail_to_download_are_kept_from_the_stored_file(tmp_path, monkeypatch, caplog):
    loader = YahooDataDownloader("STOXXE600", data_dir=tmp_path)
    days = pd.DatetimeIndex(["2026-11-26", "2026-11-27"], tz="UTC")
    stored = pd.DataFrame(1.0, index=days[:1], columns=pd.MultiIndex.from_product(
        [["Close"], ["A.DE", "B.DE", "OLD.DE"]]))
    stored.to_pickle(loader.prices_daily_file)
    new = pd.DataFrame(2.0, index=days, columns=pd.MultiIndex.from_tuples([("Close", "A.DE")]))
    close_by_day = {"2026-11-27": _close_frame(["A.DE", "B.DE"], ["2026-11-27 10:00"])["Close"]}
    monkeypatch.setattr(downloader.yahoo_tools, "merge_stock_prices", lambda *args: close_by_day)
    monkeypatch.setattr(downloader.yahoo_tools, "download_stock_data", lambda *args: new)
    monkeypatch.setattr(downloader, "get_tickers", lambda dataset: ["A.DE", "B.DE"])  # OLD.DE left the index

    loader.update_daily_prices()

    close = pd.read_pickle(loader.prices_daily_file)["Close"]
    assert sorted(close.columns) == ["A.DE", "B.DE"]
    assert close["A.DE"].tolist() == [2.0, 2.0]
    assert close["B.DE"].tolist() == [1.0, 1.0]  # the stored price, carried forward
    assert "No new daily prices for B.DE" in caplog.text


def test_failed_stock_info_download_saves_no_snapshot(tmp_path, monkeypatch, caplog, no_sleep):
    class Unavailable:
        def __init__(self, ticker):
            pass

        @property
        def info(self):
            raise ConnectionError("Yahoo unavailable")

    monkeypatch.setattr(downloader.yf, "Ticker", Unavailable)
    loader = YahooDataDownloader("STOXXE600", data_dir=tmp_path)

    loader.download_stock_info(["A.DE"])
    loader.download_stock_info([])

    assert not list(tmp_path.glob("stk_data*.pkl"))
    assert "No stock information was downloaded" in caplog.text


def test_market_caps_are_the_last_values_observed_before_each_day(tmp_path):
    loader = YahooDataDownloader("SP500", data_dir=tmp_path)
    # the older file: daily values, the last one overlapping the first stock-info snapshot
    pd.DataFrame({"A": [1.0, 2.0, 99.0]}, index=pd.to_datetime(["2021-03-25", "2021-03-26", "2021-12-09"])
                 ).to_pickle(loader.market_cap_file)
    snapshot = {"2021-12-09": pd.DataFrame({"marketCap": [10.0]}, index=["A"]),
                "2021-12-16": pd.DataFrame({"marketCap": [None, 50.0]}, index=["A", "B"]),  # A missing
                "2021-12-23": pd.DataFrame({"marketCap": [30.0, 60.0]}, index=["A", "B"])}
    pd.to_pickle(snapshot, loader.stock_info_file)
    days = pd.DatetimeIndex(["2021-03-25", "2021-03-26", "2021-03-29", "2021-12-09", "2021-12-10",
                             "2021-12-17", "2021-12-23", "2021-12-24"], tz="UTC")

    caps = loader.market_cap_history(days)

    assert list(caps.index) == list(days)
    assert caps["A"].tolist()[0] != caps["A"].tolist()[0]  # NaN: nothing observed before 2021-03-25
    assert caps["A"].tolist()[1:] == [1.0, 2.0, 2.0, 10.0, 10.0, 10.0, 30.0]
    assert caps["B"].isna().tolist() == [True] * 5 + [False] * 3  # no backfill before its first snapshot
    assert caps["B"].dropna().tolist() == [50.0, 50.0, 60.0]


def test_currencies_come_from_the_latest_stock_info_that_has_them(tmp_path):
    loader = YahooDataDownloader("STOXXE600", data_dir=tmp_path)
    assert loader.get_currencies().empty  # no stock info yet

    snapshots = {
        "2021-06-01": pd.DataFrame({"marketCap": [1.0]}, index=["OLD.L"]),  # before Yahoo had the field
        "2026-11-29": pd.DataFrame({"currency": ["GBp", "EUR", "EUR"]}, index=["A.L", "B.DE", "GONE.PA"]),
        "2026-12-05": pd.DataFrame({"currency": ["GBP", None]}, index=["A.L", "B.DE"]),
    }
    pd.to_pickle(snapshots, loader.stock_info_file)

    currencies = loader.get_currencies()

    assert currencies.to_dict() == {"A.L": "GBP", "B.DE": "EUR", "GONE.PA": "EUR"}


# ----- benchmark (market) data -----

STOCK_DAYS = pd.date_range("2026-10-01", periods=20, freq="B", tz="UTC")


def _yahoo_benchmark(days=STOCK_DAYS, symbol="^SP500TR"):
    # yf.download output: tz-naive dates, (field, symbol) columns
    index = pd.DatetimeIndex(days.date)
    level = pd.Series(range(100, 100 + len(index)), index=index, dtype=float)
    return pd.DataFrame({("Close", symbol): level, ("Open", symbol): level})


def _empty_download(*args, **kwargs):
    return pd.DataFrame()


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(downloader.time, "sleep", sleeps.append)
    return sleeps


def test_failed_benchmark_download_is_retried_then_raises_without_caching(tmp_path, monkeypatch, no_sleep):
    calls = []
    monkeypatch.setattr(downloader.yf, "download", lambda *args, **kwargs: calls.append(1) or pd.DataFrame())
    loader = YahooDataDownloader("SP500", data_dir=tmp_path)

    with pytest.raises(RuntimeError, match=r"Could not download the benchmark \^SP500TR"):
        loader.get_market_data(STOCK_DAYS)

    assert len(calls) == downloader.BENCHMARK_DOWNLOAD_ATTEMPTS
    assert len(no_sleep) == downloader.BENCHMARK_DOWNLOAD_ATTEMPTS - 1
    assert not list(tmp_path.glob("mkt_data_*.pkl"))


@pytest.mark.parametrize("first_answer", [_empty_download, "raise"])
def test_benchmark_download_succeeds_on_retry_and_is_cached(tmp_path, monkeypatch, no_sleep, first_answer):
    answers = iter([first_answer, lambda *args, **kwargs: _yahoo_benchmark()])

    def fake_download(*args, **kwargs):
        answer = next(answers)
        if answer == "raise":
            raise ConnectionError("rate limited")
        return answer(*args, **kwargs)

    monkeypatch.setattr(downloader.yf, "download", fake_download)
    loader = YahooDataDownloader("SP500", data_dir=tmp_path)

    market = loader.get_market_data(STOCK_DAYS)

    assert market.index.notna().all() and list(market.index.index) == list(STOCK_DAYS)
    assert market.returns.iloc[1] == pytest.approx(101 / 100 - 1)
    assert len(list(tmp_path.glob("mkt_data_*.pkl"))) == 1
    # the next call reads the cache
    monkeypatch.setattr(downloader.yf, "download", lambda *args, **kwargs: pytest.fail("unexpected download"))
    assert loader.get_market_data(STOCK_DAYS).index.equals(market.index)


def test_cache_written_by_an_earlier_failed_download_is_ignored(tmp_path, monkeypatch, no_sleep):
    loader = YahooDataDownloader("SP500", data_dir=tmp_path)
    broken = pd.Series(float("nan"), index=STOCK_DAYS)
    downloader._save_pickle([broken.fillna(0), broken], loader._dated_file(loader.market_data_prefix))
    monkeypatch.setattr(downloader.yf, "download", lambda *args, **kwargs: _yahoo_benchmark())

    market = loader.get_market_data(STOCK_DAYS)

    assert market.index.notna().all()
    returns, level = pd.read_pickle(loader._dated_file(loader.market_data_prefix))
    assert level.notna().all()


def test_benchmark_covering_too_few_trading_days_is_rejected(tmp_path, monkeypatch, no_sleep):
    monkeypatch.setattr(downloader.yf, "download", lambda *args, **kwargs: _yahoo_benchmark(STOCK_DAYS[:5]))

    with pytest.raises(RuntimeError):
        YahooDataDownloader("SP500", data_dir=tmp_path).get_market_data(STOCK_DAYS)
