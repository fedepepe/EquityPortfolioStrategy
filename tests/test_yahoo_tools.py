import numpy as np
import pandas as pd
import pytest

from equity_strategy.data import yahoo_tools
from equity_strategy.data.universes import to_yahoo_symbol


@pytest.mark.parametrize("symbol, expected", [
    ("NESN.S", "NESN.SW"),
    ("ERIC-B.ST", "ERIC-B.ST"),
    ("ASML.AS", "ASML.AS"),
])
def test_to_yahoo_symbol_only_maps_swiss_suffix(symbol, expected):
    assert to_yahoo_symbol(symbol) == expected


def test_reindex_by_date_series_matches_calendar_days():
    old = pd.Series([1.0, 2.0, 3.0],
                    index=pd.to_datetime(["2021-01-04 16:00", "2021-01-05 16:00", "2021-01-07 16:00"]))
    new_index = pd.DatetimeIndex(pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07"]))

    result = yahoo_tools.reindex_by_date(old, new_index)

    assert result.index.equals(new_index)
    np.testing.assert_array_equal(result.values, [1.0, 2.0, np.nan, 3.0])


def test_reindex_by_date_dataframe_interpolates_and_backfills():
    old = pd.DataFrame({"a": [2.0, 4.0]}, index=pd.to_datetime(["2021-01-05", "2021-01-07"]))
    new_index = pd.date_range("2021-01-04", "2021-01-07", freq="D")

    result = yahoo_tools.reindex_by_date(old, new_index, bfill=True)

    np.testing.assert_allclose(result["a"].values, [2.0, 2.0, 3.0, 4.0])


def test_reindex_by_date_rejects_other_types():
    with pytest.raises(TypeError):
        yahoo_tools.reindex_by_date([1, 2], pd.DatetimeIndex([]))


def test_correct_data_anomalies_fixes_misplaced_decimal_point():
    dates = pd.bdate_range("2021-01-01", periods=40)
    prices = pd.DataFrame({"X.L": np.full(40, 100.0)}, index=dates)
    prices.iloc[30, 0] = 10_000.0  # quoted in pence instead of pounds

    corrected = yahoo_tools.correct_data_anomalies(prices)

    assert corrected.iloc[30, 0] == pytest.approx(100.0)


def test_correct_data_anomalies_terminates_when_jump_cannot_be_corrected():
    dates = pd.bdate_range("2021-01-01", periods=40)
    prices = pd.DataFrame({"X.L": np.full(40, 100.0)}, index=dates)
    prices.iloc[5, 0] = 10_000.0  # too early for a reference price level

    corrected = yahoo_tools.correct_data_anomalies(prices)

    assert corrected.iloc[5, 0] == 10_000.0


def test_realized_volatility_penalizes_missing_observations():
    index = pd.date_range("2021-01-04 09:30", periods=11, freq="min", tz="UTC")
    prices = pd.DataFrame({"full": np.exp(np.linspace(0, 0.01, 11)), "gappy": np.exp(np.linspace(0, 0.01, 11))},
                          index=index)
    prices.iloc[5, 1] = np.nan

    volatility = yahoo_tools.realized_volatility(prices, typical_n_obs=11)

    assert volatility["gappy"] > volatility["full"] > 0


def test_adjust_stk_prices_scales_float16_days_to_daily_close():
    index = pd.date_range("2021-08-11 13:30", periods=4, freq="min", tz="UTC")
    intraday = pd.DataFrame({"A": [10.0, 11.0, np.nan, np.nan], "B": [20.0, 20.0, 20.0, 20.0]},
                            index=index).astype(np.float16)
    close_daily = pd.DataFrame({"A": [5.5], "B": [40.0]}, index=pd.DatetimeIndex(["2021-08-11"], tz="UTC"))

    adjusted = yahoo_tools.adjust_stk_prices({"2021-08-11": intraday}, close_daily)["2021-08-11"]

    assert adjusted["A"].iloc[1] == pytest.approx(5.5)
    assert adjusted["B"].iloc[-1] == pytest.approx(40.0)


@pytest.mark.parametrize("tz", ["Europe/Berlin", "Europe/London", "Europe/Helsinki", "America/New_York", None])
def test_exchange_dates_keeps_the_local_trading_date(tz):
    local_midnights = pd.date_range("2026-10-01", periods=3, freq="D", tz=tz)

    dates = yahoo_tools.exchange_dates(local_midnights)

    assert list(dates) == list(pd.date_range("2026-10-01", periods=3, freq="D", tz="UTC"))


def _daily_history(tz: str, close: list[float]) -> pd.DataFrame:
    # Yahoo daily bars are stamped at local midnight; a summer week, Monday to Friday
    index = pd.date_range("2026-07-06", periods=len(close), freq="B", tz=tz)
    return pd.DataFrame({"Open": close, "Close": close}, index=index)


def test_download_stock_data_puts_every_time_zone_on_one_row_per_trading_day(monkeypatch):
    histories = {"SAP.DE": _daily_history("Europe/Berlin", [100.0, 101, 102, 103, 104]),
                 "AZN.L": _daily_history("Europe/London", [50.0, 51, 52, 53, 54])}
    monkeypatch.setattr(yahoo_tools, "get_tickers", lambda dataset: list(histories))
    monkeypatch.setattr(yahoo_tools.yf, "Ticker", lambda ticker: type(
        "Ticker", (), {"history": lambda self, **kwargs: histories[ticker].copy()})())
    monkeypatch.setattr(yahoo_tools.time, "sleep", lambda seconds: None)

    daily = yahoo_tools.download_stock_data("STOXXE600", None, None, "1d")

    assert list(yahoo_tools.day_labels(daily.index)) == ["2026-07-06", "2026-07-07", "2026-07-08",
                                                          "2026-07-09", "2026-07-10"]
    assert daily["Close"].notna().all().all()
    assert daily.loc["2026-07-10", ("Close", "SAP.DE")].item() == 104.0


def test_download_stock_data_retries_tickers_without_data_once(monkeypatch, caplog):
    history = _daily_history("Europe/Berlin", [100.0, 101])
    answers = {"SAP.DE": [pd.DataFrame(), history], "DEAD.DE": [pd.DataFrame(), pd.DataFrame()],
               "ALV.DE": [history]}
    calls = []

    def fake_history(ticker):
        calls.append(ticker)
        return answers[ticker].pop(0).copy()

    sleeps = []
    monkeypatch.setattr(yahoo_tools, "get_tickers", lambda dataset: list(answers))
    monkeypatch.setattr(yahoo_tools.yf, "Ticker", lambda ticker: type(
        "Ticker", (), {"history": lambda self, **kwargs: fake_history(ticker)})())
    monkeypatch.setattr(yahoo_tools.time, "sleep", sleeps.append)

    daily = yahoo_tools.download_stock_data("STOXXE600", None, None, "1d")

    assert list(daily["Close"].columns) == ["SAP.DE", "ALV.DE"]  # original order
    assert calls == ["SAP.DE", "DEAD.DE", "ALV.DE", "SAP.DE", "DEAD.DE"]
    assert yahoo_tools.DOWNLOAD_RETRY_SECONDS in sleeps
    assert "No 1d data for DEAD.DE" in caplog.text and "No 1d data for SAP.DE" not in caplog.text


def test_adjust_stk_prices_finds_the_daily_close_of_a_summer_friday():
    # intraday bars of Friday 2026-07-10 in Frankfurt (CEST), stored in UTC
    index = pd.date_range("2026-07-10 07:00", periods=3, freq="min", tz="UTC")
    intraday = pd.DataFrame({"SAP.DE": [100.0, 101.0, 102.0]}, index=index)
    daily_close = pd.DataFrame({"SAP.DE": [51.0]},
                               index=yahoo_tools.exchange_dates(pd.DatetimeIndex(["2026-07-10"], tz="Europe/Berlin")))

    adjusted = yahoo_tools.adjust_stk_prices({"2026-07-10": intraday}, daily_close)["2026-07-10"]

    assert adjusted["SAP.DE"].iloc[-1] == pytest.approx(51.0)
