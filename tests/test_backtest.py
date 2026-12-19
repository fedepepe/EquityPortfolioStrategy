import math
import pickle
import sys
import types
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import pytest

from equity_strategy import cli
from equity_strategy.backtest import results as results_io
from equity_strategy.backtest.backtest import MARKET, PortfolioBacktest
from equity_strategy.definitions import Algorithms, WeightMethods
from equity_strategy.portfolio import portfolio as portfolio_module
from equity_strategy.portfolio.metrics import MetricResult, PerfMetric
from equity_strategy.selection.stock_picker import StockPicker

WEIGHT_METHODS = [WeightMethods.EQ, WeightMethods.INV_VOL, WeightMethods.METRIC]


def _backtest(frames, tmp_path, **options):
    defaults = dict(n_stocks=5, window_lengths=30, rebalance_intervals=20, algorithms=Algorithms.LOMTM,
                    weight_methods=WEIGHT_METHODS, date_start=frames["prices"].index[100], parallel=False,
                    results_dir=tmp_path, endowment=1e5)
    defaults.update(options)
    return PortfolioBacktest(dataset="TEST", **frames, **defaults)


def test_single_backtest_tracks_every_portfolio(market_frames, tmp_path, monkeypatch):
    monkeypatch.setattr(portfolio_module, "MIN_WEEKLY_RETURNS", 10)  # the synthetic history is short
    backtest = _backtest(market_frames, tmp_path)
    assert not backtest.parametric_sweep

    backtest.backtest()

    assert set(backtest.portfolios) == {*WEIGHT_METHODS, MARKET}
    n_dates = len(market_frames["prices"]) - 100 + 1
    for portfolio in backtest.portfolios.values():
        assert len(portfolio.value_history) == n_dates
        assert math.isfinite(portfolio.metrics[PerfMetric.SHARPE].value)
    # fees make every strategy lose some value on the first rebalancing day
    assert backtest.portfolios[WeightMethods.EQ].value_history.iloc[1] < 1e5


def _report(backtest, tmp_path):
    path = tmp_path / f"_{backtest.results_date}_5_{Algorithms.LOMTM}_{WeightMethods.EQ}_30_20_report.xlsx"
    return pd.read_excel(path, sheet_name=None)


def test_single_backtest_saves_allocation_history_to_excel(market_frames, tmp_path):
    backtest = _backtest(market_frames, tmp_path, weight_methods=[WeightMethods.EQ])

    backtest.backtest()

    saved = _report(backtest, tmp_path)["Allocation"]
    rebalance_dates = backtest.dates[1::20]
    assert saved.columns[0] == "Date"
    assert list(saved["Date"].dt.date) == list(rebalance_dates.date)
    assert set(saved.columns[1:]) <= set(market_frames["prices"].columns)
    weights = saved.drop(columns="Date")
    # equal weights: every row holds n_stocks tickers at 1/5 each, the rest at 0
    assert ((weights == 0.2).sum(axis=1) == 5).all()
    assert weights.sum(axis=1).round(10).eq(1.0).all()


def test_single_backtest_saves_daily_weights_and_cross_sectional_pnl(market_frames, tmp_path):
    backtest = _backtest(market_frames, tmp_path, weight_methods=[WeightMethods.EQ])

    backtest.backtest()

    sheets = _report(backtest, tmp_path)
    assert list(sheets) == ["Allocation", "Weights", "PnL", "Cumulative PnL"]
    values = backtest.portfolios[WeightMethods.EQ].value_history
    for name in ("Weights", "PnL", "Cumulative PnL"):
        assert list(sheets[name]["Date"].dt.date) == list(backtest.dates.date)
    tickers = set(market_frames["prices"].columns)

    weights = sheets["Weights"].set_index("Date")
    assert weights.columns[-1] == "cash" and set(weights.columns[:-1]) <= tickers
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert ((weights.drop(columns="cash") > 0).sum(axis=1).iloc[1:] == 5).all()  # 5 stocks held every day

    pnl = sheets["PnL"].set_index("Date")
    assert list(pnl.columns[-2:]) == ["Fees", "Total"] and set(pnl.columns[:-2]) <= tickers
    np.testing.assert_allclose(pnl["Total"].iloc[1:], values.diff().iloc[1:], atol=1e-6)
    np.testing.assert_allclose(pnl.drop(columns="Total").sum(axis=1), pnl["Total"], atol=1e-6)
    assert (pnl["Fees"] <= 0).all() and (pnl["Fees"] < 0).sum() >= len(backtest.dates[1::20])

    cumulative = sheets["Cumulative PnL"].set_index("Date")
    np.testing.assert_allclose(cumulative, pnl.cumsum(), atol=1e-6)
    assert cumulative["Total"].iloc[-1] == pytest.approx(values.iloc[-1] - 1e5)


def test_trades_of_the_last_rebalancing_lead_to_its_target_stocks(market_frames, tmp_path, capsys):
    tickers = market_frames["prices"].columns
    currencies = pd.Series(["EUR" if i % 2 else "GBp" for i in range(len(tickers))], index=tickers)
    backtest = _backtest(market_frames, tmp_path, weight_methods=[WeightMethods.EQ],
                         currencies=currencies.iloc[1:])  # the first ticker's currency is unknown

    backtest.backtest()

    portfolio = backtest.portfolios[WeightMethods.EQ]
    last_date = backtest.dates[1::20][-1]
    assert backtest.last_rebalancing_date == last_date
    trades = backtest.last_rebalancing_trades(WeightMethods.EQ)
    assert not trades.empty and set(trades["Operation"]) <= {"buy", "sell"}
    assert list(trades.columns) == ["Ticker", "Operation", "Quantity", "Currency", "Price", "Value", "Fees"]
    expected = [currencies[t] if t != tickers[0] else "" for t in trades["Ticker"]]
    assert trades["Currency"].tolist() == expected
    np.testing.assert_allclose(trades["Value"], trades["Quantity"] * trades["Price"])
    np.testing.assert_allclose(trades["Price"], backtest.prices.loc[last_date, trades["Ticker"]])
    # replaying all trades up to that date gives the holdings: the stocks targeted at the last rebalancing
    history = portfolio.trades_history
    signed = history["Quantity"].where(history["Operation"] == "buy", -history["Quantity"])
    held = signed.groupby(history["Ticker"]).sum()
    targeted = backtest.allocation_history(WeightMethods.EQ).iloc[-1]
    assert set(held[held > 0].index) == set(targeted[targeted > 0].index)

    cli._print_last_trades(backtest)
    printed = capsys.readouterr().out
    assert f"Trades at the last rebalancing ({last_date:%Y-%m-%d}), {WeightMethods.EQ}:" in printed
    assert all(ticker in printed for ticker in trades["Ticker"])


def test_allocate_returns_one_target_per_weight_method(market_frames, tmp_path):
    backtest = _backtest(market_frames, tmp_path)

    targets = backtest.allocate()

    assert set(targets) == set(WEIGHT_METHODS)
    for allocation in targets.values():
        assert {"Weight", "Quantity", "Price"} <= set(allocation.columns)


def test_runs_differing_in_stocks_and_rebalancing_share_the_stock_ranking(market_frames, tmp_path, monkeypatch):
    calls = []
    original_ranking = StockPicker.ranking

    def counted_ranking(self, *args, **kwargs):
        calls.append(self.returns.index[-1])
        return original_ranking(self, *args, **kwargs)

    monkeypatch.setattr(StockPicker, "ranking", counted_ranking)
    options = dict(algorithms=Algorithms.LOLIN, weight_methods=[WeightMethods.EQ])
    runs = [(3, 10), (5, 20)]

    shared = _backtest(market_frames, tmp_path, **options)
    values = {}
    for n_stocks, rebalance in runs:
        shared.set_run(n_stocks, 30, Algorithms.LOLIN, rebalance)
        shared.run_single()
        values[n_stocks, rebalance] = shared.portfolios[WeightMethods.EQ].value_history

    # the 20-day rebalancing dates are a subset of the 10-day ones: one ranking per 10-day date
    assert len(calls) == len(shared.dates[1::10]) == len(set(calls))
    for n_stocks, rebalance in runs:
        fresh = _backtest(market_frames, tmp_path, **options)
        fresh.set_run(n_stocks, 30, Algorithms.LOLIN, rebalance)
        fresh.run_single()
        pd.testing.assert_series_equal(fresh.portfolios[WeightMethods.EQ].value_history, values[n_stocks, rebalance])


def test_grid_sweep_saves_results_that_can_be_reloaded(market_frames, tmp_path):
    backtest = _backtest(market_frames, tmp_path, window_lengths=[20, 30], rebalance_intervals=[10, 20])
    assert backtest.parametric_sweep

    backtest.backtest()

    reloaded = results_io.load_results(backtest.results_pickle_path)
    grids = results_io.results_grid(reloaded, PerfMetric.SHARPE)
    grid = grids[(5, Algorithms.LOMTM, WeightMethods.EQ)]
    assert grid.shape == (2, 2)
    assert list(grid.index) == [10, 20] and list(grid.columns) == [20, 30]
    assert (tmp_path / f"sw_{backtest.results_date}_5_{Algorithms.LOMTM}_{WeightMethods.EQ}.txt").is_file()


def test_multi_start_backtest_writes_alpha_files(market_frames, tmp_path):
    backtest = _backtest(market_frames, tmp_path, date_start=None, weight_methods=[WeightMethods.EQ])

    backtest.backtest_multi_start()

    ic_file = tmp_path / f"_{backtest.results_date}_5_{Algorithms.LOMTM}_{WeightMethods.EQ}_ic.txt"
    assert len(ic_file.read_text().splitlines()) == 1


def test_results_pickled_before_restructuring_can_be_loaded(tmp_path, monkeypatch):
    legacy_module = types.ModuleType("portfolio_metrics")
    legacy_enum = Enum("EnumPerfMetrics", [metric.name for metric in PerfMetric], module="portfolio_metrics")

    @dataclass
    class LegacyMetric:
        label: str
        value: float = None
        format: str = ".2f"
        rev_color_scale: bool = False

    LegacyMetric.__module__, LegacyMetric.__qualname__ = "portfolio_metrics", "PerfMetric"
    legacy_module.EnumPerfMetrics, legacy_module.PerfMetric = legacy_enum, LegacyMetric
    monkeypatch.setitem(sys.modules, "portfolio_metrics", legacy_module)

    path = tmp_path / "sw_2022-01-01.pkl"
    legacy_results = {(10, 50, 20, "sev", "equal"): {legacy_enum.SHARPE: LegacyMetric(label="sharpe", value=1.5)}}
    path.write_bytes(pickle.dumps(legacy_results))
    monkeypatch.delitem(sys.modules, "portfolio_metrics")

    loaded = results_io.load_results(path)

    metric = loaded[(10, 50, 20, "sev", "equal")][PerfMetric.SHARPE]
    assert isinstance(metric, MetricResult)
    assert metric.value == 1.5


def test_latest_results_file_requires_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        results_io.latest_results_file(tmp_path)


def test_results_grid_ignores_unrelated_runs():
    results = {(5, 30, 20, "lomtm", "equal"): {PerfMetric.SHARPE: MetricResult("sharpe", 1.0)},
               (5, 30, 20, "lomtm", "mkt"): {PerfMetric.SHARPE: MetricResult("sharpe", 0.5)}}
    grids = results_io.results_grid(results, PerfMetric.SHARPE)
    assert grids[(5, "lomtm", "mkt")].equals(pd.DataFrame({30: [0.5]}, index=[20]))
