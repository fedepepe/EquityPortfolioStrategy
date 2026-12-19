import numpy as np
import pandas as pd
import pytest

from equity_strategy.definitions import WeightMethods
from equity_strategy.portfolio.metrics import PerfMetric
from equity_strategy.portfolio.portfolio import CASH, Portfolio, weekly_volatility


def _target(quantities):
    return pd.DataFrame({"Quantity": quantities})


def test_rebalance_charges_fixed_and_proportional_fees():
    portfolio = Portfolio(endowment=10_000)

    portfolio.rebalance(_target({"A": 10.7}), {"A": 100.0}, fee_fixed=1.0, fee_proportional=0.001)

    assert portfolio.holdings["A"] == 10
    assert portfolio.holdings[CASH] == pytest.approx(10_000 - 1_000 - 1.0 - 1.0)
    assert portfolio.total_value == pytest.approx(10_000 - 2.0)
    assert portfolio.traded_value == pytest.approx(1_000)


def test_rebalance_skips_trades_of_zero_shares():
    portfolio = Portfolio(endowment=10_000)
    portfolio.rebalance(_target({"A": 10}), {"A": 100.0}, fee_fixed=1.0, fee_proportional=0.0)
    cash_before = portfolio.holdings[CASH]

    portfolio.rebalance(_target({"A": 10}), {"A": 100.0}, fee_fixed=1.0, fee_proportional=0.0)

    assert portfolio.holdings[CASH] == cash_before


def test_rebalance_closes_positions_outside_target_and_skips_unpriced_stocks():
    portfolio = Portfolio(endowment=10_000)
    portfolio.rebalance(_target({"A": 10, "B": 5}), {"A": 100.0, "B": 50.0}, 0.0, 0.0)

    portfolio.rebalance(_target({"C": 1}), {"A": 110.0, "B": np.nan, "C": 20.0}, 0.0, 0.0)

    assert "A" not in portfolio.holdings
    assert portfolio.holdings["B"] == 5  # no price, position kept
    assert portfolio.holdings["C"] == 1


def test_update_value_and_history():
    portfolio = Portfolio(endowment=1_000)
    portfolio.rebalance(_target({"A": 5}), {"A": 100.0}, 0.0, 0.0)
    date = pd.Timestamp("2021-01-04")

    portfolio.update_value({"A": 120.0})
    portfolio.record(date, save_positions=True)

    assert portfolio.total_value == pytest.approx(500 + 5 * 120)
    assert portfolio.value_history[date] == pytest.approx(1_100)
    assert portfolio.holdings_history.loc[date, "A"] == 5


def test_pnl_per_stock_and_fees_add_up_to_the_value_change():
    portfolio = Portfolio(endowment=1_000)
    dates = pd.date_range("2021-01-04", periods=4)
    portfolio.record(dates[0])
    days = [({"A": 100.0, "B": 50.0}, {"A": 5}),          # buy 5 A (fee 1)
            ({"A": 110.0, "B": 50.0}, {"A": 2, "B": 4}),  # A gains 50; sell 3 A, buy 4 B (fees 2)
            ({"A": 120.0, "B": 45.0}, None)]              # A gains 20, B loses 20
    for date, (prices, target) in zip(dates[1:], days, strict=True):
        portfolio.update_value(prices)
        if target is not None:
            portfolio.rebalance(_target(target), prices, fee_fixed=1.0, fee_proportional=0.0)
        portfolio.record(date)

    pnl = portfolio.pnl_history
    assert pnl.loc[dates[2]].to_dict() == {"A": 50.0, "B": 0.0}
    assert pnl.loc[dates[3]].to_dict() == {"A": 20.0, "B": -20.0}
    assert portfolio.fees_history.tolist() == [0.0, 1.0, 2.0, 0.0]
    value_change = portfolio.value_history.diff().iloc[1:]
    np.testing.assert_allclose((pnl.sum(axis=1) - portfolio.fees_history).iloc[1:], value_change)

    weights = portfolio.weights_history.loc[dates[3]]
    assert weights.to_dict() == pytest.approx({"A": 240 / 1_047, "B": 180 / 1_047, CASH: 627 / 1_047})
    assert portfolio.holdings_history.empty  # share counts only with save_positions

    trades = portfolio.trades_history
    assert trades[["Date", "Ticker", "Operation", "Quantity", "Price"]].values.tolist() == [
        [dates[1], "A", "buy", 5, 100.0], [dates[2], "A", "sell", 3, 110.0], [dates[2], "B", "buy", 4, 50.0]]
    assert trades["Value"].tolist() == [500.0, 330.0, 200.0] and trades["Fees"].tolist() == [1.0, 1.0, 1.0]


def _selection():
    return pd.DataFrame({"Metric": [0.5, 0.3], "Pos": [1, 1], "Price": [10.0, 20.0]}, index=["A", "B"])


@pytest.mark.parametrize("method", [WeightMethods.EQ, WeightMethods.MKTCAP, WeightMethods.INV_VOL,
                                    WeightMethods.ERC])
def test_compute_weights_are_fully_invested(method):
    days = pd.bdate_range("2019-01-01", "2021-12-31", tz="UTC")
    returns = pd.DataFrame(np.random.default_rng(2).normal(0, [0.01, 0.02], (len(days), 2)), index=days,
                           columns=["A", "B"])
    volatility = pd.DataFrame({"A": [0.01, 0.01], "B": [0.02, 0.02]})
    allocation = Portfolio(endowment=1_000).compute_weights(
        _selection(), method, risk_aversion=None, max_leverage=1.0,
        market_cap=pd.Series({"A": 3e9, "B": 1e9}), returns=returns, volatility=volatility)

    assert allocation["Weight"].sum() == pytest.approx(1.0)
    np.testing.assert_allclose(allocation["Quantity"], 1_000 * allocation["Weight"] / allocation["Price"])


def _wednesday_returns(start, end, size):
    """Daily returns that are zero except on Wednesdays, alternately +size and -size."""
    days = pd.bdate_range(start, end, tz="UTC")
    wednesdays = days.weekday == 2
    returns = pd.Series(0.0, index=days)
    returns[wednesdays] = size * np.where(np.arange(wednesdays.sum()) % 2 == 0, 1, -1)
    return returns


def test_weekly_volatility_uses_whole_wednesday_weeks_of_the_last_three_years():
    a = _wednesday_returns("2019-01-01", "2023-06-30", 0.01)  # ends on a Friday
    a[a.index < pd.Timestamp("2020-06-01", tz="UTC")] = 0.5  # older than three years: ignored
    a[a.index > pd.Timestamp("2023-06-28", tz="UTC")] = 0.5  # after the last Wednesday: ignored
    returns = pd.DataFrame({"A": a, "B": 2 * a})
    returns["NEW"] = np.where(returns.index > pd.Timestamp("2021-06-01", tz="UTC"), a, np.nan)  # < 120 weeks

    volatility = weekly_volatility(returns)

    n_weeks = 52 * 3
    expected = 0.01 * np.sqrt(n_weeks / (n_weeks - 1))  # +-1% alternating, sample standard deviation
    assert volatility["A"] == pytest.approx(expected)
    assert volatility["B"] == pytest.approx(2 * expected)
    assert np.isnan(volatility["NEW"])


def test_inverse_volatility_weights_are_inversely_proportional_to_weekly_volatility():
    a = _wednesday_returns("2020-01-01", "2023-06-30", 0.01)
    allocation = Portfolio().compute_weights(_selection(), WeightMethods.INV_VOL, None, 1.0,
                                             returns=pd.DataFrame({"A": a, "B": 2 * a}),
                                             volatility=pd.DataFrame())
    assert allocation.loc["A", "Weight"] == pytest.approx(2 * allocation.loc["B", "Weight"])


@pytest.mark.parametrize("positions", [[1, 1, 1, 1], [1, -1, 1, 1]])
def test_erc_weights_equalize_risk_contributions(positions):
    rng = np.random.default_rng(0)
    tickers = ["A", "B", "C", "D"]
    returns = pd.DataFrame(rng.multivariate_normal(np.zeros(4), [[1, .6, .3, 0], [.6, 1, .2, .1],
                                                               [.3, .2, 1, .4], [0, .1, .4, 1]], 500),
                           columns=tickers)
    volatility = pd.Series([0.01, 0.02, 0.015, 0.03], index=tickers)
    selection = pd.DataFrame({"Metric": 1.0, "Pos": positions, "Price": 10.0}, index=tickers)

    weights = Portfolio().compute_weights(selection, WeightMethods.ERC, None, 1.0, returns=returns,
                                          volatility=pd.DataFrame([volatility]))["Weight"]

    assert abs(weights).sum() == pytest.approx(1.0)
    assert (np.sign(weights) == positions).all()
    cov_matrix = np.outer(volatility, volatility) * returns.corr().values
    contributions = weights * (cov_matrix @ weights)
    np.testing.assert_allclose(contributions / contributions.sum(), 0.25, atol=1e-6)


def test_erc_weights_of_uncorrelated_stocks_are_inverse_volatility():
    rng = np.random.default_rng(1)
    returns = pd.DataFrame(rng.standard_normal((20_000, 3)), columns=["A", "B", "C"])
    volatility = pd.DataFrame({"A": [0.01], "B": [0.02], "C": [0.04]})

    erc = Portfolio().compute_weights(_selection3(), WeightMethods.ERC, None, 1.0, returns=returns,
                                      volatility=volatility)["Weight"]

    np.testing.assert_allclose(erc, [4 / 7, 2 / 7, 1 / 7], atol=0.01)  # sample correlations are close to zero


def test_erc_weights_of_an_empty_selection_are_empty():
    selection = _selection3().iloc[:0]
    allocation = Portfolio().compute_weights(selection, WeightMethods.ERC, None, 1.0,
                                             returns=pd.DataFrame(), volatility=pd.DataFrame())
    assert allocation.empty


def _selection3():
    return pd.DataFrame({"Metric": 1.0, "Pos": 1, "Price": 10.0}, index=["A", "B", "C"])


def test_compute_weights_rejects_unknown_method():
    with pytest.raises(ValueError):
        Portfolio().compute_weights(_selection(), "unknown", None, 1.0)


def test_analyze_computes_scalar_metrics(market_frames):
    values = market_frames["benchmark_index"] * 1_000
    portfolio = Portfolio.from_value_history(values)

    portfolio.analyze(market_returns=market_frames["benchmark_index"].pct_change())

    scalars = portfolio.scalar_metrics()
    assert PerfMetric.SHARPE in scalars
    assert scalars[PerfMetric.BETA].value == pytest.approx(1.0)
    assert scalars[PerfMetric.TURNOVER].value == 0
