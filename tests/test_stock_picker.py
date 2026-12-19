import pandas as pd
import pytest

from equity_strategy.definitions import Algorithms, WeightMethods
from equity_strategy.portfolio.portfolio import Portfolio
from equity_strategy.selection.stock_picker import MIN_DEPENDENCE_SCORE, StockPicker


def _picker(frames, algorithm, n_stocks=5, window=60):
    def window_of(frame):
        return frame.tail(window)

    return StockPicker(n_stocks=n_stocks, algorithm=algorithm,
                       returns=window_of(frames["returns"]),
                       volatility=window_of(frames["volatility"]),
                       sharpe=window_of(frames["returns"] / frames["volatility"]),
                       market_cap=window_of(frames["market_cap"]))


def test_long_only_momentum_selects_highest_mean_returns(market_frames):
    selection = _picker(market_frames, Algorithms.LOMTM).pick_stocks(parallel=False)

    expected = market_frames["returns"].tail(60).mean().nlargest(5).index
    assert set(selection.index) == set(expected)
    assert list(selection.columns) == ["Metric", "Pos"]
    assert (selection["Pos"] == 1).all()


def test_long_only_momentum_supports_metric_weighting(market_frames):
    selection = _picker(market_frames, Algorithms.LORMMTM).pick_stocks(parallel=False)
    selection["Price"] = 10.0

    allocation = Portfolio().compute_weights(selection, WeightMethods.METRIC, None, 1.0,
                                             returns=market_frames["returns"],
                                             volatility=market_frames["volatility"])

    pd.testing.assert_series_equal(allocation["Weight"], selection["Metric"], check_names=False)


def test_long_only_dependence_selection_applies_threshold(market_frames):
    selection = _picker(market_frames, Algorithms.LOLIN).pick_stocks(parallel=False)

    assert len(selection) <= 5
    assert (selection["Metric"] > MIN_DEPENDENCE_SCORE).all()
    assert (selection["Pos"] == 1).all()


@pytest.mark.parametrize("algorithm", [Algorithms.MTM, Algorithms.RMLIN])
def test_long_short_selection_assigns_positions(market_frames, algorithm):
    selection = _picker(market_frames, algorithm, n_stocks=15).pick_stocks(parallel=False)

    assert len(selection) == 15
    assert set(selection["Pos"].dropna()) <= {1, -1}
    assert (selection["Pos"] == -1).any()


def _high_sharpe_index_reference(picker, risk_managed):
    """Day-by-day implementation of the high-Sharpe index, as originally written."""
    index_values = []
    for date, sharpe_row in picker.sharpe.iterrows():
        n_top = round(picker.benchmark_fraction * sharpe_row.size)
        top_sharpe = sharpe_row.sort_values(ascending=False, kind="stable").head(n_top).fillna(0)
        caps = picker.market_cap.loc[date].reindex(top_sharpe.index).fillna(0)
        values = top_sharpe if risk_managed else picker.returns.loc[date, top_sharpe.index]
        index_values.append((values * caps).sum(skipna=False) / caps.sum())
    return pd.Series(index_values, index=picker.sharpe.index, dtype=float)


@pytest.mark.parametrize("risk_managed", [False, True])
def test_high_sharpe_index_matches_the_day_by_day_reference(market_frames, risk_managed):
    picker = _picker(market_frames, Algorithms.LOLIN)
    picker.sharpe = picker.sharpe.copy()
    picker.sharpe.iloc[3, :40] = float("nan")  # missing Sharpe ratios on one day
    picker.market_cap = picker.market_cap.copy()
    picker.market_cap.iloc[:, 0] = float("nan")  # a stock without market cap

    pd.testing.assert_series_equal(picker._high_sharpe_index(risk_managed),
                                   _high_sharpe_index_reference(picker, risk_managed))


def test_unknown_algorithm_raises(market_frames):
    with pytest.raises(ValueError):
        _picker(market_frames, "unknown").pick_stocks(parallel=False)
