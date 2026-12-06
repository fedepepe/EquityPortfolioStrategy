import numpy as np
import pytest

from equity_strategy.portfolio.regression import newey_west_lags, ols


def _data():
    rng = np.random.default_rng(7)
    n = 250
    x = rng.normal(0, 0.01, (n, 3))
    noise = np.convolve(rng.normal(0, 0.01, n + 2), [1, 0.6, 0.3], "valid")  # autocorrelated
    y = 0.0003 + x @ np.array([1.1, -0.4, 0.2]) + noise
    return x, y


# reference values computed with statsmodels 0.13.5 on the data above:
#   sm.OLS(y, sm.add_constant(x[:, :1])).fit()
#   sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
CLASSIC = {
    "params": [0.0007665253605125188, 1.0587211740885905],
    "std_errors": [0.000784477501007995, 0.07832263127394988],
    "tvalues": [0.9771157994048153, 13.517436236092355],
    "pvalues": [0.3294639933115331, 1.4449126893154294e-31],
}
HAC = {
    "params": [0.0005384849618969387, 1.0571718225115487, -0.42001820650453237, 0.25019632710931305],
    "std_errors": [0.0010693961531115645, 0.06330110868303433, 0.08018992094133766, 0.06363682448870943],
    "tvalues": [0.5035411435978501, 16.700684150811515, -5.237792999095155, 3.9316280961458627],
    "pvalues": [0.6145838609946199, 1.295705595169442e-62, 1.6250818210236953e-07, 8.437251947012007e-05],
}


@pytest.mark.parametrize("columns, hac_max_lag, expected", [(slice(0, 1), None, CLASSIC),
                                                             (slice(0, 3), 4, HAC)])
def test_ols_matches_statsmodels(columns, hac_max_lag, expected):
    x, y = _data()

    result = ols(y, x[:, columns], hac_max_lag=hac_max_lag)

    for field, values in expected.items():
        np.testing.assert_allclose(getattr(result, field), values, rtol=1e-9, err_msg=field)


def test_ols_recovers_an_exact_linear_relation():
    x = np.linspace(-1, 1, 50)

    result = ols(2.0 + 3.0 * x + 1e-9 * np.sin(40 * x), x)

    np.testing.assert_allclose(result.params, [2.0, 3.0], atol=1e-8)


def test_hac_with_zero_lags_is_white_heteroskedasticity_robust():
    x, y = _data()
    exog = np.column_stack([np.ones(len(y)), x])
    xtx_inv = np.linalg.inv(exog.T @ exog)
    resid = y - exog @ (xtx_inv @ exog.T @ y)
    white = xtx_inv @ (exog.T * resid**2) @ exog @ xtx_inv

    result = ols(y, x, hac_max_lag=0)

    np.testing.assert_allclose(result.std_errors, np.sqrt(np.diag(white)), rtol=1e-9)


@pytest.mark.parametrize("y, x", [([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
                                  ([1.0, 2.0], [1.0, 2.0])])
def test_ols_rejects_missing_values_and_too_few_observations(y, x):
    with pytest.raises(ValueError):
        ols(y, x)


def test_newey_west_lags_rule_of_thumb():
    assert newey_west_lags(100) == 4
    assert newey_west_lags(1500) == 7
