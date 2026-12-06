"""Ordinary least-squares regression with classic or HAC (Newey-West) standard errors.

A small replacement for the few ``statsmodels`` features the project uses, matching its results:
``sm.OLS(y, sm.add_constant(x)).fit()`` and ``.fit(cov_type="HAC", cov_kwds={"maxlags": ...})``.
"""
from typing import NamedTuple

import numpy as np
from scipy import stats


class RegressionResult(NamedTuple):
    params: np.ndarray  # intercept first
    std_errors: np.ndarray
    tvalues: np.ndarray
    pvalues: np.ndarray  # two-sided


def newey_west_lags(n_obs: int) -> int:
    """Rule-of-thumb number of lags for HAC standard errors: floor(4 (n/100)^(2/9))."""
    return int(4 * (n_obs / 100) ** (2 / 9))


def ols(y, x, hac_max_lag: int | None = None) -> RegressionResult:
    """Regress ``y`` on an intercept and the columns of ``x``.

    Without ``hac_max_lag``, standard errors assume homoskedastic, uncorrelated errors and p-values use
    the t distribution with n - k degrees of freedom. With ``hac_max_lag``, standard errors are
    heteroskedasticity- and autocorrelation-consistent (Newey-West, Bartlett weights, no small-sample
    correction) and p-values use the normal distribution, as in statsmodels.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    if not (np.isfinite(y).all() and np.isfinite(x).all()):
        raise ValueError("Regression data contain NaN or infinite values.")
    exog = np.column_stack([np.ones(len(y)), x])
    n_obs, n_params = exog.shape
    df_resid = n_obs - n_params
    if df_resid <= 0:
        raise ValueError(f"Not enough observations ({n_obs}) for {n_params} parameters.")

    exog_pinv = np.linalg.pinv(exog)
    params = exog_pinv @ y
    resid = y - exog @ params
    xtx_inv = exog_pinv @ exog_pinv.T

    if hac_max_lag is None:
        cov = xtx_inv * (resid @ resid / df_resid)
    else:
        scores = exog * resid[:, None]
        meat = scores.T @ scores
        for lag in range(1, hac_max_lag + 1):
            weight = 1.0 - lag / (hac_max_lag + 1.0)
            lagged = scores[lag:].T @ scores[:-lag]
            meat += weight * (lagged + lagged.T)
        cov = xtx_inv @ meat @ xtx_inv.T

    std_errors = np.sqrt(np.diag(cov))
    tvalues = params / std_errors
    if hac_max_lag is None:
        pvalues = 2.0 * stats.t.sf(np.abs(tvalues), df_resid)
    else:
        pvalues = 2.0 * stats.norm.sf(np.abs(tvalues))
    return RegressionResult(params, std_errors, tvalues, pvalues)
