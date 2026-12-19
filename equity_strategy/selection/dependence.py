"""Dependence measures between a stock's features and a benchmark series.

The SEV (share of explained variance) of Y given X is ``Var(E[Y | X]) / Var(Y)``, where the
conditional expectation is estimated with a Gaussian-kernel Nadaraya-Watson regression.
Unlike linear correlation, it captures non-linear dependence.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from pandarallel import pandarallel
from scipy import stats

from equity_strategy.definitions import CorrelationMethods

KERNEL_SUPPORT_CUT = 3.0  # the density support extends this many bandwidths beyond the data range
MAD_TO_STD = 0.6745  # median absolute deviation of a standard normal variable
SCOTT_FACTOR = 1.059
CV_BANDWIDTH_POINTS = 21
CV_BANDWIDTH_RANGE = 10.0  # candidates span [bw_ref / range, bw_ref * range]
# points of the grid on which densities and the SEV integral are evaluated (odd, for Simpson's rule): a fixed size
# keeps the cost linear in the number of observations
GRID_POINTS = 257
SEV_CHUNK_COLUMNS = 4  # columns scored together: a small (columns x grid x observations) kernel array stays in cache

_pandarallel_initialized = False


def gaussian_kernel(u: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * u ** 2) / np.sqrt(2 * np.pi)


def _kernel_matrix(points: np.ndarray, samples: np.ndarray, bandwidth: float) -> np.ndarray:
    """Scaled kernel K((point - sample) / bw) / bw for every (point, sample) pair."""
    return gaussian_kernel((points[:, None] - samples[None, :]) / bandwidth) / bandwidth


def kernel_density(samples: np.ndarray, points: np.ndarray, bandwidth: float) -> np.ndarray:
    """Kernel density estimate of ``samples`` evaluated at ``points``."""
    return _kernel_matrix(points, samples, bandwidth).mean(axis=1)


def kernel_density_support(samples: np.ndarray, bandwidth: float) -> tuple[np.ndarray, float]:
    """Evaluation grid of ``GRID_POINTS`` points covering the data plus a margin, and its step."""
    lower = np.min(samples) - KERNEL_SUPPORT_CUT * bandwidth
    upper = np.max(samples) + KERNEL_SUPPORT_CUT * bandwidth
    grid, step = np.linspace(lower, upper, GRID_POINTS, retstep=True)
    return grid, step


def nadaraya_watson(x: np.ndarray, y: np.ndarray, points: np.ndarray,
                    bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Kernel regression E[Y | X = point] and the density of X at each point."""
    kernel = _kernel_matrix(points, x, bandwidth)
    density = kernel.mean(axis=1)
    weighted_y = (kernel * y).mean(axis=1)
    density[density == 0] = sys.float_info.min
    return weighted_y / density, density


def scott_bandwidths(samples: np.ndarray) -> np.ndarray:
    """Scott's rule of thumb with a robust (MAD-based) scale estimate for every column of ``samples``.

    The range replaces a zero MAD; the bandwidth is NaN where the scale is undefined.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sigma = np.nanmedian(np.abs(samples - np.nanmedian(samples, axis=0)), axis=0) / MAD_TO_STD
        sigma = np.where(sigma > 0, sigma, np.ptp(samples, axis=0))
    return np.where(sigma > 0, SCOTT_FACTOR * sigma * len(samples) ** (-0.2), np.nan)


def scott_bandwidth(samples: np.ndarray) -> float:
    """Scott's bandwidth of one sample (see :func:`scott_bandwidths`)."""
    return float(scott_bandwidths(np.asarray(samples, dtype=float)[:, None])[0])


def cross_validated_bandwidth(samples: np.ndarray, bandwidth_ref: float,
                              n_candidates: int = CV_BANDWIDTH_POINTS) -> float:
    """Bandwidth minimizing the leave-one-out cross-validation risk of the density estimate."""
    candidates = np.logspace(np.log10(bandwidth_ref / CV_BANDWIDTH_RANGE),
                             np.log10(bandwidth_ref * CV_BANDWIDTH_RANGE), n_candidates)
    n_obs = len(samples)

    risks = np.empty(n_candidates)
    for i, bandwidth in enumerate(candidates):
        grid, step = kernel_density_support(samples, bandwidth)
        squared_density_integral = np.sum(kernel_density(samples, grid, bandwidth) ** 2) * step

        # density at each sample estimated without that sample
        pairwise = _kernel_matrix(samples, samples, bandwidth)
        leave_one_out = (pairwise.sum(axis=1) - gaussian_kernel(0.0) / bandwidth) / (n_obs - 1)

        risks[i] = squared_density_integral - 2.0 / n_obs * leave_one_out.sum()

    return candidates[np.argmin(risks)]


def dependence_score(x: np.ndarray, y: np.ndarray,
                     method: CorrelationMethods = CorrelationMethods.SEV,
                     cv_bandwidth: bool = False) -> float:
    """Dependence of ``y`` on ``x``: linear/Spearman correlation or the SEV measure."""
    if method == CorrelationMethods.LINEAR:
        return np.corrcoef(x, y)[0, 1]
    if method == CorrelationMethods.SPEARMAN:
        return stats.spearmanr(x, y).correlation
    if method != CorrelationMethods.SEV:
        raise ValueError(f"Correlation method not implemented: {method}")

    x = np.asarray(x, dtype=float)
    return float(sev_scores(x[:, None], y, cv_bandwidth=cv_bandwidth)[0])


def sev_scores(features: np.ndarray, target: np.ndarray, cv_bandwidth: bool = False) -> np.ndarray:
    """SEV score of ``target`` on every column of ``features`` (observations x columns), all columns at once.

    The score is NaN for columns with missing values or no spread, and for every column if ``target`` has
    missing values.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    n_obs, n_columns = x.shape
    scores = np.full(n_columns, np.nan)
    if n_obs < 2 or np.isnan(y).any():
        return scores

    bandwidths = scott_bandwidths(x)
    valid = np.isfinite(bandwidths) & ~np.isnan(x).any(axis=0)
    if cv_bandwidth:
        for column in np.flatnonzero(valid):
            bandwidths[column] = cross_validated_bandwidth(x[:, column], bandwidths[column])

    unit_grid = np.linspace(0.0, 1.0, GRID_POINTS)
    simpson_weights = np.ones(GRID_POINTS)
    simpson_weights[1:-1:2], simpson_weights[2:-1:2] = 4.0, 2.0
    simpson_weights /= 3.0
    y_mean, y_variance = y.mean(), y.var(ddof=1)
    valid_columns = np.flatnonzero(valid)
    for start in range(0, len(valid_columns), SEV_CHUNK_COLUMNS):
        columns = valid_columns[start:start + SEV_CHUNK_COLUMNS]
        samples = x[:, columns].T  # (columns, observations)
        bandwidth = bandwidths[columns][:, None]
        lower = samples.min(axis=1, keepdims=True) - KERNEL_SUPPORT_CUT * bandwidth
        upper = samples.max(axis=1, keepdims=True) + KERNEL_SUPPORT_CUT * bandwidth
        grid = lower + (upper - lower) * unit_grid  # (columns, grid points)
        step = (upper - lower)[:, 0] / (GRID_POINTS - 1)

        # Nadaraya-Watson regression on the grid; the kernel's normalization cancels in the conditional mean
        u = (grid[:, :, None] - samples[:, None, :]) / bandwidth[:, :, None]
        kernel = np.exp(-0.5 * u * u)  # (columns, grid points, observations)
        mass = kernel.sum(axis=2)
        conditional_mean = np.divide(kernel @ y, mass, out=np.zeros_like(mass), where=mass > 0)
        density = mass / (n_obs * bandwidth * np.sqrt(2 * np.pi))

        # Simpson's rule: the integrand is not negligible at the ends of the support (KERNEL_SUPPORT_CUT
        # bandwidths beyond the data), so a plain sum would converge only linearly in the grid step
        explained_second_moment = (conditional_mean ** 2 * density) @ simpson_weights * step
        scores[columns] = (explained_second_moment - y_mean ** 2) / y_variance
    return scores


def linear_correlations(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson correlation of ``target`` with every column of ``features``; NaN for columns with missing values."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    x_centered = x - x.mean(axis=0)
    y_centered = y - y.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = y_centered @ x_centered / np.sqrt((x_centered ** 2).sum(axis=0) * (y_centered ** 2).sum())
    return np.clip(correlations, -1.0, 1.0)


def _column_dependence_score(column: pd.Series, target: pd.Series,
                             method: CorrelationMethods, cv_bandwidth: bool) -> float:
    with warnings.catch_warnings():
        # NaNs in the input make the variance undefined; the score is then NaN and discarded
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        return dependence_score(column.values, target.values, method, cv_bandwidth)


def dependence_scores(features: pd.DataFrame, target: pd.Series,
                      method: CorrelationMethods = CorrelationMethods.SEV,
                      cv_bandwidth: bool = False, parallel: bool = False) -> pd.Series:
    """Dependence score of ``target`` on each column of ``features``.

    SEV and linear scores are computed for all columns at once. ``parallel`` only applies to the other methods,
    scored column by column with pandarallel. It pays off only with fork-based multiprocessing (Linux/WSL):
    on Windows, starting the workers costs seconds per call, far more than the scores themselves.
    """
    if method == CorrelationMethods.SEV:
        return pd.Series(sev_scores(features.to_numpy(dtype=float), target.to_numpy(dtype=float), cv_bandwidth),
                         index=features.columns)
    if method == CorrelationMethods.LINEAR:
        return pd.Series(linear_correlations(features.to_numpy(dtype=float), target.to_numpy(dtype=float)),
                         index=features.columns)

    args = (target, method, cv_bandwidth)
    if not parallel:
        return features.apply(_column_dependence_score, args=args)

    global _pandarallel_initialized
    if not _pandarallel_initialized:
        pandarallel.initialize(verbose=1)
        _pandarallel_initialized = True
    return features.parallel_apply(_column_dependence_score, args=args)
