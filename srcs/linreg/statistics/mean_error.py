from collections.abc import Sequence

from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.residual import residual as calc_residual


def mean_error(values: Sequence[float], predictions: Sequence[float]) -> float:
    pairs = zip(values, predictions, strict=True)

    residuals = []
    for value, prediction in pairs:
        residual = calc_residual(value, prediction)
        residuals.append(residual)

    mean_residuals = calc_fmean(residuals)
    return mean_residuals
