from collections.abc import Sequence

from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.residual import residual as calc_residual


def mean_absolute_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    absolute_residuals = []
    for value, prediction in pairs:
        residual = calc_residual(value, prediction)
        absolute_residual = abs(residual)
        absolute_residuals.append(absolute_residual)

    mean_absolute_residuals = calc_fmean(absolute_residuals)
    return mean_absolute_residuals
