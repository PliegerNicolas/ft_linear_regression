import math
from collections.abc import Sequence

from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.residual import residual as calc_residual


def mean_squared_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    squared_residuals = []
    for value, prediction in pairs:
        residual = calc_residual(value, prediction)
        squared_residual = math.pow(residual, 2)
        squared_residuals.append(squared_residual)

    mean_squared_residuals = calc_fmean(squared_residuals)
    return mean_squared_residuals
