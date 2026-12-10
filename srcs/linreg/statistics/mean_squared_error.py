import math
from collections.abc import Sequence

from linreg.statistics.error import error as calc_error
from linreg.statistics.fmean import fmean as calc_fmean


def mean_squared_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    squared_errors = []
    for value, prediction in pairs:
        error = calc_error(value, prediction)
        squared_error = math.pow(error, 2)
        squared_errors.append(squared_error)

    mean_squared_error = calc_fmean(squared_errors)
    return mean_squared_error
