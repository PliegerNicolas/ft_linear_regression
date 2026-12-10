from collections.abc import Sequence

from linreg.statistics.error import error as calc_error
from linreg.statistics.fmean import fmean as calc_fmean


def mean_absolute_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    absolute_errors = []
    for value, prediction in pairs:
        error = calc_error(value, prediction)
        absolute_error = abs(error)
        absolute_errors.append(absolute_error)

    mean_absolute_error = calc_fmean(absolute_errors)
    return mean_absolute_error
