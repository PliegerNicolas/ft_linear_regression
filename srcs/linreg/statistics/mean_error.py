from collections.abc import Sequence

from linreg.statistics.error import error as calc_error
from linreg.statistics.fmean import fmean as calc_fmean


def mean_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    errors = []
    for value, prediction in pairs:
        error = calc_error(value, prediction)
        errors.append(error)

    mean_error = calc_fmean(errors)
    return mean_error
