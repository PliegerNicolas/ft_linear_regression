from collections.abc import Sequence

from linreg.statistics.error import error as calcError
from linreg.statistics.fmean import fmean as calcFmean


def meanAbsoluteError(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    absoluteErrors = []
    for value, prediction in pairs:
        error = calcError(value, prediction)
        absoluteError = abs(error)
        absoluteErrors.append(absoluteError)

    meanAbsoluteError = calcFmean(absoluteErrors)
    return meanAbsoluteError
