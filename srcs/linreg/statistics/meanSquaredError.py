import math
from collections.abc import Sequence

from linreg.statistics.error import error as calcError
from linreg.statistics.fmean import fmean as calcFmean


def meanSquaredError(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    pairs = zip(values, predictions, strict=True)

    squaredErrors = []
    for value, prediction in pairs:
        error = calcError(value, prediction)
        squaredError = math.pow(error, 2)
        squaredErrors.append(squaredError)

    meanSquaredError = calcFmean(squaredErrors)
    return meanSquaredError
