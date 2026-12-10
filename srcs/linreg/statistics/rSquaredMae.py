from collections.abc import Sequence
from statistics import StatisticsError

from linreg.statistics.meanAbsoluteDeviation import (
    meanAbsoluteDeviation as calcMeanAbsoluteDeviation,
)
from linreg.statistics.meanAbsoluteError import (
    meanAbsoluteError as calcMeanAbsoluteError,
)


def rSquaredMae(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    meanAbsoluteError = calcMeanAbsoluteError(values, predictions)
    meanAbsoluteDeviation = calcMeanAbsoluteDeviation(values)

    if meanAbsoluteDeviation == 0.0:
        message = "rSquaredMae requires values that are not all equal"
        raise StatisticsError(message)

    unexplainedShare = meanAbsoluteError / meanAbsoluteDeviation
    rSquaredMae = 1.0 - unexplainedShare
    return rSquaredMae
