from collections.abc import Sequence
from statistics import StatisticsError

from linreg.statistics.meanSquaredError import (
    meanSquaredError as calcMeanSquaredError,
)
from linreg.statistics.pvariance import pvariance as calcPvariance


def rSquaredMse(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    meanSquaredError = calcMeanSquaredError(values, predictions)
    pvariance = calcPvariance(values)

    if pvariance == 0.0:
        message = "rSquaredMse requires values that are not all equal"
        raise StatisticsError(message)

    unexplainedShare = meanSquaredError / pvariance
    rSquaredMse = 1.0 - unexplainedShare
    return rSquaredMse
