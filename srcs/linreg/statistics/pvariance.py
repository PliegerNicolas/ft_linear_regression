import math
from collections.abc import Iterable
from statistics import StatisticsError

from linreg.statistics.deviation import deviation as calcDeviation
from linreg.statistics.fmean import fmean as calcFmean


def pvariance(data: Iterable[float], mean: float | None = None) -> float:
    values = list(data)

    count = len(values)
    if count < 1:
        raise StatisticsError("pvariance requires at least one data point")

    if mean is None:
        mean = calcFmean(values)

    sumSquaredDeviations = 0.0
    for value in values:
        deviation = calcDeviation(value, mean)
        sumSquaredDeviations += math.pow(deviation, 2)

    variance = sumSquaredDeviations / count
    return variance
