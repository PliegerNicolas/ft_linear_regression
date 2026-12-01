import math
from collections.abc import Iterable
from statistics import StatisticsError

from linreg.statistics.deviation import deviation as calc_deviation
from linreg.statistics.fmean import fmean as calc_fmean


def pvariance(data: Iterable[float], mean: float | None = None) -> float:
    values = list(data)

    count = len(values)
    if count < 1:
        raise StatisticsError("pvariance requires at least one data point")

    if mean is None:
        mean = calc_fmean(values)

    sum_squared_deviations = 0.0
    for value in values:
        deviation = calc_deviation(value, mean)
        sum_squared_deviations += math.pow(deviation, 2)

    variance = sum_squared_deviations / count
    return variance
