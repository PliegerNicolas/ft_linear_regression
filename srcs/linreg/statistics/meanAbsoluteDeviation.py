from collections.abc import Iterable
from statistics import StatisticsError

from linreg.statistics.deviation import deviation as calcDeviation
from linreg.statistics.fmean import fmean as calcFmean


def meanAbsoluteDeviation(
    data: Iterable[float],
    mean: float | None = None,
) -> float:
    values = list(data)

    count = len(values)
    if count < 1:
        message = "meanAbsoluteDeviation requires at least one data point"
        raise StatisticsError(message)

    if mean is None:
        mean = calcFmean(values)

    sumAbsoluteDeviations = 0.0
    for value in values:
        deviation = calcDeviation(value, mean)
        sumAbsoluteDeviations += abs(deviation)

    meanAbsoluteDeviation = sumAbsoluteDeviations / count
    return meanAbsoluteDeviation
