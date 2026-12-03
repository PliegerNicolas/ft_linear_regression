from collections.abc import Iterable
from statistics import StatisticsError

from linreg.statistics.deviation import deviation as calc_deviation
from linreg.statistics.fmean import fmean as calc_fmean


def mean_absolute_deviation(
    data: Iterable[float],
    mean: float | None = None,
) -> float:
    values = list(data)

    count = len(values)
    if count < 1:
        message = "mean_absolute_deviation requires at least one data point"
        raise StatisticsError(message)

    if mean is None:
        mean = calc_fmean(values)

    sum_absolute_deviations = 0.0
    for value in values:
        deviation = calc_deviation(value, mean)
        sum_absolute_deviations += abs(deviation)

    mean_absolute_deviation = sum_absolute_deviations / count
    return mean_absolute_deviation
