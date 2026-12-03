from collections.abc import Sequence
from statistics import StatisticsError

from linreg.statistics.mean_absolute_deviation import (
    mean_absolute_deviation as calc_mean_absolute_deviation,
)
from linreg.statistics.mean_absolute_error import (
    mean_absolute_error as calc_mean_absolute_error,
)


def r_squared_mae(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    mean_absolute_error = calc_mean_absolute_error(values, predictions)
    mean_absolute_deviation = calc_mean_absolute_deviation(values)

    if mean_absolute_deviation == 0.0:
        message = "r_squared_mae requires values that are not all equal"
        raise StatisticsError(message)

    unexplained_share = mean_absolute_error / mean_absolute_deviation
    r_squared_mae = 1.0 - unexplained_share
    return r_squared_mae
