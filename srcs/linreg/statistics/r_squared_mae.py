from collections.abc import Sequence
from statistics import StatisticsError

from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.mean_absolute_error import (
    mean_absolute_error as calc_mean_absolute_error,
)


def r_squared_mae(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    mean = calc_fmean(values)

    mean_predictions = []
    for _ in values:
        mean_predictions.append(mean)

    mean_absolute_error = calc_mean_absolute_error(values, predictions)
    baseline_mean_absolute_error = calc_mean_absolute_error(
        values,
        mean_predictions,
    )

    if baseline_mean_absolute_error == 0.0:
        message = "r_squared_mae requires values that are not all equal"
        raise StatisticsError(message)

    unexplained_share = mean_absolute_error / baseline_mean_absolute_error
    r_squared_mae = 1.0 - unexplained_share
    return r_squared_mae
