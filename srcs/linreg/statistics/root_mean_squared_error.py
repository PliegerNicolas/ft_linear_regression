import math
from collections.abc import Sequence

from linreg.statistics.mean_squared_error import (
    mean_squared_error as calc_mean_squared_error,
)


def root_mean_squared_error(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    mean_squared_error = calc_mean_squared_error(values, predictions)

    root_mean_squared_error = math.sqrt(mean_squared_error)
    return root_mean_squared_error
