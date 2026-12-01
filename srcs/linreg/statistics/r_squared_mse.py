from collections.abc import Sequence
from statistics import StatisticsError

from linreg.statistics.mean_squared_error import mean_squared_error as calc_mean_squared_error
from linreg.statistics.pvariance import pvariance as calc_pvariance


def r_squared_mse(values: Sequence[float], predictions: Sequence[float]) -> float:
    mean_squared_error = calc_mean_squared_error(values, predictions)
    pvariance = calc_pvariance(values)

    if pvariance == 0.0:
        raise StatisticsError("r_squared_mse requires values that are not all equal")

    unexplained_share = mean_squared_error / pvariance
    r_squared_mse = 1.0 - unexplained_share
    return r_squared_mse
