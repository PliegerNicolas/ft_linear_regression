import math
from collections.abc import Iterable

from linreg.statistics.pvariance import pvariance as calc_pvariance


def pstdev(data: Iterable[float], mean: float | None = None) -> float:
    variance = calc_pvariance(data, mean)
    standard_deviation = math.sqrt(variance)
    return standard_deviation
