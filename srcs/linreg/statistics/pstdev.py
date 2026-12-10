import math
from collections.abc import Iterable

from linreg.statistics.pvariance import pvariance as calcPvariance


def pstdev(data: Iterable[float], mean: float | None = None) -> float:
    variance = calcPvariance(data, mean)
    standardDeviation = math.sqrt(variance)
    return standardDeviation
