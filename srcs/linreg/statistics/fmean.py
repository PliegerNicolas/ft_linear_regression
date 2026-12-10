from collections.abc import Iterable
from itertools import repeat
from statistics import StatisticsError


def fmean(
    data: Iterable[float],
    weights: Iterable[float] | None = None,
) -> float:
    if weights is None:
        weights = repeat(1.0)
        pairs = zip(data, weights, strict=False)
    else:
        pairs = zip(data, weights, strict=True)

    weightedSum = 0.0
    weightSum = 0.0
    for value, weight in pairs:
        weightedSum += weight * value
        weightSum += weight

    if weightSum == 0.0:
        message = "fmean requires data with a non-zero total weight"
        raise StatisticsError(message)

    mean = weightedSum / weightSum
    return mean
