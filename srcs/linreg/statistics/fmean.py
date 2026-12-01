from collections.abc import Iterable
from itertools import repeat
from statistics import StatisticsError


def fmean(data: Iterable[float], weights: Iterable[float] | None = None) -> float:
    if weights is None:
        weights = repeat(1.0)
        pairs = zip(data, weights, strict=False)
    else:
        pairs = zip(data, weights, strict=True)

    weighted_sum = 0.0
    weight_sum = 0.0
    for value, weight in pairs:
        weighted_sum += weight * value
        weight_sum += weight

    if weight_sum == 0.0:
        raise StatisticsError("fmean requires data with a non-zero total weight")

    mean = weighted_sum / weight_sum
    return mean
