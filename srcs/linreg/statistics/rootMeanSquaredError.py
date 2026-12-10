import math
from collections.abc import Sequence

from linreg.statistics.meanSquaredError import (
    meanSquaredError as calcMeanSquaredError,
)


def rootMeanSquaredError(
    values: Sequence[float],
    predictions: Sequence[float],
) -> float:
    meanSquaredError = calcMeanSquaredError(values, predictions)

    rootMeanSquaredError = math.sqrt(meanSquaredError)
    return rootMeanSquaredError
