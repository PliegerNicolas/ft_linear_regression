from collections.abc import Iterable

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.common.linear_function import LinearFunction
from linreg.statistics.error import error as calc_error
from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.mean_error import mean_error as calc_mean_error
from linreg.statistics.pstdev import pstdev as calc_pstdev
from linreg.statistics.zscore import zscore as calc_zscore


# # ---------------------------- NORMALIZATION ---------------------------- # #

def normalize(
    value: float,
    mean: float,
    stddev: float,
) -> float:
    normalized_value = calc_zscore(value, mean, stddev)
    return normalized_value


def denormalize(
    normalized_value: float,
    mean: float,
    stddev: float,
) -> float:
    deviation = normalized_value * stddev
    value = deviation + mean
    return value


# # ------------------------------ GRADIENTS ------------------------------ # #

def calc_mean_weighted_error(
    observations: Iterable[float],
    predictions: Iterable[float],
    weights: Iterable[float],
) -> float:
    """
    Calculates the average error, each error weighted by its input.
    - Sign: whether the line should tilt up or down to fit the real values.
    - Magnitude: how far the line's tilt is from the real values.
    It scores each point by its distance from the intercept, so it can only
    correct the slope.
    """
    triples = zip(observations, predictions, weights, strict=True)

    weighted_errors = []
    for observation, prediction, weight in triples:
        error = calc_error(observation, prediction)
        weighted_error = error * weight
        weighted_errors.append(weighted_error)

    mean_weighted_error = calc_fmean(weighted_errors)
    return mean_weighted_error


# # --------------------------- GRADIENT DESCENT -------------------------- # #

def gradient_descent(
        dataset: DataSet,
        iterations: int,
        learning_rate: float,
) -> LinearRegressionModel:
    prices = dataset.columns["price"]
    mileages = dataset.columns["km"]

    mileage_unit = calc_pstdev(mileages)
    normalized_mileages = [mileage / mileage_unit for mileage in mileages]

    normalized_lf = LinearFunction(slope=0.0, intercept=0.0)
    for _ in range(iterations):
        predictions = [
            normalized_lf(mileage) for mileage in normalized_mileages
        ]

        mean_error = calc_mean_error(
            prices,
            predictions,
        )
        mean_weighted_error = calc_mean_weighted_error(
            prices,
            predictions,
            normalized_mileages,
        )

        slope_step = learning_rate * mean_weighted_error
        intercept_step = learning_rate * mean_error

        normalized_lf = LinearFunction(
            slope=normalized_lf.slope - slope_step,
            intercept=normalized_lf.intercept - intercept_step,
        )

    slope_per_km = normalized_lf.slope / mileage_unit
    ln = LinearFunction(
        slope=slope_per_km,
        intercept=normalized_lf.intercept,
    )

    return LinearRegressionModel(function=ln)
