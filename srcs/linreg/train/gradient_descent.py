from collections.abc import Iterable

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.common.linear_function import LinearFunction
from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.pstdev import pstdev as calc_pstdev
from linreg.statistics.residual import residual as calc_residual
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

def calc_mean_residual(
    observations: Iterable[float],
    predictions: Iterable[float],
) -> tuple[float, list[float]]:
    """
    Calculates the average gap between observations and predictions.
    - Sign: whether predictions sit on average above or below the real values.
    - Magnitude: how far the whole line is shifted from the real values.
    It scores the whole line at once, so it can only correct the intercept.
    """
    residuals = []
    for observation, prediction in zip(observations, predictions, strict=True):
        residual = calc_residual(observation, prediction)
        residuals.append(residual)
    mean_residual = calc_fmean(residuals)
    return mean_residual, residuals


def calc_mean_weighted_residual(
    residuals: Iterable[float],
    weights: Iterable[float],
) -> tuple[float, list[float]]:
    """
    Calculates the average gap between observations and predictions, each gap
    weighted by its input.
    - Sign: whether the line should tilt up or down to fit the real values.
    - Magnitude: how far the line's tilt is from the real values.
    It scores each point by its distance from the intercept, so it can only
    correct the slope.
    """
    weighted_residuals = []
    for residual, weight in zip(residuals, weights, strict=True):
        weighted_residual = residual * weight
        weighted_residuals.append(weighted_residual)
    mean_weighted_residual = calc_fmean(weighted_residuals)
    return mean_weighted_residual, weighted_residuals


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

        mean_residual, residuals = calc_mean_residual(
            prices,
            predictions,
        )
        mean_weighted_residual, _ = calc_mean_weighted_residual(
            residuals,
            normalized_mileages,
        )

        slope_step = learning_rate * mean_weighted_residual
        intercept_step = learning_rate * mean_residual

        normalized_lf = LinearFunction(
            slope=normalized_lf.slope + slope_step,
            intercept=normalized_lf.intercept + intercept_step,
        )

    slope_per_km = normalized_lf.slope / mileage_unit
    ln = LinearFunction(
        slope=slope_per_km,
        intercept=normalized_lf.intercept,
    )

    return LinearRegressionModel(function=ln)
