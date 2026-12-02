import sys
from collections.abc import Callable, Iterable
from typing import TypeVar

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.common.linear_function import LinearFunction
from linreg.train.args import parse_args
from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.residual import residual as calc_residual


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


def predict_batch(
    function: Callable[[InputT], OutputT],
    input_values: Iterable[InputT],
) -> list[OutputT]:
    predictions = []
    for input_value in input_values:
        prediction = function(input_value)
        predictions.append(prediction)
    return predictions

# TODO: normalize input as it makes it go wild for now.
def gradient_descent(
    initial_model: LinearRegressionModel,
    dataset: DataSet,
    iterations: int,
    learning_rate: float,
) -> LinearRegressionModel:
    # Observation:
    # - The dataset seems linear.
    # - The dataset does not show obvious outliers at first glance.
    # Conclusion:
    # - We square errors to prevent cancellation, favoring squares
    #   over absolutes since we have no outliers to dampen.

    current_function = initial_model.function

    mileages = dataset.columns["km"]
    prices = dataset.columns["price"]

    mean_price = calc_fmean(prices)
    mean_mileage = calc_fmean(mileages)

    tolerance_ratio = 0.001
    intercept_tolerance = mean_price * tolerance_ratio
    slope_tolerance = intercept_tolerance * mean_mileage

    intercept_learning_rate = learning_rate  # TODO: adapt dynamically to data.
    slope_learning_rate = learning_rate  # TODO: adapt dynamically to data.

    for _ in range(iterations):
        price_predictions = predict_batch(current_function, mileages)

        # 1. Intercept
        # ...
        price_residuals = []
        for price, price_prediction in zip(prices, price_predictions, strict=True):
            price_residual = calc_residual(price, price_prediction)
            price_residuals.append(price_residual)
        mean_price_residual = calc_fmean(price_residuals)
        intercept_step = intercept_learning_rate * mean_price_residual

        # 2. Slope
        # The line pivots around the intercept (at km = 0).
        # The more km, the more the slope moves the prediction, so we weight each residual by its km.
        weighted_price_residuals = []
        for price_residual, mileage in zip(price_residuals, mileages, strict=True):
            weighted_price_residual = price_residual * mileage
            weighted_price_residuals.append(weighted_price_residual)
        mean_weighted_price_residual = calc_fmean(weighted_price_residuals)
        slope_step = slope_learning_rate * mean_weighted_price_residual

        # 3. Update model for next iteration
        intercept = current_function.intercept + intercept_step
        slope = current_function.slope + slope_step
        current_function = LinearFunction(slope=slope, intercept=intercept)

    return LinearRegressionModel(function=current_function)

def main() -> None:
    args = parse_args()

    try:
        dataset_config = {"km": float, "price": float}
        dataset = DataSet.load(args.dataset_path, dataset_config)
    except Exception as error:
        sys.exit(f"train: cannot load dataset: {error}")

    untrained_function = LinearFunction(slope=0.0, intercept=0.0)
    untrained_model = LinearRegressionModel(function=untrained_function)

    try:
        model = gradient_descent(untrained_model, dataset, args.iterations, args.learning_rate)
    except Exception as error:
        sys.exit(f"train: training diverged, try a smaller learning rate: {error}")

    try:
        model.save(args.model_path)
    except Exception as error:
        sys.exit(f"train: cannot save model: {error}")


if __name__ == "__main__":
    main()
