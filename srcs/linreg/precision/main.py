import sys

from linreg.precision.args import parse_args
from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel

from linreg.statistics.fmean import fmean as calc_fmean
from linreg.statistics.mean_absolute_deviation import (
    mean_absolute_deviation as calc_mean_absolute_deviation,
)
from linreg.statistics.mean_absolute_error import (
    mean_absolute_error as calc_mean_absolute_error,
)
from linreg.statistics.mean_squared_error import (
    mean_squared_error as calc_mean_squared_error,
)
from linreg.statistics.pstdev import pstdev as calc_pstdev
from linreg.statistics.pvariance import pvariance as calc_pvariance
from linreg.statistics.r_squared_mae import (
    r_squared_mae as calc_r_squared_mae,
)
from linreg.statistics.r_squared_mse import (
    r_squared_mse as calc_r_squared_mse,
)
from linreg.statistics.root_mean_squared_error import (
    root_mean_squared_error as calc_root_mean_squared_error,
)


# # --------------------------------- LOAD -------------------------------- # #

def load_dataset(path: str) -> DataSet:
    try:
        dataset_config = {"km": float, "price": float}
        dataset = DataSet.load(path, dataset_config)
    except Exception as error:
        sys.exit(f"precision: cannot load dataset: {error}")
    return dataset


def load_model(path: str) -> LinearRegressionModel:
    try:
        model = LinearRegressionModel.load(path)
    except Exception as error:
        sys.exit(f"precision: cannot load model: {error}")
    return model


# # ------------------------------ STATISTICS ----------------------------- # #

def measure_absolute_errors(
    observations: list[float],
    predictions: list[float],
) -> tuple[float, float, float]:
    mae = calc_mean_absolute_error(observations, predictions)
    baseline_mae = calc_mean_absolute_deviation(observations)
    r2_mae = calc_r_squared_mae(observations, predictions)

    return mae, baseline_mae, r2_mae


def measure_squared_errors(
    observations: list[float],
    predictions: list[float],
) -> tuple[float, float, float, float, float]:
    mse = calc_mean_squared_error(observations, predictions)
    rmse = calc_root_mean_squared_error(observations, predictions)
    baseline_mse = calc_pvariance(observations)
    baseline_rmse = calc_pstdev(observations)
    r2_mse = calc_r_squared_mse(observations, predictions)

    return mse, rmse, baseline_mse, baseline_rmse, r2_mse


# # ------------------------------- DISPLAY ------------------------------- # #

LABEL_WIDTH = 16
VALUE_WIDTH = 14
UNIT_WIDTH = 3
NOTE_WIDTH = 13

def print_metric(
    label: str,
    value: str,
    unit: str,
    note: str,
    description: str,
) -> None:
    label_column = f"{label}:"
    print(
        f"  {label_column:<{LABEL_WIDTH}}"
        f"{value:>{VALUE_WIDTH}} "
        f"{unit:<{UNIT_WIDTH}}"
        f"{note:<{NOTE_WIDTH}}"
        f"# {description}"
    )


def print_title() -> None:
    print("Model precision")
    print()


def print_dataset_and_model(
    dataset: DataSet,
    model: LinearRegressionModel,
) -> None:
    prices = dataset.columns["price"]
    sample_count = len(prices)
    mean_price = calc_fmean(prices)
    slope = model.function.slope
    intercept = model.function.intercept

    print("DataSet & Model:")
    print(f"  dataset: {sample_count} cars, average price {mean_price:.2f} €")
    print(f"  model: price = {slope:.4f} * km + {intercept:.2f}")
    print()


def print_absolute_errors(
    mae: float,
    baseline_mae: float,
    r2_mae: float,
) -> None:
    print("Absolute errors:")
    print_metric(
        "MAE",
        f"{mae:.2f}",
        "€",
        "(target 0)",
        "average gap between predicted and real price",
    )
    print_metric(
        "baseline MAE",
        f"{baseline_mae:.2f}",
        "€",
        "(reference)",
        "MAE when always guessing the average price",
    )
    print_metric(
        "R² (MAE)",
        f"{r2_mae:.4f}",
        "",
        "(target 1)",
        "share of the baseline MAE the model removes",
    )
    print()


def print_squared_errors(
    mse: float,
    rmse: float,
    baseline_mse: float,
    baseline_rmse: float,
    r2_mse: float,
) -> None:
    print("Squared errors")
    print_metric(
        "MSE",
        f"{mse:.2f}",
        "€²",
        "(target 0)",
        "average squared gap, punishes big misses harder",
    )
    print_metric(
        "RMSE",
        f"{rmse:.2f}",
        "€",
        "(target 0)",
        "square root of MSE, back in euros",
    )
    print_metric(
        "baseline MSE",
        f"{baseline_mse:.2f}",
        "€²",
        "(reference)",
        "MSE when always guessing the average price",
    )
    print_metric(
        "baseline RMSE",
        f"{baseline_rmse:.2f}",
        "€",
        "(reference)",
        "RMSE when always guessing the average price",
    )
    print_metric(
        "R² (MSE)",
        f"{r2_mse:.4f}",
        "",
        "(target 1)",
        "share of the price variance the model explains",
    )
    print()


# # --------------------------------- MAIN -------------------------------- # #

def main() -> None:
    args = parse_args()

    dataset = load_dataset(args.dataset_path)
    model = load_model(args.model_path)

    mileages = dataset.columns["km"]
    prices = dataset.columns["price"]
    price_predictions = [model.function(mileage) for mileage in mileages]

    try:
        mae, baseline_mae, r2_mae = (
            measure_absolute_errors(prices, price_predictions)
        )
        mse, rmse, baseline_mse, baseline_rmse, r2_mse = (
            measure_squared_errors(prices, price_predictions)
        )
    except Exception as error:
        sys.exit(f"precision: {error}")

    print_title()
    print_dataset_and_model(dataset, model)
    print_absolute_errors(mae, baseline_mae, r2_mae)
    print_squared_errors(mse, rmse, baseline_mse, baseline_rmse, r2_mse)


if __name__ == "__main__":
    main()
