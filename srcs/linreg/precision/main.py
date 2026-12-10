import sys
from collections.abc import Sequence

from linreg.precision.args import parseArgs
from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel

from linreg.statistics.fmean import fmean as calcFmean
from linreg.statistics.meanAbsoluteDeviation import (
    meanAbsoluteDeviation as calcMeanAbsoluteDeviation,
)
from linreg.statistics.meanAbsoluteError import (
    meanAbsoluteError as calcMeanAbsoluteError,
)
from linreg.statistics.meanSquaredError import (
    meanSquaredError as calcMeanSquaredError,
)
from linreg.statistics.pstdev import pstdev as calcPstdev
from linreg.statistics.pvariance import pvariance as calcPvariance
from linreg.statistics.rSquaredMae import (
    rSquaredMae as calcRSquaredMae,
)
from linreg.statistics.rSquaredMse import (
    rSquaredMse as calcRSquaredMse,
)
from linreg.statistics.rootMeanSquaredError import (
    rootMeanSquaredError as calcRootMeanSquaredError,
)


# # --------------------------------- LOAD -------------------------------- # #

def loadDataset(path: str) -> DataSet:
    try:
        datasetConfig = {"km": float, "price": float}
        dataset = DataSet.load(path, datasetConfig)
    except Exception as error:
        sys.exit(f"precision: cannot load dataset: {error}")
    return dataset


def loadModel(path: str) -> LinearRegressionModel:
    try:
        model = LinearRegressionModel.load(path)
    except Exception as error:
        sys.exit(f"precision: cannot load model: {error}")
    return model


# # ------------------------------ STATISTICS ----------------------------- # #

def measureAbsoluteErrors(
    observations: Sequence[float],
    predictions: Sequence[float],
) -> tuple[float, float, float]:
    mae = calcMeanAbsoluteError(observations, predictions)
    baselineMae = calcMeanAbsoluteDeviation(observations)
    r2Mae = calcRSquaredMae(observations, predictions)

    return mae, baselineMae, r2Mae


def measureSquaredErrors(
    observations: Sequence[float],
    predictions: Sequence[float],
) -> tuple[float, float, float, float, float]:
    mse = calcMeanSquaredError(observations, predictions)
    rmse = calcRootMeanSquaredError(observations, predictions)
    baselineMse = calcPvariance(observations)
    baselineRmse = calcPstdev(observations)
    r2Mse = calcRSquaredMse(observations, predictions)

    return mse, rmse, baselineMse, baselineRmse, r2Mse


# # ------------------------------- DISPLAY ------------------------------- # #

LABEL_WIDTH = 16
VALUE_WIDTH = 14
UNIT_WIDTH = 3
NOTE_WIDTH = 13


def printMetric(
    label: str,
    value: str,
    unit: str,
    note: str,
    description: str,
) -> None:
    labelColumn = f"{label}:"
    print(
        f"  {labelColumn:<{LABEL_WIDTH}}"
        f"{value:>{VALUE_WIDTH}} "
        f"{unit:<{UNIT_WIDTH}}"
        f"{note:<{NOTE_WIDTH}}"
        f"# {description}"
    )


def printTitle() -> None:
    print("Model precision")
    print()


def printDatasetAndModel(
    dataset: DataSet,
    model: LinearRegressionModel,
) -> None:
    prices = dataset.columns["price"]
    sampleCount = len(prices)
    meanPrice = calcFmean(prices)
    slope = model.function.slope
    intercept = model.function.intercept

    print("DataSet & Model:")
    print(f"  dataset: {sampleCount} cars, average price {meanPrice:.2f} €")
    print(f"  model: price = {slope:.4f} * km + {intercept:.2f}")
    print()


def printAbsoluteErrors(
    mae: float,
    baselineMae: float,
    r2Mae: float,
) -> None:
    print("Absolute errors:")
    printMetric(
        "MAE",
        f"{mae:.2f}",
        "€",
        "(target 0)",
        "average size of the errors",
    )
    printMetric(
        "baseline MAE",
        f"{baselineMae:.2f}",
        "€",
        "(reference)",
        "MAE when always guessing the average price",
    )
    printMetric(
        "R² (MAE)",
        f"{r2Mae:.4f}",
        "",
        "(target 1)",
        "share of the baseline MAE the model removes",
    )
    print()


def printSquaredErrors(
    mse: float,
    rmse: float,
    baselineMse: float,
    baselineRmse: float,
    r2Mse: float,
) -> None:
    print("Squared errors:")
    printMetric(
        "MSE",
        f"{mse:.2f}",
        "€²",
        "(target 0)",
        "average squared error, punishes big errors harder",
    )
    printMetric(
        "RMSE",
        f"{rmse:.2f}",
        "€",
        "(target 0)",
        "square root of MSE, back in euros",
    )
    printMetric(
        "baseline MSE",
        f"{baselineMse:.2f}",
        "€²",
        "(reference)",
        "MSE when always guessing the average price",
    )
    printMetric(
        "baseline RMSE",
        f"{baselineRmse:.2f}",
        "€",
        "(reference)",
        "RMSE when always guessing the average price",
    )
    printMetric(
        "R² (MSE)",
        f"{r2Mse:.4f}",
        "",
        "(target 1)",
        "share of the price variance the model explains",
    )
    print()


# # --------------------------------- MAIN -------------------------------- # #

def main() -> None:
    args = parseArgs()

    dataset = loadDataset(args.datasetPath)
    model = loadModel(args.modelPath)

    mileages = dataset.columns["km"]
    prices = dataset.columns["price"]
    pricePredictions = [model.function(mileage) for mileage in mileages]

    try:
        mae, baselineMae, r2Mae = (
            measureAbsoluteErrors(prices, pricePredictions)
        )
        mse, rmse, baselineMse, baselineRmse, r2Mse = (
            measureSquaredErrors(prices, pricePredictions)
        )
    except Exception as error:
        sys.exit(f"precision: {error}")

    printTitle()
    printDatasetAndModel(dataset, model)
    printAbsoluteErrors(mae, baselineMae, r2Mae)
    printSquaredErrors(mse, rmse, baselineMse, baselineRmse, r2Mse)


if __name__ == "__main__":
    main()
