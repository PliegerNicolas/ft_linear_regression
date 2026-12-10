import sys

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.plots.costPlot import costPlot
from linreg.train.args import parseArgs
from linreg.train.gradientDescent import gradientDescent


def main() -> None:
    args = parseArgs()

    try:
        datasetConfig = {"km": float, "price": float}
        dataset = DataSet.load(args.datasetPath, datasetConfig)
    except Exception as error:
        sys.exit(f"train: cannot load dataset: {error}")

    try:
        linearFunction, costs = gradientDescent(
            dataset,
            args.iterations,
            args.learningRate,
        )
        model = LinearRegressionModel(function=linearFunction)
    except Exception as error:
        sys.exit(f"train: training failed: {error}")

    try:
        model.save(args.modelPath)
    except Exception as error:
        sys.exit(f"train: cannot save model: {error}")

    if args.graphPath is not None:
        try:
            costPlot(args.graphPath, costs)
        except Exception as error:
            sys.exit(f"train: cannot save graph: {error}")


if __name__ == "__main__":
    main()
