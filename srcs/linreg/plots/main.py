import sys

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.plots.args import parseArgs
from linreg.plots.regressionPlot import regressionPlot


def loadDataset(path: str) -> DataSet:
    try:
        datasetConfig = {"km": float, "price": float}
        dataset = DataSet.load(path, datasetConfig)
    except Exception as error:
        sys.exit(f"plot: cannot load dataset: {error}")
    return dataset


def loadModel(path: str) -> LinearRegressionModel:
    try:
        model = LinearRegressionModel.load(path)
    except Exception as error:
        sys.exit(f"plot: cannot load model: {error}")
    return model


def main() -> None:
    args = parseArgs()

    dataset = loadDataset(args.datasetPath)
    model = loadModel(args.modelPath)

    try:
        regressionPlot(args.graphPath, dataset, model)
    except Exception as error:
        sys.exit(f"plot: cannot save graph: {error}")


if __name__ == "__main__":
    main()
