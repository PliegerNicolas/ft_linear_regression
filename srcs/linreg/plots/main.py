import sys

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.plots.args import parse_args
from linreg.plots.regression_plot import regression_plot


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


def main() -> None:
    args = parse_args()

    dataset = load_dataset(args.dataset_path)
    model = load_model(args.model_path)

    try:
        regression_plot(args.graph_path, dataset, model)
    except Exception as error:
        sys.exit(f"graph: cannot save graph: {error}")


if __name__ == "__main__":
    main()
