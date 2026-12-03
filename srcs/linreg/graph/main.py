import sys

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel
from linreg.graph.args import parse_args
from linreg.graph.regression_plot import regression_plot


def main() -> None:
    args = parse_args()

    try:
        dataset_config = {"km": float, "price": float}
        dataset = DataSet.load(args.dataset_path, dataset_config)
    except Exception as error:
        sys.exit(f"graph: cannot load dataset: {error}")

    try:
        model = LinearRegressionModel.load(args.model_path)
    except Exception as error:
        sys.exit(f"graph: cannot load model: {error}")

    try:
        regression_plot(args.graph_path, dataset, model)
    except Exception as error:
        sys.exit(f"graph: cannot save graph: {error}")


if __name__ == "__main__":
    main()
