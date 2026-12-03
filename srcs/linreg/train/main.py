import sys

from linreg.common.dataset import DataSet
from linreg.train.args import parse_args
from linreg.train.gradient_descent import gradient_descent


def main() -> None:
    args = parse_args()

    try:
        dataset_config = {"km": float, "price": float}
        dataset = DataSet.load(args.dataset_path, dataset_config)
    except Exception as error:
        sys.exit(f"train: cannot load dataset: {error}")

    try:
        model = gradient_descent(dataset, args.iterations, args.learning_rate)
    except Exception as error:
        sys.exit(f"train: diverged, try a smaller learning rate: {error}")

    try:
        model.save(args.model_path)
    except Exception as error:
        sys.exit(f"train: cannot save model: {error}")


if __name__ == "__main__":
    main()
