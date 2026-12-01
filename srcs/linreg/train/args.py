import argparse
from dataclasses import dataclass

from linreg.common.validators import (
    csv_path,
    json_path,
    positive_float,
    positive_int,
)

DEFAULT_LEARNING_RATE = 0.1
DEFAULT_ITERATIONS = 1000


# # ---------------------------- Models ----------------------------------- # #

@dataclass(frozen=True, slots=True, kw_only=True)
class Args:
    dataset_path: str
    model_path: str
    learning_rate: float
    iterations: int


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        prog="train",
        description="Train a linear regression model with gradient descent.",
    )

    parser.add_argument(
        "-d", "--dataset-path",
        type=csv_path,
        required=True,
        help="path to the CSV dataset",
    )
    parser.add_argument(
        "-m", "--model-path",
        type=json_path,
        required=True,
        help="where to save the trained model",
    )
    parser.add_argument(
        "-l", "--learning-rate",
        type=positive_float,
        default=DEFAULT_LEARNING_RATE,
        help="gradient descent step size (default: %(default)s)",
    )
    parser.add_argument(
        "-i", "--iterations",
        type=positive_int,
        default=DEFAULT_ITERATIONS,
        help="number of gradient descent steps (default: %(default)s)",
    )

    namespace = parser.parse_args()

    args = Args(
        dataset_path=namespace.dataset_path,
        model_path=namespace.model_path,
        learning_rate=namespace.learning_rate,
        iterations=namespace.iterations,
    )
    return args
