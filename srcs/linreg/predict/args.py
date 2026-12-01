import argparse
from dataclasses import dataclass

from linreg.common.validators import json_path, non_negative_float


# # ---------------------------- Models ----------------------------------- # #

@dataclass(frozen=True, slots=True, kw_only=True)
class Args:
    model_path: str
    mileage: float | None


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        prog="predict",
        description="Predict a car's price from its mileage.",
    )

    parser.add_argument(
        "-m", "--model-path",
        type=json_path,
        required=True,
        help="path to the trained model",
    )
    parser.add_argument(
        "-k", "--mileage",
        type=non_negative_float,
        required=True,
        help="mileage in km",
    )

    namespace = parser.parse_args()

    args = Args(
        model_path=namespace.model_path,
        mileage=namespace.mileage,
    )
    return args
