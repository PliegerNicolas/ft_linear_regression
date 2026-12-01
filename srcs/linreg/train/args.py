import argparse
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic import AllowInfNan, PositiveFloat, PositiveInt


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_path: Annotated[str, Field(pattern=r"\.csv$")]
    model_path: Annotated[str, Field(pattern=r"\.json$")]
    learning_rate: Annotated[PositiveFloat, AllowInfNan(False)]
    iterations: PositiveInt


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        description="Train a linear regression model with gradient descent.",
    )

    parser.add_argument(
        "-d", "--dataset-path",
        required=True,
        help="path to the CSV dataset",
    )
    parser.add_argument(
        "-m", "--model-path",
        required=True,
        help="where to save the trained model",
    )
    parser.add_argument(
        "-l", "--learning-rate",
        default=0.1,
        help="gradient descent step size (default: %(default)s)",
    )
    parser.add_argument(
        "-i", "--iterations",
        default=1000,
        help="number of gradient descent steps (default: %(default)s)",
    )

    namespace = parser.parse_args()

    try:
        args = Args.model_validate(vars(namespace))
    except ValidationError as error:
        lines = ["invalid arguments"]
        for detail in error.errors():
            field = str(detail["loc"][0])
            option = "--" + field.replace("_", "-")
            lines.append(f"  {option}: {detail['msg']}")
        parser.error("\n".join(lines))

    return args
