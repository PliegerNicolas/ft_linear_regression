import argparse
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic import AllowInfNan, PositiveFloat, PositiveInt


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    datasetPath: Annotated[str, Field(pattern=r"\.csv$")]
    modelPath: Annotated[str, Field(pattern=r"\.json$")]
    graphPath: Annotated[str, Field(pattern=r"\.png$")] | None
    learningRate: Annotated[PositiveFloat, AllowInfNan(False)]
    iterations: PositiveInt


# # ---------------------------- PARSER ----------------------------------- # #

def parseArgs() -> Args:
    parser = argparse.ArgumentParser(
        description="Train a linear regression model with gradient descent.",
    )

    parser.add_argument(
        "-d", "--dataset-path",
        dest="datasetPath",
        metavar="DATASET_PATH",
        required=True,
        help="path to the CSV dataset",
    )
    parser.add_argument(
        "-m", "--model-path",
        dest="modelPath",
        metavar="MODEL_PATH",
        required=True,
        help="where to save the trained model",
    )
    parser.add_argument(
        "-g", "--graph-path",
        dest="graphPath",
        metavar="GRAPH_PATH",
        default=None,
        help="where to save the graph of the cost per iteration (optional)",
    )
    parser.add_argument(
        "-l", "--learning-rate",
        dest="learningRate",
        metavar="LEARNING_RATE",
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
            option = "--" + re.sub(r"(?<!^)(?=[A-Z])", "-", field).lower()
            lines.append(f"  {option}: {detail['msg']}")
        parser.error("\n".join(lines))

    return args
