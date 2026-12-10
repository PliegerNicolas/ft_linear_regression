import argparse
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    datasetPath: Annotated[str, Field(pattern=r"\.csv$")]
    modelPath: Annotated[str, Field(pattern=r"\.json$")]
    graphPath: Annotated[str, Field(pattern=r"\.png$")]


# # ---------------------------- PARSER ----------------------------------- # #

def parseArgs() -> Args:
    parser = argparse.ArgumentParser(
        description="Visualise the dataset and it's model.",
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
        help="path to the JSON model",
    )
    parser.add_argument(
        "-g", "--graph-path",
        dest="graphPath",
        metavar="GRAPH_PATH",
        required=True,
        help="where to save the generated graph",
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
