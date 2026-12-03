import argparse
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_path: Annotated[str, Field(pattern=r"\.csv$")]
    model_path: Annotated[str, Field(pattern=r"\.json$")]
    graph_path: Annotated[str, Field(pattern=r"\.png$")]


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        description="Visualise the dataset and it's model.",
    )

    parser.add_argument(
        "-d", "--dataset-path",
        required=True,
        help="path to the CSV dataset",
    )
    parser.add_argument(
        "-m", "--model-path",
        required=True,
        help="path to the JSON model",
    )
    parser.add_argument(
        "-g", "--graph-path",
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
            option = "--" + field.replace("_", "-")
            lines.append(f"  {option}: {detail['msg']}")
        parser.error("\n".join(lines))

    return args
