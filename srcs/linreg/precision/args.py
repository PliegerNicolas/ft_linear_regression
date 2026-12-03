import argparse
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_path: Annotated[str, Field(pattern=r"\.csv$")]
    model_path: Annotated[str, Field(pattern=r"\.json$")]


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        description="Measure the precision of a trained model.",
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
