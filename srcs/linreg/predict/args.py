import argparse
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic import AllowInfNan, NonNegativeFloat


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_path: Annotated[str, Field(pattern=r"\.json$")]
    mileage: Annotated[NonNegativeFloat, AllowInfNan(False)] | None = None


# # ---------------------------- PARSER ----------------------------------- # #

def parse_args() -> Args:
    parser = argparse.ArgumentParser(
        description="Predict a car's price from its mileage.",
    )

    parser.add_argument(
        "-m", "--model-path",
        required=True,
        help="path to the trained model",
    )
    parser.add_argument(
        "-k", "--mileage",
        required=False,
        help="mileage in km (asked for when omitted)",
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
