import argparse
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic import AllowInfNan, NonNegativeFloat


# # ---------------------------- Models ----------------------------------- # #

class Args(BaseModel):
    model_config = ConfigDict(frozen=True)

    modelPath: Annotated[str, Field(pattern=r"\.json$")]
    mileage: Annotated[NonNegativeFloat, AllowInfNan(False)] | None = None


# # ---------------------------- PARSER ----------------------------------- # #

def parseArgs() -> Args:
    parser = argparse.ArgumentParser(
        description="Predict a car's price from its mileage.",
    )

    parser.add_argument(
        "-m", "--model-path",
        dest="modelPath",
        metavar="MODEL_PATH",
        default="data/generated/model.json",
        help="path to the trained model (default: %(default)s)",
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
            option = "--" + re.sub(r"(?<!^)(?=[A-Z])", "-", field).lower()
            lines.append(f"  {option}: {detail['msg']}")
        parser.error("\n".join(lines))

    return args
