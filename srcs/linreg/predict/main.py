import sys

from pydantic import ValidationError

from linreg.common.linear_function import LinearFunction
from linreg.common.model import LinearRegressionModel
from linreg.predict.args import Args, parse_args


def prompt_mileage(args: Args) -> float:
    try:
        text = input("Mileage (km): ")
    except EOFError as error:
        raise ValueError("no mileage given") from error

    fields = args.model_dump()
    fields["mileage"] = text

    try:
        mileage = Args.model_validate(fields).mileage
    except ValidationError as error:
        reason = error.errors()[0]["msg"]
        raise ValueError(f"invalid mileage: {reason}") from error

    if mileage is None:
        raise ValueError("no mileage given")

    return mileage


def load_model(path: str) -> LinearRegressionModel:
    try:
        model = LinearRegressionModel.load(path)
    except FileNotFoundError:
        untrained_function = LinearFunction(slope=0.0, intercept=0.0)
        model = LinearRegressionModel(function=untrained_function)
    except Exception as error:
        sys.exit(f"predict: cannot load model: {error}")
    return model


def main() -> None:
    args = parse_args()

    model = load_model(args.model_path)

    try:
        mileage = args.mileage
        if mileage is None:
            mileage = prompt_mileage(args)
    except ValueError as error:
        sys.exit(f"predict: {error}")

    price = model.function(mileage)
    print(price)


if __name__ == "__main__":
    main()
