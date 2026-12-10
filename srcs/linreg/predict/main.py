import sys

from pydantic import ValidationError

from linreg.common.linearFunction import LinearFunction
from linreg.common.model import LinearRegressionModel
from linreg.predict.args import Args, parseArgs


def promptMileage(args: Args) -> float:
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


def loadModel(path: str) -> LinearRegressionModel:
    try:
        model = LinearRegressionModel.load(path)
    except FileNotFoundError:
        untrainedFunction = LinearFunction(slope=0.0, intercept=0.0)
        model = LinearRegressionModel(function=untrainedFunction)
    except Exception as error:
        sys.exit(f"predict: cannot load model: {error}")
    return model


def main() -> None:
    args = parseArgs()

    model = loadModel(args.modelPath)

    try:
        mileage = args.mileage
        if mileage is None:
            mileage = promptMileage(args)
    except ValueError as error:
        sys.exit(f"predict: {error}")

    price = model.function(mileage)
    print(price)


if __name__ == "__main__":
    main()
