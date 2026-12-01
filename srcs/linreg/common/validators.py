import argparse
import math


def csv_path(value: str) -> str:
    if not value.endswith(".csv"):
        message = f"'{value}' must have a '.csv' extension."
        raise argparse.ArgumentTypeError(message)
    return value


def json_path(value: str) -> str:
    if not value.endswith(".json"):
        message = f"'{value}' must have a '.json' extension."
        raise argparse.ArgumentTypeError(message)
    return value


def positive_float(value: str) -> float:
    message = f"'{value}' must be a strictly positive finite number."
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(message)
    if number <= 0:
        raise argparse.ArgumentTypeError(message)
    return number


def non_negative_float(value: str) -> float:
    message = f"'{value}' must be a finite number greater than or equal to 0."
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(message)
    if number < 0:
        raise argparse.ArgumentTypeError(message)
    return number


def positive_int(value: str) -> int:
    message = f"'{value}' must be a strictly positive integer."
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message)
    if number <= 0:
        raise argparse.ArgumentTypeError(message)
    return number
