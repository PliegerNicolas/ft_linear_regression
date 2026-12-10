from collections.abc import Sequence

from linreg.common.dataset import DataSet
from linreg.common.linearFunction import LinearFunction

from linreg.statistics.error import error as calcError
from linreg.statistics.fmean import fmean as calcFmean
from linreg.statistics.meanSquaredError import (
    meanSquaredError as calcMeanSquaredError,
)
from linreg.statistics.pstdev import pstdev as calcPstdev
from linreg.statistics.zscore import zscore as calcZscore


# # ------------------------------ HYPOTHESIS ----------------------------- # #

def estimatePrice(
    function: LinearFunction,   # f(mileage) = price in €
    input: float,               # mileage (km or z-score, as the line uses)
) -> float:                     # estimated price (€)
    """
    estimatePrice(input) = θ0 + (θ1 * input)
    The line's estimated output for one input.
    """
    return function(input)


# # ---------------------------- COST FUNCTION ---------------------------- # #

def cost(
    function: LinearFunction,   # f(mileage) = price in €
    inputs: Sequence[float],    # mileages (km or z-scores, as the line uses)
    outputs: Sequence[float],   # raw prices (€)
) -> float:                     # MeanSquaredError (€²)
    """
    J(θ0, θ1) = MSE of the line's estimates against the real outputs.
    The score training lowers.
    """
    estimates = []
    for input in inputs:
        estimate = estimatePrice(function, input)
        estimates.append(estimate)
    return calcMeanSquaredError(outputs, estimates)


# # ---------------------------- NORMALIZATION ---------------------------- # #

def normalize(
    inputs: Sequence[float],    # raw mileages (km)
    mean: float,                # average mileage (km)
    stddev: float,              # mileages' standard deviation (km)
) -> list[float]:               # mileages' z-scores (unitless)
    """
    Converts each input to its z-score, so training works in standard
    deviations centered on 0 instead of the input's unit:
    - Centering the inputs on 0 keeps the slope's corrections from
      accidentally shifting the intercept.
    - Counting the inputs in standard deviations keeps them small. Since they
      weight the slope's corrections, large inputs could make them explode.
    """
    normalizedInputs = []
    for input in inputs:
        normalizedInput = calcZscore(input, mean, stddev)
        normalizedInputs.append(normalizedInput)
    return normalizedInputs


def denormalize(
    normalizedFunction: LinearFunction,    # f(mileage z-score) = price in €
    mean: float,                            # average mileage (km)
    stddev: float,                          # mileages' standard deviation (km)
) -> LinearFunction:                        # f(raw mileage in km) = price in €
    """
    Converts a line trained on z-scores back to the input's original unit:
    - The slope is in 'price per stddev'. To restore its original unit, we
      divide it by the stddev.
    - The intercept is the price at the average input, where the z-score is 0.
      To restore the price at an input of 0, we shift it back from the average
      to 0, removing the price change the slope adds over that distance
      (slope * mean).
    """
    slope = normalizedFunction.slope / stddev
    intercept = normalizedFunction.intercept - (slope * mean)
    return LinearFunction(slope=slope, intercept=intercept)


# # ------------------------------ CORRECTIONS ---------------------------- # #

def interceptCorrection(
    function: LinearFunction,   # f(mileage z-score) = price in €
    zInputs: Sequence[float],   # mileages' z-scores (unitless)
    outputs: Sequence[float],   # raw prices (€)
    learningRate: float,        # step size
) -> float:                     # tmpθ0 (€)
    """
                           1    m-1
    tmpθ0 = learningRate * ─ *  Σ  (estimatePrice(input[i]) - output[i])
                           m    i=0
    Whether the whole line sits too high or too low.
    """
    errors = []
    for input, output in zip(zInputs, outputs, strict=True):
        estimate = estimatePrice(function, input)
        error = calcError(output, estimate)
        errors.append(error)
    return learningRate * calcFmean(errors)


def slopeCorrection(
    function: LinearFunction,   # f(mileage z-score) = price in €
    zInputs: Sequence[float],   # mileages' z-scores (unitless)
    outputs: Sequence[float],   # raw prices (€)
    learningRate: float,        # step size
) -> float:                     # tmpθ1 (€ per z-score unit)
    """
                           1    m-1
    tmpθ1 = learningRate * ─ *  Σ  ((estimatePrice(input[i]) - output[i])
                           m    i=0                                * input[i])
    Whether the line should tilt.
    """
    weightedErrors = []
    for input, output in zip(zInputs, outputs, strict=True):
        estimate = estimatePrice(function, input)
        error = calcError(output, estimate)
        weightedErrors.append(error * input)
    return learningRate * calcFmean(weightedErrors)


# # --------------------------- GRADIENT DESCENT -------------------------- # #

def gradientDescent(
    dataset: DataSet,                       # "km" and "price" columns
    maxIterations: int,                     # Maximum number of iterations
    learningRate: float,                    # Step size
    convergenceTolerance: float = 1e-6,     # Smallest gradient worth a step
) -> tuple[LinearFunction, list[float]]:    # Trained line, costs (€²)
    """
    Starts from f(x) = 0x + 0 and, for each iteration, computes both
    corrections from the same line before updating it:
    - θ0 = θ0 - tmpθ0
    - θ1 = θ1 - tmpθ1
    Inputs are normalized before training and the result denormalized after.
    """
    inputs = dataset.columns["km"]
    outputs = dataset.columns["price"]

    if len(inputs) < 2:
        raise ValueError("the dataset needs at least 2 rows")
    mean = calcFmean(inputs)
    stddev = calcPstdev(inputs, mean)
    if stddev == 0.0:
        raise ValueError("the dataset needs at least 2 different mileages")
    zInputs = normalize(inputs, mean, stddev)

    lr = learningRate
    lf = LinearFunction(slope=0.0, intercept=0.0)
    lfCost = cost(lf, zInputs, outputs)
    costs = [lfCost]
    for _ in range(maxIterations):
        # 1. Traditional Gradient Descent.
        tmpIntercept = interceptCorrection(lf, zInputs, outputs, lr)
        tmpSlope = slopeCorrection(lf, zInputs, outputs, lr)
        candidateLf = LinearFunction(
            slope=lf.slope - tmpSlope,
            intercept=lf.intercept - tmpIntercept,
        )

        # 2. Stop training early once the gradient becomes negligible.
        #    The *Correction functions included lr, so we divide it out.
        gradient = (abs(tmpSlope) + abs(tmpIntercept)) / lr
        if gradient < convergenceTolerance:
            break

        # 3. Dynamically update learning rate.
        candidateLfCost = cost(candidateLf, zInputs, outputs)
        if candidateLfCost < lfCost:
            lf = candidateLf
            lfCost = candidateLfCost
            lr *= 1.05  # Success: grow the rate a bit, keep the candidate.
        else:
            lr /= 2.00  # Failure: shrink the rate fast, drop the candidate.
        costs.append(lfCost)

    return denormalize(lf, mean, stddev), costs
