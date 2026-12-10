from linreg.statistics.deviation import deviation as calcDeviation


def zscore(value: float, mean: float, stddev: float) -> float:
    deviation = calcDeviation(value, mean)
    score = deviation / stddev
    return score
