from linreg.statistics.deviation import deviation as calc_deviation


def zscore(value: float, mean: float, stddev: float) -> float:
    deviation = calc_deviation(value, mean)
    score = deviation / stddev
    return score
