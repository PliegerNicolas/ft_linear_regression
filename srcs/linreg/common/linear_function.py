from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinearFunction:
    slope: float
    intercept: float

    def __call__(self, x: float) -> float:
        y = (self.slope * x) + self.intercept
        return y
