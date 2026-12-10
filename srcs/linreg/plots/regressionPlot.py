from pathlib import Path

import matplotlib.pyplot as plt

from linreg.common.dataset import DataSet
from linreg.common.model import LinearRegressionModel


def regressionPlot(
    path: str,
    dataset: DataSet,
    model: LinearRegressionModel,
) -> None:
    figure, axis = plt.subplots(layout="tight")
    figure.set_size_inches(10, 10)

    fn = model.function
    mileages = dataset.columns["km"]
    prices = dataset.columns["price"]

    axis.scatter(
        x=mileages,
        y=prices,
        s=60,
        color="tab:cyan",
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
        label="dataset",
    )

    axis.axline(
        xy1=(0, fn.intercept),
        slope=fn.slope,
        color="tab:purple",
        linewidth=1.5,
        label="model",
    )

    axis.set_title("Car price per mileage")
    axis.set_xlabel("mileage (km)")
    axis.set_ylabel("price (euro)")
    axis.legend()
    axis.grid()

    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
    finally:
        plt.close(figure)
