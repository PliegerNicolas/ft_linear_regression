from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt


def costPlot(
    path: str,
    costs: Sequence[float],
) -> None:
    figure, axis = plt.subplots(layout="tight")
    figure.set_size_inches(10, 10)

    iterations = range(len(costs))

    axis.plot(
        iterations,
        costs,
        color="tab:purple",
        linewidth=1.5,
        marker="o",
        markersize=4,
        label="cost per iteration",
    )
    axis.scatter(
        x=[iterations[-1]],
        y=[costs[-1]],
        s=60,
        color="tab:cyan",
        edgecolors="white",
        linewidth=0.5,
        zorder=3,
        label=f"model (cost = {costs[-1]:.2f} euro²)",
    )

    axis.set_title("Cost per training iteration")
    axis.set_xlabel("iteration")
    axis.set_ylabel("cost, MSE (euro²)")
    axis.set_yscale("log")
    axis.legend()
    axis.grid(which="both")

    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
    finally:
        plt.close(figure)
