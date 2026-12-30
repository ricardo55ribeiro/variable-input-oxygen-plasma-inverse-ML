"""Plot the species and noise comparisons from evaluate.py."""

import csv
import os

from src.pic1 import REF, RESULTS, SPECIES, data, features

os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from src.metrics import measurements
from src.shared import Shared

BLUE, GREEN, ORANGE = "#1768A5", "#00796C", "#BD4F15"
plt.rcParams.update({
    "font.size": 11, "axes.titleweight": "bold", "axes.titlepad": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#99ABB7", "text.color": "#142F47",
    "axes.labelcolor": "#142F47", "axes.titlecolor": "#142F47",
    "xtick.color": "#244563", "ytick.color": "#244563",
    "legend.frameon": False, "pdf.fonttype": 42,
})


def read_table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


def comparison(rows, summary):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.65))
    fig.subplots_adjust(left=.085, right=.98, bottom=.16, top=.86, wspace=.28)
    for ax in (left, right):
        ax.grid(axis="y", color="#DFE7EF")
        ax.set_axisbelow(True)

    left.set_title("Clean densities")
    left.set_yscale("log")
    rng = np.random.default_rng(42)
    for size in range(2, 12):
        mse = [float(r["mean_mse"]) for r in rows if int(r["n_species"]) == size]
        x = size + rng.uniform(-.19, .19, len(mse)) if len(mse) > 1 else [size]
        left.scatter(x, mse, s=12, color=BLUE, alpha=.36, lw=0,
                     label="Individual sets" if size == 2 else None)
        left.plot(size, np.mean(mse), "D", color=ORANGE, ms=6,
                  label="Mean MSE" if size == 2 else None)
    left.set(xlabel="Number of species", ylabel="Scaled test MSE", xticks=range(2, 12))
    left.legend(loc="upper right")

    right.set_title("Four species with noisy densities")
    noisy = [r for r in summary if int(r["n_species"]) == 4 and float(r["noise_pct"]) > 0]
    x = [float(r["noise_pct"]) for r in noisy]
    right.set_xscale("log")
    right.minorticks_off()
    for key, name, style, color in (
        ("mean_abs_pct", "All 330 sets", "o-", BLUE),
        ("selected_mean_abs_pct", "Validation choice", "s--", GREEN),
    ):
        right.plot(x, [float(r[key]) for r in noisy], style, lw=2, color=color, label=name)
    right.set(xticks=x, xticklabels=[f"{sigma:g}" for sigma in x],
              xlabel="Relative density noise (%)", ylabel="Mean absolute percentage error (%)",
              ylim=(0, 30))
    right.legend(loc="upper left")
    save(fig, "species_and_noise")


def predictions(summary):
    sigma = 0.005
    choice = next(r for r in summary if int(r["n_species"]) == 4
                  and float(r["noise_pct"]) == sigma * 100)
    mask = tuple(SPECIES.index(s) for s in choice["selected_species"].split(" + "))
    x, y = data(test=True)
    observed = measurements(x, sigma, 20, 7901)
    pred = Shared.from_pic1().predict(observed[:, features(mask)], mask, sigma)
    truth = np.tile(y, (20, 1))

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.25))
    fig.subplots_adjust(left=.07, right=.985, bottom=.16, top=.8, wspace=.24)
    for j, ax in enumerate(axes):
        color = (BLUE, GREEN, ORANGE)[j]
        ax.scatter(truth[:, j] / REF[j], pred[:, j] / REF[j], color=color, s=8, alpha=.3, lw=0)
        ax.plot([.5, 2], [.5, 2], "--", color="#142F47", lw=1)
        ticks = [.5, 1, 1.5, 2]
        ax.set(aspect="equal", xlim=(.46, 2.04), ylim=(.46, 2.04), xticks=ticks, yticks=ticks)
        mape = np.mean(abs(pred[:, j] / truth[:, j] - 1)) * 100
        ax.set_title(f"$K_{j + 1}$    {mape:.2f}% MAPE")
    axes[0].set_ylabel("Predicted / reference")
    axes[1].set_xlabel("True rate / reference")
    save(fig, "predictions")


def main():
    try:
        summary = read_table("noise_summary.csv")
        rows = read_table("all_subsets.csv")
    except FileNotFoundError:
        raise SystemExit("Run python evaluate.py before plotting the results.") from None
    comparison(rows, summary)
    predictions(summary)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
