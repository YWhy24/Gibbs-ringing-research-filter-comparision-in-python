"""Run the original experiments without a GUI or MATLAB."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gibbs import (NAMES, g_filter, l0_epsilon, metrics_calculation,
                   metrics_normalization, ppi, reconstruct, truncate)
from studies import EPS, F, GROUPS, S, SIGMAS, X, section3, study


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def createfigure(x, curves, xlabel="Cutoff frequency (Hz)", ylabel="Inlier count"):
    """Overlay labelled series, including imported comparisons of 18 methods."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, y in curves.items():
        ax.plot(x, y, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=8, ncol=2 if len(curves) > 7 else 1)
    return fig


def first(out):
    spec = truncate(S, 60)
    baseline = reconstruct(spec)
    # MATLAB orders complex numbers by modulus, then phase.
    error = X - baseline
    mid = np.lexsort((np.angle(error), abs(error)))[199:201]
    eps = abs(error[mid].mean()) if error.imag.any() else abs(np.median(error.real))
    ys = g_filter(spec, SIGMAS)
    counts = l0_epsilon(X, ys, eps, magnitude=True)
    raw = np.array([metrics_calculation(X, y, baseline) for y in ys])
    scaled = metrics_normalization(X, spec, raw)
    for name, data in [("raw", raw), ("normalized", scaled)]:
        rows = [dict(sigma=s, epsilon=eps, inliers=c, **dict(zip(NAMES, r.real)),
                     psr_imag=r[-1].imag) for s, c, r in zip(SIGMAS, counts, data)]
        table(out / f"first_{name}.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, zoom in zip(axes[0], (False, True)):
        ax.plot(F, X, "--", label="Pulse")
        ax.plot(F, abs(baseline) if zoom else baseline.real, label="Fourier")
        ax.set(xlabel="Time (s)", ylabel="Magnitude" if zoom else "Amplitude")
        if zoom:
            ax.set_xlim(1.3, 2.7)
        ax.legend()
    axes[1, 0].plot(SIGMAS, scaled[:, 4].real)
    axes[1, 0].set(xlabel="Gaussian sigma (bins)", ylabel="Normalized beta")
    ax = axes[1, 1]
    ax.plot(SIGMAS, counts)
    ax.set(xlabel="Gaussian sigma (bins)", ylabel="Inliers")
    right = ax.twinx()
    right.plot(SIGMAS, raw[:, 10].real, "--", color="tab:red")
    right.set_ylabel("PPI", color="tab:red")
    save(fig, out / "first.png")


def second(out, thresholds):
    rows = []
    for t in thresholds:
        spec = truncate(S, t)
        ys = g_filter(spec, SIGMAS)
        counts = l0_epsilon(X, ys, EPS)
        ratios = ppi(ys, reconstruct(spec))
        rows.append(dict(frequency=(200-t)/20, threshold=t, epsilon=EPS,
                         inlier_sigma=np.median(SIGMAS[counts == counts.max()]),
                         ppi_sigma=SIGMAS[np.nanargmax(ratios)]))
    table(out / "second.csv", rows)
    curves = {k: [r[k] for r in rows] for k in ("inlier_sigma", "ppi_sigma")}
    save(createfigure([r["frequency"] for r in rows], curves, ylabel="Gaussian sigma"),
         out / "second.png")


def third(out):
    curves = section3()
    table(out / "third.csv", [dict(frequency=f, **{k: w[i] for k, w in curves.items()})
                              for i, f in enumerate(F)])
    fig = createfigure(F, curves, "Frequency (Hz)", "Gain")
    for x in (-4, 4):
        fig.axes[0].axvline(x, linestyle=":", color="grey")
    save(fig, out / "third.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", default="all",
                        choices=("all", "first", "second", "third", *GROUPS))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Sample 5 of 199 thresholds")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    thresholds = (199, 150, 120, 60, 1) if args.quick else range(199, 0, -1)
    for name in ("first", "second", "third", *GROUPS):
        if args.study not in ("all", name):
            continue
        print(name, flush=True)
        if name == "first":
            first(out)
        elif name == "second":
            second(out, thresholds)
        elif name == "third":
            third(out)
        else:
            rows = list(study(name, thresholds))
            table(out / f"{name}.csv", rows)
            keys = list(rows[0])[3:]
            if "search" in keys:
                keys = keys[keys.index("search"):]
            curves = {k: [r[k] for r in rows] for k in keys}
            fig = createfigure([r["frequency"] for r in rows], curves)
            fig.axes[0].set_title(name.replace("_", " & ").title())
            save(fig, out / f"{name}.png")


if __name__ == "__main__":
    main()
