# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Kernel density estimation with acceptance-rejection sampling.

Estimates the probability density of historical inflation rates using a
parabolic (Epanechnikov) kernel, then generates new inflation-rate
deviates via the acceptance-rejection method.
"""

import os
import csv
import random
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
#  Parabolic (Epanechnikov) kernel
# --------------------------------------------------------------------------- #

def epanechnikov_kernel(x0, h, x):
    """Evaluate the Epanechnikov kernel centred at *x0* with bandwidth *h*."""
    u = (x - x0) / h
    if abs(u) < 1:
        return 0.75 * (1 - u**2) / h
    return 0.0


def kde_estimate(data, h, n_points=10000):
    """Kernel density estimate over the support of *data*.

    Parameters
    ----------
    data : array-like
        Observed sample.
    h : float
        Bandwidth (smoothing parameter).
    n_points : int
        Number of evaluation points.

    Returns
    -------
    xx : ndarray
        Evaluation grid.
    yy : ndarray
        Estimated density values.
    """
    x_min, x_max = min(data) - h, max(data) + h
    xx = np.linspace(x_min, x_max, n_points)
    yy = np.zeros_like(xx)

    for xi in data:
        yy += np.array([epanechnikov_kernel(xi, h, x) for x in xx])

    yy /= len(data)
    return xx, yy


def kde_evaluate(data, h, x):
    """Point evaluation of the KDE at a single value *x*."""
    total = sum(epanechnikov_kernel(xi, h, x) for xi in data)
    return total / len(data)


# --------------------------------------------------------------------------- #
#  Acceptance-rejection sampling
# --------------------------------------------------------------------------- #

def sample_from_kde(data, h, xx, yy, n_samples=30):
    """Generate deviates from the estimated density via acceptance-rejection.

    Parameters
    ----------
    data : array-like
        Original sample (used for point KDE evaluation).
    h : float
        Bandwidth.
    xx, yy : ndarray
        Pre-computed KDE grid (used for support and ceiling).
    n_samples : int
        Number of deviates to generate.

    Returns
    -------
    list[float]
        Sampled values.
    """
    y_max = float(np.max(yy))
    x_min, x_max = float(xx[0]), float(xx[-1])
    samples = []

    while len(samples) < n_samples:
        tx = random.uniform(x_min, x_max)
        ty = random.uniform(0, y_max)
        if ty < kde_evaluate(data, h, tx):
            samples.append(tx)

    return samples


# --------------------------------------------------------------------------- #
#  Load inflation data
# --------------------------------------------------------------------------- #

def load_inflation(path=None):
    """Load historical inflation rates from CSV.

    Default path: ``data/inflation_rates.csv`` relative to this file.
    """
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "data", "inflation_rates.csv")

    with open(path) as f:
        return [float(row[0]) for row in csv.reader(f)]


# --------------------------------------------------------------------------- #
#  Demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    data = load_inflation()
    h = 1.0
    xx, yy = kde_estimate(data, h)

    print(f"Loaded {len(data)} historical inflation rates")
    print(f"KDE bandwidth h = {h}")

    # Sample 30 inflation deviates
    samples = sample_from_kde(data, h, xx, yy, n_samples=30)
    print(f"\n30 sampled inflation rates:")
    print(f"  mean  = {np.mean(samples):.3f}")
    print(f"  stdev = {np.std(samples):.3f}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.fill_between(xx, yy, alpha=0.3, color="steelblue")
    plt.plot(xx, yy, linewidth=2, color="steelblue", label="KDE estimate")
    plt.scatter(samples, [0] * len(samples), marker="|", color="red", s=100, label="Samples")
    plt.xlabel("Inflation rate (%)")
    plt.ylabel("Density")
    plt.title("Kernel Density Estimation of Historical Inflation")
    plt.legend()
    plt.tight_layout()
    plt.savefig("kde_inflation.png", dpi=150)
    plt.show()
