# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Markov-chain inflation model — state-dependent interest rate generation.

Categorises inflation into three regimes (low / medium / high) and builds
a transition matrix from historical data.  New inflation paths are then
sampled using the KDE acceptance-rejection method constrained by the
Markov transitions.
"""

import random
import numpy as np

from kde import load_inflation, kde_estimate, kde_evaluate


# --------------------------------------------------------------------------- #
#  Transition matrix estimation
# --------------------------------------------------------------------------- #

def estimate_transition_matrix(data, h, n_simulations=10000):
    """Estimate a 3-state Markov transition matrix from KDE density zones.

    The KDE density is partitioned into three zones:
        - Zone 0 (low)    : density < threshold_1
        - Zone 1 (medium) : threshold_1 <= density < threshold_2
        - Zone 2 (high)   : density >= threshold_2

    Thresholds are set at 0.06 and 0.12 of the maximum KDE height.

    Parameters
    ----------
    data : list[float]
        Historical inflation rates.
    h : float
        KDE bandwidth.
    n_simulations : int
        Monte Carlo iterations for estimating transitions.

    Returns
    -------
    ndarray of shape (3, 3)
        Row-stochastic transition matrix.
    """
    xx, yy = kde_estimate(data, h)
    y_max = float(np.max(yy))
    y1, y2 = 0.06, 0.12  # zone boundaries

    # Count transitions between zones
    counts = np.zeros((3, 3))
    x_min, x_max = float(xx[0]), float(xx[-1])

    prev_zone = None
    for _ in range(n_simulations):
        tx = random.uniform(x_min, x_max)
        ty = random.uniform(0, y_max)
        if ty < kde_evaluate(data, h, tx):
            if ty < y1:
                zone = 0
            elif ty < y2:
                zone = 1
            else:
                zone = 2

            if prev_zone is not None:
                counts[prev_zone][zone] += 1
            prev_zone = zone

    # Normalise rows
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    return counts / row_sums


# --------------------------------------------------------------------------- #
#  Markov-constrained sampling
# --------------------------------------------------------------------------- #

def sample_markov_inflation(data, h, transition_matrix, n_years=30, n_simulations=100):
    """Sample inflation paths constrained by the Markov transition model.

    Runs *n_simulations* independent 30-year paths and returns the mean
    inflation rate for each year.

    Parameters
    ----------
    data : list[float]
        Historical inflation rates for KDE.
    h : float
        KDE bandwidth.
    transition_matrix : ndarray (3, 3)
        Row-stochastic transition probabilities.
    n_years : int
        Loan horizon.
    n_simulations : int
        Number of Monte Carlo paths.

    Returns
    -------
    ndarray of shape (n_years,)
        Mean inflation rate per year across all simulations.
    """
    xx, yy = kde_estimate(data, h)
    y_max = float(np.max(yy))
    y1, y2 = 0.06, 0.12
    x_min, x_max = float(xx[0]), float(xx[-1])

    all_paths = []

    for _ in range(n_simulations):
        path = []
        prev_zone = 0

        while len(path) < n_years:
            tx = random.uniform(x_min, x_max)
            ty = random.uniform(0, y_max)
            if ty < kde_evaluate(data, h, tx):
                # Determine candidate zone
                if ty < y1:
                    zone = 0
                elif ty < y2:
                    zone = 1
                else:
                    zone = 2

                # Accept based on transition probability
                if random.random() < transition_matrix[prev_zone][zone]:
                    path.append(tx)
                    prev_zone = zone

        all_paths.append(path)

    return np.mean(all_paths, axis=0)


# --------------------------------------------------------------------------- #
#  Demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    data = load_inflation()
    h = 1.0

    print("Estimating Markov transition matrix...")
    T = estimate_transition_matrix(data, h)
    print("\nTransition matrix (low / medium / high):")
    for i, label in enumerate(["Low   ", "Medium", "High  "]):
        print(f"  {label}: [{T[i][0]:.3f}  {T[i][1]:.3f}  {T[i][2]:.3f}]")

    print("\nSampling 30-year inflation paths (100 simulations)...")
    mean_rates = sample_markov_inflation(data, h, T)
    print(f"\nMean inflation per year:")
    for i, rate in enumerate(mean_rates):
        print(f"  Year {i+1:2d}: {rate:.3f} %")
    print(f"\n  Overall mean: {np.mean(mean_rates):.3f} %")
    print(f"  Std dev     : {np.std(mean_rates):.3f} %")
