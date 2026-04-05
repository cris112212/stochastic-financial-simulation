# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Random number generation — LCM uniform and Box-Muller normal deviates.

Implements pseudo-random number generation from first principles,
without relying on library RNG.

Methods
-------
unix_lcm : Linear Congruential Method (Unix parameters)
box_muller : Transform pairs of uniform deviates into normal deviates
"""

import numpy as np


# --------------------------------------------------------------------------- #
#  Linear Congruential Method (Unix variant)
# --------------------------------------------------------------------------- #

def unix_lcm(n, seed=2003, a=1103515245, c=12345, m=2**31):
    """Generate *n* uniform pseudo-random numbers in (0, 1).

    Uses the Unix Linear Congruential Method:
        X_{k+1} = (a * X_k + c) mod m

    Parameters
    ----------
    n : int
        Number of deviates to generate.
    seed : int
        Initial state X_0.

    Returns
    -------
    ndarray of shape (n,)
        Values in the open interval (0, 1).
    """
    x = seed
    values = np.empty(n)
    for i in range(n):
        x = (a * x + c) % m
        values[i] = x / m
    return values


# --------------------------------------------------------------------------- #
#  Box-Muller Transform
# --------------------------------------------------------------------------- #

def box_muller(n, mu=0.0, sigma=1.0, seed1=2003, seed2=2010):
    """Generate *n* normally distributed deviates via Box-Muller.

    Takes pairs of independent U(0,1) deviates (from the LCM) and
    transforms them into N(mu, sigma^2) deviates:

        Z1 = sqrt(-2 ln U1) * cos(2 pi U2)
        Z2 = sqrt(-2 ln U1) * sin(2 pi U2)
        X  = mu + sigma * Z

    Parameters
    ----------
    n : int
        Number of deviates to generate.
    mu, sigma : float
        Mean and standard deviation of the target distribution.
    seed1, seed2 : int
        Seeds for the two independent LCM streams.

    Returns
    -------
    ndarray of shape (n,)
    """
    # We need ceil(n/2) pairs
    k = (n + 1) // 2
    u1 = unix_lcm(k, seed=seed1)
    u2 = unix_lcm(k, seed=seed2)

    # Avoid log(0)
    u1 = np.clip(u1, 1e-10, 1 - 1e-10)

    z1 = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    z2 = np.sqrt(-2 * np.log(u1)) * np.sin(2 * np.pi * u2)

    # Interleave the two streams and truncate to n
    result = np.empty(2 * k)
    result[0::2] = z1
    result[1::2] = z2
    return mu + sigma * result[:n]


# --------------------------------------------------------------------------- #
#  Demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    rates = box_muller(30, mu=0.03, sigma=0.01)
    print("30 normally distributed interest-rate deviates (Box-Muller):")
    print(f"  mean  = {rates.mean():.6f}  (target: 0.03)")
    print(f"  stdev = {rates.std():.6f}  (target: 0.01)")
    print(f"  values: {np.round(rates, 5)}")
