# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Mortgage amortisation simulation under stochastic interest rates.

Simulates a 30-year fixed-principal mortgage where the interest rate
varies each year according to one of three models:

    1. Box-Muller normal deviates (``rng.box_muller``)
    2. KDE acceptance-rejection sampling from historical inflation
    3. Markov-chain constrained inflation sampling

Each model generates 30 annual interest rates, which are then used to
compute the amortisation schedule (payment, interest, principal, and
remaining capital per year).
"""

import numpy as np

from rng import box_muller
from kde import load_inflation, kde_estimate, sample_from_kde
from markov_chain import estimate_transition_matrix, sample_markov_inflation


# --------------------------------------------------------------------------- #
#  Amortisation schedule
# --------------------------------------------------------------------------- #

def amortisation_schedule(principal, annual_rates, spread=0.02):
    """Compute a full mortgage amortisation table.

    Parameters
    ----------
    principal : float
        Initial loan amount.
    annual_rates : array-like
        Interest rate for each year (as a decimal, e.g. 0.03 = 3 %).
    spread : float
        Bank spread added to the base rate.

    Returns
    -------
    list[dict]
        One dict per year with keys: ``year``, ``rate``, ``interest``,
        ``payment``, ``amortisation``, ``remaining``.
    """
    rates = [r + spread for r in annual_rates]
    n = len(rates)
    balance = principal
    schedule = []

    for i in range(n):
        interest = rates[i] * balance

        # Present-value annuity factor for remaining term
        denominator = sum(
            (1 / (1 + rates[p])) ** (p - i + 1) for p in range(i, n)
        )
        payment = balance / denominator if denominator != 0 else balance
        amort = payment - interest
        balance -= amort

        schedule.append({
            "year": i + 1,
            "rate": rates[i],
            "interest": interest,
            "payment": payment,
            "amortisation": amort,
            "remaining": max(balance, 0),
        })

    return schedule


def print_schedule(schedule, title="Amortisation Schedule"):
    """Pretty-print an amortisation table."""
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")
    print(f"  {'Year':>4}  {'Rate':>8}  {'Payment':>12}  {'Interest':>12}  {'Remaining':>14}")
    print(f"  {'-'*4}  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*14}")
    for row in schedule:
        print(
            f"  {row['year']:4d}  {row['rate']:8.4f}  "
            f"{row['payment']:12.2f}  {row['interest']:12.2f}  "
            f"{row['remaining']:14.2f}"
        )
    final = schedule[-1]["remaining"]
    print(f"\n  Final balance: {final:.2f}")


# --------------------------------------------------------------------------- #
#  Main — run all three models
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    PRINCIPAL = 100_000
    YEARS = 30

    # ── Model 1: Box-Muller normal rates ──────────────────────────────────
    print("\n" + "#" * 72)
    print("  MODEL 1 — Box-Muller Normal Interest Rates")
    print("  N(mu=3%, sigma=1%)")
    print("#" * 72)
    rates_bm = box_muller(YEARS, mu=0.03, sigma=0.01)
    schedule_bm = amortisation_schedule(PRINCIPAL, rates_bm)
    print_schedule(schedule_bm, "Box-Muller N(0.03, 0.01)")

    # ── Model 2: KDE acceptance-rejection ─────────────────────────────────
    print("\n" + "#" * 72)
    print("  MODEL 2 — KDE Acceptance-Rejection (historical inflation)")
    print("#" * 72)
    inflation = load_inflation()
    h = 1.0
    xx, yy = kde_estimate(inflation, h)
    rates_kde = np.array(sample_from_kde(inflation, h, xx, yy, n_samples=YEARS)) / 100
    schedule_kde = amortisation_schedule(PRINCIPAL, rates_kde)
    print_schedule(schedule_kde, "KDE Sampled Inflation")

    # ── Model 3: Markov-chain constrained ─────────────────────────────────
    print("\n" + "#" * 72)
    print("  MODEL 3 — Markov-Chain Constrained Inflation")
    print("#" * 72)
    T = estimate_transition_matrix(inflation, h)
    rates_mc = sample_markov_inflation(inflation, h, T, n_years=YEARS, n_simulations=100) / 100
    schedule_mc = amortisation_schedule(PRINCIPAL, rates_mc)
    print_schedule(schedule_mc, "Markov-Chain Inflation")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  SUMMARY")
    print("=" * 72)
    for name, sch in [("Box-Muller", schedule_bm), ("KDE", schedule_kde), ("Markov", schedule_mc)]:
        total_paid = sum(r["payment"] for r in sch)
        total_interest = sum(r["interest"] for r in sch)
        print(f"  {name:12s}  total paid: {total_paid:12,.2f}  total interest: {total_interest:12,.2f}")
