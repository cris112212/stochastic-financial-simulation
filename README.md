# Stochastic Financial Simulation

Monte Carlo mortgage simulation under three stochastic interest-rate
models.  Generates 30-year amortisation schedules where the annual rate
varies according to:

1. **Box-Muller** — normally distributed rates from a custom LCM-based RNG
2. **KDE + acceptance-rejection** ��� rates sampled from a kernel density
   estimate of historical Portuguese inflation
3. **Markov chain** — inflation paths constrained by a 3-state
   transition model (low / medium / high regimes)

## Repository structure

```
stochastic-financial-simulation/
├─��� rng.py                    LCM pseudo-RNG + Box-Muller transform
├── kde.py                    Epanechnikov KDE + acceptance-rejection sampling
├── markov_chain.py           3-state transition matrix + constrained sampling
├── mortgage_simulation.py    Amortisation engine + comparison of all 3 models
├── data/
│   └── inflation_rates.csv   Historical Portuguese inflation (60 observations)
├── requirements.txt
└── .gitignore
```

## Mathematical background

### Box-Muller transform

Given two independent uniform deviates $U_1, U_2 \sim \mathcal{U}(0,1)$
(generated via the Unix Linear Congruential Method), produce two
independent standard normals:

$$Z_1 = \sqrt{-2\ln U_1}\,\cos(2\pi U_2), \qquad Z_2 = \sqrt{-2\ln U_1}\,\sin(2\pi U_2)$$

Scale to target distribution: $X = \mu + \sigma Z$.

### Kernel density estimation

The density of historical inflation is estimated with the **Epanechnikov
(parabolic) kernel**:

$$\hat{f}(x) = \frac{1}{nh}\sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right), \qquad K(u) = \tfrac{3}{4}(1-u^2)\,\mathbf{1}_{|u|<1}$$

New deviates are drawn via **acceptance-rejection sampling** under the
KDE envelope.

### Markov chain model

Inflation density is partitioned into three zones.  A $3\times3$
transition matrix $\mathbf{P}$ is estimated from Monte Carlo zone
transitions:

$$P_{ij} = \Pr(\text{zone}_{t+1} = j \mid \text{zone}_t = i)$$

New inflation paths respect these transition probabilities, producing
more realistic year-to-year dynamics.

### Amortisation

Annual mortgage payments are computed from a present-value annuity
factor that adjusts each year as the interest rate changes:

$$\text{Payment}_t = \frac{C_t}{\sum_{p=t}^{T}\left(\frac{1}{1+r_p}\right)^{p-t+1}}$$

where $C_t$ is the outstanding capital and $r_p = \text{inflation}_p + \text{spread}$.

## Results (sample run)

| Model | Total paid | Total interest | Final balance |
|-------|-----------|---------------|---------------|
| Box-Muller N(3 %, 1 %) | ~134 000 | ~34 000 | ≈ 0 |
| KDE (historical) | varies | varies | ≈ 0 |
| Markov chain | varies | varies | ≈ 0 |

The Markov model produces the most realistic payment trajectories by
capturing regime-switching behaviour in inflation.

## Tech stack

- **Python 3.8+**
- NumPy, Matplotlib
- No financial or statistics libraries — all methods implemented from scratch

## How to run

```bash
pip install -r requirements.txt

# Run the full comparison of all three models
python mortgage_simulation.py

# Individual modules
python rng.py               # Box-Muller demo
python kde.py               # KDE plot + sampling
python markov_chain.py      # Transition matrix estimation
```
