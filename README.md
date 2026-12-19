# Monte Carlo Option Pricing

[![Pricing tests](https://github.com/SelinaHQ/Monte-Carlo-Option-Pricing/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SelinaHQ/Monte-Carlo-Option-Pricing/actions/workflows/tests.yml)

Python notebook studying European and discretely monitored arithmetic Asian call pricing under risk-neutral geometric Brownian motion.

## Methods
- Black–Scholes benchmarks and Monte Carlo convergence
- Antithetic and control variates with independent pilot samples
- Finite-difference Greeks with common random numbers and step-size sensitivity
- Geometric Asian control variate, statistical diagnostics and model validation

## Key results

- Standard Monte Carlo convergence: log–log RMSE slope **−0.5071** (OLS SE 0.0050), with an approximate 95% t-based confidence interval of [−0.5192, −0.4950] (6 degrees of freedom), consistent with the theoretical −0.5.
- European pricing: 4,500 repeated pricing experiments and 166.5 million payoff evaluations across three budgets. At 100,000 payoff evaluations per experiment:

| Method | RMSE | Variance reduction | Variance efficiency | Time-adjusted efficiency |
|---|---:|---:|---:|---:|
| Standard MC | 0.0455 | — | 1.00× | 1.00× |
| Antithetic | 0.0329 | 47.54% | 1.91× | 2.11× |
| Control variates | 0.0180 | 84.50% | 6.45× | 4.10× |

- Greeks: common random numbers reduce finite-difference noise; the lowest empirical RMSE among the tested step sizes occurs at h = 2 for Delta and h = 5 for Gamma, conditional on the experiment settings. For CRN-based Gamma, small-step variance scales approximately as 1/h (empirical log–log slope −0.929), while central finite-difference truncation bias is of order h², producing an interior RMSE minimum.
- Arithmetic Asian calls: geometric control variates reduce empirical variance by **approximately 99.9%** over 500 repetitions per method at 20,000 paths per repetition; time-adjusted efficiency was approximately 990× on the recorded run (hardware- and timing-dependent). Equal path counts do not imply equal payoff counts.
- Validation: **31/31** checks passed; an additional seven parameter configurations were evaluated across three European estimators, with all 21 absolute Z-scores below 1.2. Across the tested spot-price scenarios, antithetic variates were substantially more effective for in-the-money calls (S = 120: SE fell from 0.0711 to 0.0277) than out-of-the-money calls (S = 80: SE fell from 0.0188 to 0.0178).

### Convergence

![Monte Carlo convergence](figures/convergence.png)

### Gamma bias–variance trade-off

![Gamma bias–variance trade-off](figures/gamma_bias_variance.png)

The antithetic estimator uses half as many independent normal draws at a fixed payoff budget, which may help explain its observed time-adjusted efficiency exceeding its variance efficiency.

## Run locally
Using Python 3.13, create a virtual environment, install `pip install -r requirements.txt`, open `option_pricing.ipynb` and run all cells in order. Full experiments may take several minutes. Fixed random seeds support reproducibility; runtime measurements depend on hardware.

## Interpretation
European methods are compared at equal payoff budgets; Asian methods use equal path counts, with two payoffs per control-variate path. Core pricing timings exclude diagnostic correlations but include pilot estimation and confidence intervals. The notebook includes saved results and conclusions. Timing ratios are hardware-dependent, not guaranteed speedups. The model assumes constant volatility and interest rates; it is not calibrated to market data.

## Running the modular version

The original experiments and discussion are in `option_pricing.ipynb`. Keep the notebook in the same folder as `mc_pricing.py`, which implements pricing, variance reduction, path simulation and Greeks. For a quick example:

```python
from mc_pricing import control_variate_mc_price

result = control_variate_mc_price(100, 100, 1, 0.05, 0.2, 100_000, seed=42)
print(result["Price"], result["Standard Error"])
```

The model requires positive spot, strike, maturity and volatility. Zero-time and deterministic limits are outside this implementation. Estimators need at least two independent samples to report a standard error. Antithetic sampling requires an even budget of at least four. Control variates also require at least two pilot and two main observations.

If the estimated standard error is zero, both confidence limits are returned as `NaN`. For example, a deep out-of-the-money call may have no positive payoffs in a finite sample even though its true price is positive. Correlations are also `NaN` when either sample is constant.

### Tests

In a clean Python 3.13 environment, run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The notebook and tests use Python 3.13 with the same five pinned dependencies. For interactive use, select this environment as the kernel in a notebook editor.

The fixed-seed tests compare estimates with analytical benchmarks within four estimated standard errors. They catch regressions but cannot prove unbiasedness. Repeated experiments and timing comparisons remain in the notebook. The workflow runs only the fast tests on pushes and pull requests.
