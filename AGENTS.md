# Intensity Gamma CDS Replication — Agent Memory

## Project Overview
Replication of the Joshi-Stacey Intensity Gamma model for single-name CDS curve calibration
and portfolio credit tranche pricing. Four experiments are implemented.

## Repository Structure
```
repo/
├── data/               # Synthetic CDS data generation
├── src/                # Core model implementations
│   ├── data_loader.py          # CDS data ingestion and synthetic generation
│   ├── cds_bootstrap.py        # Hazard-rate bootstrap of survival curves
│   ├── intensity_gamma.py      # Laplace-transform interval survival formula
│   ├── calibrate_single_name.py # Interval-by-interval scalar root solve
│   ├── validation.py           # Calibration checks and invariance tests
│   ├── market_conventions.py   # Tranche contract definitions
│   ├── gaussian_bc.py          # Gaussian copula base-correlation conversion
│   ├── portfolio_loss_mc.py    # Monte Carlo tranche pricing
│   ├── gamma_subordinator.py   # Gamma process path simulation
│   └── control_variate.py      # Approximate control variate for variance reduction
├── exp/                # Experiment scripts
│   ├── exp_1_single_name.py    # Single-name CDS curve replication
│   ├── exp_2_tranche_smile.py  # 5Y tranche smile calibration
│   ├── exp_3_term_structure.py # Cross-maturity base-correlation term structure
│   └── exp_4_tractability.py  # Computational tractability study
├── tests/              # pytest tests
├── results/            # Artifacts and RESULTS.md
└── README.md
```

## Key Mathematical Formulas

### Interval Survival Formula (Intensity Gamma)
For piecewise-constant intensity c on interval [T_{k-1}, T_k] with Delta = T_k - T_{k-1}:
```
E[exp(-c*(I_{T_k} - I_{T_{k-1}}))] = exp(-a*c*Delta) * prod_j (1 + c/lambda_j)^(-gamma_j*Delta)
```
where I_t = a*t + sum_j G_t^(j), G_t^(j) ~ Gamma(gamma_j*t, lambda_j).

### Scale Redundancy
Setting a=1 is the canonical normalization. Rescaling (a, lambda_j, c_i) consistently
leaves survival probabilities unchanged.

### CDS Bootstrap
Simple hazard-rate bootstrap: Q(T) = exp(-h*T) for flat hazard, or piecewise-constant
hazard rates h_k on intervals [T_{k-1}, T_k].

## Implementation Notes
- QuantLib is NOT available; use custom CDS bootstrap
- numba 0.65.0 is available for JIT compilation
- scipy.optimize.brentq is used for scalar root finding
- scipy.stats.qmc.Sobol for quasi-random Monte Carlo
- No specialized Intensity Gamma library exists; all model code is custom

## Assumptions Logged
- Pricing date: synthetic (2024-01-15)
- Recovery rate: 40% flat for all names
- Discount curve: flat 5% continuously compounded
- Portfolio: 125-name synthetic CDX-like basket
- CDS pillars: 1Y, 3Y, 5Y, 10Y
- Tranche detachments: 3%, 6%, 9%, 12%, 22% (CDX standard)
- Business-time parameters: a=1 (normalized)

## Testing
Run all tests: `pytest tests/ -v`
Run experiments: `python exp/exp_1_single_name.py` etc.
