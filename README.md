# Intensity Gamma CDS Curve Replication

Replication of the Joshi-Stacey **Intensity Gamma** model for single-name CDS
curve calibration and portfolio credit tranche pricing.

## Overview

This repository implements four experiments from the Intensity Gamma framework:

| Experiment | Description |
|-----------|-------------|
| **Exp 1** | Single-name CDS curve replication — interval-by-interval scalar calibration |
| **Exp 2** | 5Y index tranche smile calibration — 1-gamma vs 2-gamma specifications |
| **Exp 3** | Cross-maturity base-correlation term structure under fixed 5Y parameters |
| **Exp 4** | Computational tractability and variance-reduction study |

## Model

The common business-time process is:

```
I_t = a*t + sum_{j=1}^n G_t^(j)
```

where `G_t^(j)` is a gamma process with increment law:
```
G_{t+s}^(j) - G_s^(j) ~ Gamma(gamma_j * t, lambda_j)
```

The interval survival formula (Laplace transform):
```
E[exp(-c * (I_{T_k} - I_{T_{k-1}}))]
    = exp(-a * c * Delta) * prod_j (1 + c/lambda_j)^(-gamma_j * Delta)
```

## Repository Structure

```
repo/
├── data/               # Data loading and storage
├── src/                # Core implementations
│   ├── data_loader.py          # Synthetic CDS data generation
│   ├── cds_bootstrap.py        # Hazard-rate survival curve bootstrap
│   ├── intensity_gamma.py      # Laplace-transform interval survival
│   ├── calibrate_single_name.py # Interval-by-interval root solve
│   ├── validation.py           # Calibration validation checks
│   ├── market_conventions.py   # CDX tranche definitions
│   ├── gaussian_bc.py          # Gaussian copula base-correlation engine
│   ├── portfolio_loss_mc.py    # Monte Carlo tranche pricing
│   ├── gamma_subordinator.py   # Gamma process path simulation
│   └── control_variate.py      # Approximate control variate
├── exp/                # Experiment scripts
│   ├── exp_1_single_name.py
│   ├── exp_2_tranche_smile.py
│   ├── exp_3_term_structure.py
│   └── exp_4_tractability.py
├── tests/              # pytest tests
├── results/            # Artifacts and RESULTS.md
└── README.md
```

## Installation

```bash
pip install numpy pandas scipy matplotlib seaborn
```

All required packages are listed in the system requirements.

## Usage

### Run individual experiments

```bash
python exp/exp_1_single_name.py
python exp/exp_2_tranche_smile.py
python exp/exp_3_term_structure.py
python exp/exp_4_tractability.py
```

### Run all tests

```bash
pytest tests/ -v
```

## Assumptions

Since exact historical CDX/iTraxx data are not publicly available, the
experiments use synthetic data with the following assumptions:

| Parameter | Value |
|-----------|-------|
| Pricing date | 2024-01-15 (synthetic) |
| Recovery rate | 40% flat |
| Discount curve | Flat 5% continuously compounded |
| Portfolio | 125-name synthetic CDX-like basket |
| CDS pillars | 1Y, 3Y, 5Y, 10Y |
| Tranche detachments | 3%, 6%, 9%, 12%, 22% |
| Business-time drift | a = 1 (normalized) |

## Key Results

See `results/RESULTS.md` for detailed experiment results and findings.

## References

- Joshi, M. & Stacey, A. (2006). "Intensity Gamma: A New Approach to Pricing
  Portfolio Credit Derivatives." *Risk Magazine*.
- Cont, R. & Tankov, P. (2004). *Financial Modelling with Jump Processes*.
  Chapman & Hall/CRC.
