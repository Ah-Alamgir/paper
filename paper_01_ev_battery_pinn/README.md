# Paper 01: Electrochemically Constrained PINN with Split-Conformal Uncertainty Quantification for Knee-Aware Li-Ion Battery SOH Estimation

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Applied Energy*, *Journal of Power Sources*, *Journal of Energy Storage*, *IEEE Transactions on Transportation Electrification*

## Overview
This directory contains the complete open-source implementation, real experimental benchmark pipeline (27 commercial 18650 cells across NASA PCoE 1C LCO, XJTU 2C NCM, and XJTU 3C fast-cycled NCM cohorts), publication-grade vector figures, and compiled IEEE Transactions LaTeX manuscript (`manuscript/main.pdf`) for **`EC-PINN-UQ`**.

## Key Methodological Contributions
1. **Two-Regime Electrochemical SEI--Knee Degradation ODE:** Couples sub-linear diffusion-controlled SEI film growth ($\propto \tilde{n}^{\beta-1}$) with a polarization-modulated sigmoid-exponential knee-transition rate.
2. **Incremental Capacity Thermodynamic Inequality:** Enforces $\partial \widehat{\mathrm{SOH}} / \partial P_{\mathrm{IC}} \ge \tau_{\mathrm{IC}} > 0$ via reverse-mode automatic differentiation across randomized collocation neighborhoods.
3. **Locally-Weighted Out-of-Cell Split-Conformal UQ:** Guarantees finite-sample marginal coverage without Gaussian assumptions while sharpening early-life intervals and expanding automatically upon knee onset.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
