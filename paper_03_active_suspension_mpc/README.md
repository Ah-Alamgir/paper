# Delay-Compensated Adaptive Preview Model Predictive Control for Nonlinear Half-Car Active Suspension under Uncertain Payload and Noisy Road Profile Estimation

**Author:** Alamgir Md Abu Hanif  
**Affiliation:** Independent Researcher, Republic of Korea (`alamgir.hanif@research.kr`)

---

## Overview

This repository contains the complete, deterministic, publication-grade simulation benchmark, control implementation, figure generation scripts, and IEEE Transactions LaTeX manuscript for **Delay-Compensated Adaptive Preview Model Predictive Control (`DC-APMPC`)** applied to a 4-DOF nonlinear half-car active vehicle suspension system.

### Key Physical & Algorithmic Features
1. **High-Fidelity 4-DOF Nonlinear Half-Car Truth Plant (`src/plant_and_roads.py`):**
   - Continuous-time 4th-order Runge–Kutta (`RK4`) truth integration at $\Delta t_{\text{sim}} = 1\text{ ms}$ ($1000\text{ Hz}$) with discrete ECU sampling at $T_s = 10\text{ ms}$ ($100\text{ Hz}$).
   - Cubic stiffening coil springs ($k_{s1}\Delta z + k_{s3}\Delta z^3$), asymmetric piecewise-nonlinear hydraulic dampers ($c_{\text{comp}} \neq c_{\text{reb}}$ with nonlinear velocity dependence), elastomeric rattle-space bump stops ($\pm 80\text{ mm}$), unilateral tire liftoff compliance, first-order electro-hydraulic/electromagnetic actuator bandwidth lag ($\tau_{\text{act}} = 12\text{ ms}$), pure input transport time delay ($\tau_d \in [0, 50]\text{ ms}$), slew-rate limits, and hard force saturation ($\pm 4000\text{ N}$).
   - Exact ISO 8608:2016 stochastic spatial road synthesis (Classes B, C, D), deterministic rounded speed-bump profiles, forward LiDAR grazing-angle elevation noise + timestamp jitter, and exact ISO 2631-1:1997 $W_k(s)$ vertical human ride-comfort frequency weighting.
2. **Proposed Controller — `DC-APMPC` (`src/controllers.py`):**
   - **Online Dual Forgetting-Factor Recursive Least Squares (`DFF-RLS`):** Estimates coupled sprung mass $\hat{m}_s(t)$, longitudinal CG shift $\hat{\delta}_{cg}(t)$, and pitch inertia $\hat{I}_{yy}(t)$ in fixed chassis IMU coordinates, updating the LPV discrete prediction model online.
   - **Exact State-Augmented Input-Delay & Actuator-Lag Compensation:** Eliminates delay-induced wheel-hop phase destabilization and enables predictive pre-actuation ahead of road impacts.
   - **Multi-Scan Recursive Preview Fusion & MMSE Covariance Attenuation:** Weights forward LiDAR elevation preview along the horizon via $\gamma_{\text{prev}}(j) = [1 + \sigma_{\text{post}}^2(j)/\sigma_{\text{road}}^2]^{-1}$ and solves the condensed constrained QP via warm-started fixed-sparsity `OSQP` in $< 2\text{ ms/step}$.

---

## Directory Structure

```text
paper_03_active_suspension_mpc/
├── src/
│   ├── plant_and_roads.py     # 4-DOF nonlinear RK4 half-car plant, ISO 8608 roads, LiDAR & ISO 2631-1 W_k
│   ├── controllers.py         # Passive, Skyhook, LQR, Nominal Preview-MPC, DC-APMPC, Ablations & DFF-RLS
│   ├── run_experiments.py     # Deterministic benchmark runner producing JSON/CSV/NPZ results
│   └── generate_figures.py    # Generates 6 multi-panel publication figures (.pdf + 300 DPI .png)
├── results/
│   ├── metrics.json           # Exact numerical metrics reported in the manuscript
│   ├── scenario1_bump.csv     # Scenario 1 speed-bump transient metrics
│   ├── scenario2_iso_roads.csv# Scenario 2 multi-road & multi-payload benchmark table
│   ├── scenario3_delay_sweep.csv # Scenario 3 transport-delay robustness sweep (0-50 ms)
│   ├── ablation_study.csv     # Systematic component ablation metrics
│   └── plot_traces.npz        # Time-domain, PSD, heatmap, and runtime distributions
├── figures/                   # 6 vector PDF and 300 DPI PNG figures
├── manuscript/
│   ├── main.tex               # IEEE Transactions manuscript source
│   ├── references.bib         # Verified BibTeX bibliography
│   └── main.pdf               # Compiled two-column journal PDF
└── README.md
```

---

## Reproducing All Results, Figures, and Manuscript PDF

Run all commands from the repository root (`paper_03_active_suspension_mpc/`) with single-threaded BLAS settings for deterministic timing:

```bash
# 1. Execute all nonlinear simulations, baselines, ablations, and robustness sweeps (~1.5-2.5 min)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/run_experiments.py

# 2. Generate all 6 publication-grade figures (.pdf and .png)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/generate_figures.py

# 3. Compile the IEEE Transactions LaTeX manuscript
cd manuscript
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
