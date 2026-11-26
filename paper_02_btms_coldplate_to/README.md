# Length-Scale-Constrained Conjugate Thermo-Fluid Topology Optimization of EV Battery Cold Plates under Spatially Non-Uniform Fast-Charging Heat Generation

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)

## Overview
This repository contains the complete, deterministic numerical solver, adjoint topology optimization framework (`LS-RTO`), baseline cold-plate implementations, parametric/ablation benchmark suite, publication figure generators, and IEEE Transactions LaTeX manuscript for length-scale-constrained conjugate thermo-fluid topology optimization of electric vehicle (EV) pouch-cell liquid cold plates under 4C fast charging.

### Physical & Algorithmic Highlights
- **2.5D Staggered-MAC Navier–Stokes–Brinkman Flow Solver (`src/solver.py`):** Steady depth-averaged incompressible momentum and continuity solver with $(6/5)\rho_f (\mathbf{u}\cdot\nabla)\mathbf{u}$ inertial transport, in-plane viscous shear, $12\mu_f/H_c^2$ out-of-plane parallel-plate Poiseuille drag, and Borrvall–Petersson RAMP solid impermeability $\alpha(\bar{\gamma})$.
- **Two-Layer 2.5D Conjugate Heat Transfer (`src/solver.py`, `src/heat_source.py`):** Coupled aluminum battery-contact baseplate conduction ($T_b$) and fin–channel advection–diffusion ($T_f$) driven by a Bernardi reversible/irreversible pouch-cell heat model with localized positive (Al) and negative (Cu) tab current-crowding hotspots.
- **Exact Discrete Adjoint + MMA (`src/solver.py`, `src/mma.py`, `src/optimizer.py`):** Analytical transposed-Jacobian discrete adjoint verified to $< 10^{-6}$ relative error against central finite differences, paired with Helmholtz PDE filtering, three-field eroded–blueprint–dilated ($\eta \in \{0.68, 0.50, 0.32\}$) Kreisselmeier–Steinhauser min-max projection, $p$-norm ($p=10$) hotspot suppression, spatial temperature variance ($\sigma_T^2$) penalization, and Svanberg's Method of Moving Asymptotes (MMA).

## Directory Structure
```text
paper_02_btms_coldplate_to/
├── src/
│   ├── heat_source.py        # Bernardi 2C-4C non-uniform pouch-cell heat flux model
│   ├── solver.py             # 2.5D MAC Navier-Stokes-Brinkman + 2-layer CHT + exact discrete adjoint
│   ├── mma.py                # Svanberg Method of Moving Asymptotes (MMA) optimizer
│   ├── baselines.py          # Parametric Parallel (Design A) & Serpentine (Design B) cold plates
│   ├── optimizer.py          # LS-RTO driver, continuation schedules, and SDF tolerance evaluator
│   ├── run_experiments.py    # Master benchmark, grid convergence, Re/C-rate sweeps, ablation, Pareto
│   └── generate_figures.py   # Generates 6 multi-panel publication figures (.pdf + 300 DPI .png)
├── results/
│   ├── metrics.json          # Exact numerical metrics for all designs, sweeps, and ablations
│   ├── *.csv                 # Tabular CSV summaries (nominal, Re sweep, ablation, mfg tolerance)
│   └── experiment_data.npz   # Compressed 2D flow, pressure, topology, and temperature fields
├── figures/
│   └── fig1..fig6.{pdf,png}  # Vector PDF and 300-DPI PNG multi-panel figures
└── manuscript/
    ├── main.tex              # IEEEtran two-column journal manuscript
    ├── references.bib        # 26 Crossref-verified peer-reviewed references
    └── main.pdf              # Compiled publication-ready PDF
```

## Reproducing All Experiments, Figures, and Manuscript PDF

### 1. Run Numerical Experiments & Generate Figures
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/run_experiments.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/generate_figures.py
```

### 2. Compile IEEE Transactions Manuscript
```bash
pdflatex -interaction=nonstopmode -output-directory=manuscript manuscript/main.tex
bibtex manuscript/main
pdflatex -interaction=nonstopmode -output-directory=manuscript manuscript/main.tex
pdflatex -interaction=nonstopmode -output-directory=manuscript manuscript/main.tex
```
