# Paper 06: Load-Uncertainty-Robust Stress & Buckling Topology Optimization of Automotive Brackets

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Structural and Multidisciplinary Optimization*, *Computer Methods in Applied Mechanics and Engineering*, *Finite Elements in Analysis and Design*

## Overview
Open-source vectorized 2-D Q4 sparse FEM solver with conic density filtering, Heaviside projection, $qp$-relaxed $p$-norm von Mises stress (exact adjoint sensitivities), linearized geometric-stiffness buckling analysis (`eigsh`), and 3-point Gauss--Hermite directional load uncertainty ($\theta \in \{0^\circ, \pm 12^\circ\}$) across L-Bracket, Compressed-Strut, and Suspension Control-Arm benchmarks.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
