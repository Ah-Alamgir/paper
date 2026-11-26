# Paper 07: Active-Learning Multi-Objective Crashworthiness Optimization of Bi-Directionally Graded Auxetic–Hexagonal EV Crash Boxes

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Thin-Walled Structures*, *International Journal of Impact Engineering*, *Composite Structures*

## Overview
Coupled progressive-folding and oblique global-bending crash mechanics solver for AA6061-T6 tubes with bi-directionally graded auxetic--hexagonal hybrid cores, coupled with Expected Hypervolume Improvement (EHVI) Gaussian Process active learning across $\alpha \in \{0^\circ, 10^\circ, 20^\circ, 30^\circ\}$.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
