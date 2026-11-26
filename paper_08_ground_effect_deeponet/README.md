# Paper 08: Conservation-Regularized DeepONet Ensemble for Ground-Effect Aerodynamic Shape Optimization

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Aerospace Science and Technology*, *Journal of Computational Physics*, *AIAA Journal*

## Overview
CST-parameterized inverted ground-effect airfoil solver coupled with a 5-member Conservation-Regularized DeepONet Ensemble enforcing integral lift conservation and epistemic trust-region bounds during aerodynamic shape optimization at $h/c = 0.18$.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
