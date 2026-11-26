# Paper 09: Shockwave-Informed Chance-Constrained Predictive Eco-Approach Control (SI-CC-EcoACC) for BEVs

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *IEEE Transactions on Intelligent Transportation Systems*, *Transportation Research Part C*, *Applied Energy*

## Overview
Five-intersection signalized urban corridor simulator with LWR kinematic shockwave queue-dissipation tracking, 95% chance-constraint clearance margin, BEV PMSM traction/regen loss model, and V2X packet-dropout stress testing.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
