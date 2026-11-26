# Paper 04: Slip-Constrained and Lithium-Plating-Aware Hierarchical Predictive Torque Allocation for Blended Braking in Dual-Motor EVs

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Energy*, *IEEE Transactions on Transportation Electrification*, *IEEE Transactions on Vehicular Technology*, *Energy Conversion and Management*

## Overview
Complete open-source nonlinear dual-axle EV wheel-slip & asymmetric actuator dynamics (`1000 Hz` RK4/Euler truth plant), coupled `96s2p` NCM811/graphite anode-overpotential lithium-plating + Arrhenius SEI aging model, two-layer **`HP-PTA`** (`20 Hz` plating- & lag-compensated convex torque allocator + `500 Hz` fast electric-motor **`CBF-WSR`** wheel-slip barrier), 6 vector figures, and compiled IEEE Transactions PDF (`manuscript/main.pdf`).

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
