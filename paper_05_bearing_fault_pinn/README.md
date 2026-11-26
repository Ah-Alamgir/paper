# Paper 05: Physics-Guided Harmonic-Order Comb Attention Network (PG-HOCAN) for Cross-Domain Rolling-Bearing Fault Diagnosis

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Mechanical Systems and Signal Processing*, *IEEE Transactions on Industrial Electronics*, *IEEE Transactions on Instrumentation and Measurement*

## Overview
Complete open-source Computed Order Tracking (COT) + learnable slip-tolerant SKF 6205-2RS Lorentzian harmonic-order comb attention network (`PG-HOCAN`) with CORAL/prototype domain alignment evaluated on 40 real CWRU drive-end vibration recordings across 6 cross-load variable-speed noisy transfer tasks (`T1–T6`), SNR/speed sweeps, component ablations, and the Hendriks et al. (2022) strict unseen `0.014"` bearing protocol.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
