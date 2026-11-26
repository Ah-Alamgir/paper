# Paper 10: Usui-Mechanics-Informed Strictly-Monotonic State-Space Neural Network (UMI-MSSNN) for CNC Milling Tool-Wear Prognostics

**Author:** Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea)  
**Target Venues:** *Journal of Manufacturing Systems*, *Mechanical Systems and Signal Processing*, *IEEE Transactions on Industrial Informatics*

## Overview
Evaluated on real experimental IEEE PHM 2010 CNC milling data (`c1, c4, c6`), `UMI-MSSNN` embeds a Merchant--Usui thermal-mechanical wear proxy into a strictly-monotonic cumulative Softplus state-space network (0.0% self-healing violations) coupled to an asymmetric cost-optimal preventive tool-replacement policy.

## Reproducing All Results, Figures, and PDF
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/run_experiments.py
python3 src/generate_figures.py
python3 src/build_manuscript.py
```
