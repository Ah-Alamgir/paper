# Master Research Portfolio: 10 Computational Mechanical & Automotive Engineering Papers

**Sole Author:** Alamgir Md Abu Hanif  
**Affiliation:** Independent Researcher, Republic of Korea  
**Format:** International Peer-Reviewed Journal Standard (IEEE `IEEEtran` / Elsevier `elsarticle` LaTeX + Compiled PDF)  
**Reproducibility Standard:** 100% Open-Source Python (`NumPy`, `SciPy`, `PyTorch`, `CVXPY`, `scikit-learn`) + Verified DOIs + Real Benchmark Datasets & Physics Solvers.

## Directory Structure

| Directory | Subfield | Paper Title |
| :--- | :--- | :--- |
| `paper_01_ev_battery_pinn/` | EV Battery Prognostics | *Electrochemically Constrained Physics-Informed Residual Network with Split-Conformal Uncertainty Quantification for Knee-Aware Lithium-Ion Battery State-of-Health Estimation* |
| `paper_02_btms_coldplate_to/` | EV Thermal Management | *Length-Scale-Constrained Conjugate Thermo-Fluid Topology Optimization of EV Battery Cold Plates under Spatially Non-Uniform Fast-Charging Heat Generation* |
| `paper_03_active_suspension_mpc/` | Vehicle Dynamics & Control | *Delay-Compensated Adaptive Preview Model Predictive Control for Nonlinear Half-Car Active Suspension under Uncertain Payload and Noisy Road Profile Estimation* |
| `paper_04_regen_braking_aging/` | EV Braking & Powertrain | *Slip-Constrained and Lithium-Plating-Aware Hierarchical Predictive Torque Allocation for Blended Regenerative–Friction Braking in Electric Vehicles* |
| `paper_05_bearing_fault_pinn/` | Predictive Maintenance | *Physics-Guided Harmonic-Order Attention Network with Domain-Invariant Contrastive Alignment for Rolling Bearing Fault Diagnosis under Time-Varying Speeds and Heavy Noise* |
| `paper_06_robust_stress_buckling_to/` | Structural Optimization | *Robust Stress- and Linearized-Buckling-Constrained Structural Topology Optimization of Lightweight Automotive Components under Directional Load Uncertainty* |
| `paper_07_auxetic_crashbox_moo/` | EV Crashworthiness | *Active-Learning Surrogate-Assisted Multi-Objective Crashworthiness Optimization of Bi-Directionally Graded Auxetic–Honeycomb Hybrid EV Crash Boxes under Uncertain Oblique Impacts* |
| `paper_08_ground_effect_deeponet/` | Automotive Aerodynamics | *Conservation-Regularized Deep Neural Operator with Epistemic Trust-Region Filtering for Aerodynamic Shape Optimization in Ground Proximity* |
| `paper_09_shockwave_eco_acc/` | Connected EV & Eco-Driving | *Shockwave-Informed Chance-Constrained Predictive Ecological Adaptive Cruise Control for Connected Electric Vehicles across Signalized Urban Corridors* |
| `paper_10_cnc_toolwear_pinn/` | Smart Manufacturing | *Usui-Mechanics-Informed Monotonic State-Space Neural Network for Multimodal CNC Milling Tool Wear Prognostics and Cost-Optimal Replacement Scheduling* |

Each `paper_XX_*/` directory contains:
- `src/` — Self-contained, deterministic Python physics/ML/optimization code that runs all baselines, ablations, and proposed algorithms.
- `results/` — Real numerical experimental outputs (`.json` / `.csv`) and statistical comparisons.
- `figures/` — Publication-quality 300-DPI vector/raster figures (`.pdf` and `.png`) generated directly from `src/`.
- `manuscript/` — Full LaTeX manuscript (`main.tex`), verified BibTeX database (`references.bib`), and compiled publication-ready PDF (`main.pdf`).
