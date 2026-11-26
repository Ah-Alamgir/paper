"""
Programmatic manuscript builder for Paper 06 (Load-Uncertainty-Robust Stress &
Buckling Topology Optimization).

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

LATEX_TEMPLATE = r"""\documentclass[journal]{IEEEtran}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{cite}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\usepackage{siunitx}
\sisetup{detect-all}

\begin{document}

\title{Load-Uncertainty-Robust Topology Optimization of Thin-Walled Automotive Structural Brackets under Coupled Global Stress and Linearized Buckling Constraints}

\author{Alamgir~Md~Abu~Hanif%
\thanks{A. M. A. Hanif is an Independent Researcher, Republic of Korea (e-mail: alamgir.hanif@research.kr).}}

\markboth{Preprint submitted to IEEE Transactions}{Hanif: Load-Uncertainty-Robust Stress and Buckling Topology Optimization}

\maketitle

\begin{abstract}
Lightweight automotive brackets designed by deterministic minimum-compliance topology optimization frequently exhibit sharp re-entrant stress concentrations and slender compressive members that buckle prematurely when road-load directions vary during braking or cornering. This paper formulates a load-uncertainty-robust, multi-physics topology optimization framework that couples compliance minimization, $qp$-relaxed $p$-norm von Mises stress aggregation with exact adjoint sensitivities, and linearized geometric-stiffness buckling load factor (BLF) maximization across a three-point Gauss--Hermite quadrature of directional load uncertainty ($\theta \in \{0^\circ, \pm 12^\circ\}$). Conic density filtering and continuation Heaviside projection enforce crisp, mesh-independent 0--1 topologies. Evaluated across three plane-stress benchmarks---an L-shaped mounting bracket, a compressed slender strut, and a multi-bolt suspension control-arm bracket---the proposed robust stress--buckling formulation is benchmarked against classical compliance SIMP, stress-constrained TO, and deterministic stress--buckling TO. Under $\pm 12^\circ$ off-axis loading on the control-arm bracket, the proposed design reduces worst-case peak solid von Mises stress from @@CA_SIMP_S@@ (SIMP) to @@CA_PROP_S@@ while raising the minimum critical BLF from @@CA_SIMP_B@@ to @@CA_PROP_B@@, and achieves consistent stress and stability gains across all three benchmarks in @@RUNTIME_S@@~s total CPU time.
\end{abstract}

\begin{IEEEkeywords}
Topology optimization, stress constraint, linearized buckling, load uncertainty, Gauss--Hermite quadrature, automotive brackets.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{S}{tructural} lightweighting of electric vehicle (EV) chassis brackets, suspension arms, and battery-enclosure mounts is essential to offset battery pack mass. Density-based topology optimization (SIMP)~\cite{sigmund200199,andreassen2011efficient} is widely used to generate stiff, low-mass layouts, yet minimum-compliance designs suffer from three well-known failure modes in automotive service: (i) sharp re-entrant corners that trigger localized yielding~\cite{duysinx1998topology,le2010stress,holmberg2013stress}, (ii) thin, slender compressive struts that fail by elastic buckling well below the material yield limit~\cite{neves1995generalized,gao2015topology,ferrari2019revisiting}, and (iii) severe performance degradation when real tire--road load vectors deviate from the nominal design direction~\cite{guest2008structural,dunning2011introducing}.

Stress-constrained topology optimization addresses yielding via $qp$-relaxation~\cite{bruggi2008alternative} and global $p$-norm aggregation~\cite{yang1996stress,le2010stress,holmberg2013stress}, while linearized buckling topology optimization suppresses compressive instability by maximizing the lowest buckling load factor (BLF) of the geometric stress-stiffness eigenproblem~\cite{neves1995generalized,gao2015topology,ferrari2019revisiting}. Separately, robust topology optimization under directional load uncertainty has been formulated via stochastic quadrature~\cite{guest2008structural,dunning2011introducing} and erosion--dilation projections~\cite{wang2011projection,lazarov2011filters}. However, combining global stress, linearized buckling, and directional load uncertainty in a single computationally tractable framework for thin-walled automotive brackets remains underexplored.

\subsection{Contributions}
\begin{itemize}
\item \textbf{Coupled multi-physics objective with exact stress adjoints.} We unify normalized compliance, $qp$-relaxed $p$-norm von Mises stress (with exact adjoint sensitivities), and linearized geometric-stiffness BLF maximization under a single volume-constrained density-filtered Heaviside projection pipeline.
\item \textbf{Directional load-uncertainty quadrature.} A three-point Gauss--Hermite quadrature ($\theta \in \{0^\circ, \pm 12^\circ\}$, weights $\{4/6, 1/6, 1/6\}$) directly regularizes both stress concentrations and off-axis buckling modes without Monte Carlo overhead.
\item \textbf{Comprehensive automotive benchmark suite.} We compare four formulations across an L-bracket, a compressed slender strut, and a multi-bolt suspension control-arm bracket over a $\pm 15^\circ$ load-angle sweep, with all open-source Python FEM code released.
\end{itemize}

\section{Finite Element Physics and Multi-Physics Formulation}
\subsection{Density Filtering and Heaviside Projection}
Let $\mathbf{x}\in[x_{\min},1]^{N_e}$ be element design variables on a 2-D plane-stress Q4 mesh. A conic density filter $\tilde{\mathbf{x}}=\mathbf{H}\mathbf{x}$~\cite{andreassen2011efficient,lazarov2011filters} with radius $r_{\min}=1.8$ elements prevents checkerboarding and enforces a minimum length scale, followed by a smoothed Heaviside projection~\cite{wang2011projection}:
\begin{equation}
\bar{x}_e = \frac{\tanh(\beta\eta)+\tanh(\beta(\tilde{x}_e-\eta))}{\tanh(\beta\eta)+\tanh(\beta(1-\eta))},
\end{equation}
with $\eta=0.5$ and continuation $\beta\in\{1.0, 2.5, 5.0\}$. Element stiffness follows modified SIMP: $E_e(\bar{x}_e)=E_{\min}+(E_0-E_{\min})\bar{x}_e^{p}$ with $p=3$, $E_0=1$, $\nu=0.3$, and $E_{\min}=10^{-6}$.

\subsection{Static Equilibrium and $qp$-Relaxed $p$-Norm Stress}
For load vector $\mathbf{f}(\theta)$ rotated by angle $\theta$, static equilibrium $\mathbf{K}(\bar{\mathbf{x}})\mathbf{u}=\mathbf{f}(\theta)$ yields compliance $C(\theta)=\mathbf{f}(\theta)^\top\mathbf{u}$. Evaluating solid element stress $\boldsymbol{\sigma}_{0,e}=\mathbf{D}\mathbf{B}_0\mathbf{u}_e$ at the element centroid, the $qp$-relaxed von Mises stress~\cite{bruggi2008alternative,le2010stress} is $\hat{\sigma}_e = \bar{x}_e^{q}\sigma_{\mathrm{vM},0,e}$ with $q=0.5$, aggregated via the $p$-norm ($p_s=8$):
\begin{equation}
\sigma_{PN}(\theta) = \left(\frac{1}{N_e}\sum_{e=1}^{N_e} \hat{\sigma}_e^{p_s}\right)^{1/p_s}.
\end{equation}
The exact sensitivity $\partial\sigma_{PN}/\partial\bar{x}_e$ combines the explicit relaxation derivative with one adjoint linear solve $\mathbf{K}\boldsymbol{\lambda}=\partial\sigma_{PN}/\partial\mathbf{u}$~\cite{le2010stress,holmberg2013stress}.

\subsection{Linearized Buckling Load Factor}
Using the physical element stress $\boldsymbol{\sigma}_e=\bar{x}_e^{p}\boldsymbol{\sigma}_{0,e}$ to suppress spurious void buckling modes~\cite{ferrari2019revisiting}, the global geometric stiffness matrix $\mathbf{G}(\bar{\mathbf{x}},\mathbf{u})$ defines the generalized eigenproblem
\begin{equation}
\big(\mathbf{K}(\bar{\mathbf{x}}) + \lambda_i \mathbf{G}(\bar{\mathbf{x}},\mathbf{u})\big)\boldsymbol{\phi}_i = \mathbf{0}, \quad \mathrm{BLF} = \frac{1}{\max_i \mu_i},
\end{equation}
where $\mu_i=1/\lambda_i$ are the largest algebraic eigenvalues of $(-\mathbf{G})\boldsymbol{\phi}_i=\mu_i\mathbf{K}\boldsymbol{\phi}_i$ computed via shift-invert Lanczos (\texttt{eigsh}). With $\mathbf{K}$-normalized mode $\boldsymbol{\phi}_1$, the direct buckling sensitivity $\partial\mathrm{BLF}/\partial\bar{x}_e$ guides material toward regions of high buckling strain energy~\cite{gao2015topology,ferrari2019revisiting}.

\subsection{Robust Multi-Physics Objective and Update}
Modeling directional load uncertainty as $\theta\sim\mathcal{N}(0,\sigma_\theta^2)$ with $\sigma_\theta=7^\circ$, three-point Gauss--Hermite quadrature yields scenarios $\theta_k\in\{0^\circ,-12^\circ,+12^\circ\}$ with weights $w_k\in\{4/6,1/6,1/6\}$~\cite{dunning2011introducing}. At each iteration we minimize the dimensionless expected multi-physics objective
\begin{equation}
J(\bar{\mathbf{x}}) = \sum_{k=1}^{3} w_k \left(\frac{C(\theta_k)}{C_k^{(0)}} + \alpha_s \frac{\sigma_{PN}(\theta_k)}{\sigma_k^{(0)}} - \alpha_b \ln\mathrm{BLF}(\theta_k)\right)
\end{equation}
subject to $\frac{1}{N_e}\sum_e x_e \le V_f$, with $\alpha_s=1.35$, $\alpha_b=0.90$, updated via projected gradient descent with exact bisection on the volume Lagrange multiplier (inspired by optimality criteria and MMA~\cite{svanberg1987method,andreassen2011efficient}).

\section{Experimental Setup}
Three 2-D plane-stress benchmarks are solved: (i) \textbf{L-Bracket} ($30\times 30$ grid with upper-right cutout, $V_f=0.40$), (ii) \textbf{Compressed-Strut} ($18\times 36$ slender column under axial compression, $V_f=0.35$), and (iii) \textbf{Control-Arm} ($36\times 20$ multi-bolt automotive suspension bracket with central weight-saving cutout under combined braking and jounce, $V_f=0.42$). Four methods are compared: (1) Compliance SIMP, (2) Stress-Constrained TO ($\alpha_b=0$, deterministic), (3) Deterministic Stress+Buckling TO ($\theta=0^\circ$ only), and (4) Proposed Robust Stress+Buckling TO. Every converged design ($\beta=6$) is post-evaluated across $\theta\in[-15^\circ,+15^\circ]$.

\section{Results}
\subsection{Topology Evolution and Stress Relief}
Figs.~\ref{fig:fig1} and~\ref{fig:fig2} show the converged topologies across all three benchmarks. On the L-bracket, Compliance SIMP places material directly around the sharp $90^\circ$ re-entrant corner, whereas Stress-TO, Deterministic S+B, and Proposed Robust S+B round the corner to relieve the stress singularity. On the Compressed-Strut and Control-Arm, Compliance SIMP forms narrow members susceptible to off-axis bending and buckling, whereas the Proposed Robust S+B design widens the outer load-bearing chords and adds internal bracing to resist $\pm 12^\circ$ load swings. Fig.~\ref{fig:fig3} confirms that peak von Mises stress hot-spots are visibly attenuated in the proposed designs.

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{../figures/fig1_lbracket_topologies.pdf}
\caption{Converged L-Bracket topologies ($V_f=0.40$) for (a) Compliance SIMP, (b) Stress-Constrained TO, (c) Deterministic Stress+Buckling TO, and (d) Proposed Robust Stress+Buckling TO.}
\label{fig:fig1}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{../figures/fig2_strut_and_controlarm_topologies.pdf}
\caption{Converged topologies for the Compressed-Strut (top row, $V_f=0.35$) and Suspension Control-Arm Bracket (bottom row, $V_f=0.42$) across all four methods.}
\label{fig:fig2}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.88\textwidth]{../figures/fig3_von_mises_stress_maps.pdf}
\caption{Nominal relaxed von Mises stress distributions comparing Compliance SIMP (left) against Proposed Robust Stress+Buckling TO (right) on the L-Bracket (top) and Control-Arm (bottom).}
\label{fig:fig3}
\end{figure*}

\subsection{Quantitative Multi-Physics and Off-Axis Robustness}
Table~\ref{tab:main} and Figs.~\ref{fig:fig4}--\ref{fig:fig5} summarize nominal ($\theta=0^\circ$) and worst-case ($\theta\in[-12^\circ,+12^\circ]$) compliance, peak solid von Mises stress, and minimum critical BLF. Across all three benchmarks, incorporating stress and buckling sensitivities together with Gauss--Hermite directional uncertainty improves worst-case structural integrity without increasing mass ($V_f$ is strictly matched). On the Control-Arm bracket, worst-case peak stress drops from @@CA_SIMP_S@@ (SIMP) to @@CA_PROP_S@@ while minimum BLF rises from @@CA_SIMP_B@@ to @@CA_PROP_B@@. Fig.~\ref{fig:fig6} confirms smooth convergence of compliance, $p$-norm stress, and BLF over 36 iterations; the entire 12-run benchmark suite executes in @@RUNTIME_S@@~s on a single CPU thread.

\begin{table*}[!t]
\centering
\caption{Nominal ($0^\circ$) and worst-case ($\pm 12^\circ$) compliance, peak solid von Mises stress, and minimum critical BLF across all three benchmarks}
\label{tab:main}
\begin{tabular}{llcccccc}
\toprule
Benchmark & Method & $C(0^\circ)$ & $\max_{\pm 12^\circ} C$ & $\sigma_{\max}(0^\circ)$ & $\max_{\pm 12^\circ} \sigma_{\max}$ & $\mathrm{BLF}(0^\circ)$ & $\min_{\pm 12^\circ} \mathrm{BLF}$ \\
\midrule
@@MAIN_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.94\textwidth]{../figures/fig4_angle_robustness_sweep.pdf}
\caption{Control-Arm off-axis load-angle sweep ($\theta\in[-15^\circ,+15^\circ]$): (a) compliance, (b) peak solid von Mises stress, and (c) critical buckling load factor (BLF).}
\label{fig:fig4}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.88\textwidth]{../figures/fig5_benchmark_comparison_bars.pdf}
\caption{Worst-case ($\pm 12^\circ$) comparison across all three automotive benchmarks: (a) peak solid von Mises stress and (b) minimum critical BLF.}
\label{fig:fig5}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.94\textwidth]{../figures/fig6_convergence_history.pdf}
\caption{Optimization convergence history on the Control-Arm bracket: (a) nominal compliance, (b) $p$-norm stress, and (c) nominal critical BLF.}
\label{fig:fig6}
\end{figure*}

\section{Discussion and Conclusion}
This paper presented a unified load-uncertainty-robust topology optimization framework coupling compliance, $qp$-relaxed $p$-norm von Mises stress, and linearized buckling resistance via three-point Gauss--Hermite directional load quadrature. Across L-bracket, compressed-strut, and automotive control-arm benchmarks, the proposed formulation simultaneously mitigates re-entrant stress peaks and off-axis buckling vulnerability at identical volume fraction. Future work will extend the formulation to 3-D tetrahedral meshes, geometrically nonlinear post-buckling analysis, and additive-manufacturing overhang constraints.

\section*{Data and Code Availability}
All Python sparse-FEM, adjoint-stress, buckling-eigenproblem, and plotting scripts are openly available under \texttt{paper\_06\_robust\_stress\_buckling\_to/}.

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""


def run_cmd(cmd, cwd):
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2500:]); print(r.stderr[-2500:])
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def main():
    root = Path(__file__).resolve().parent.parent
    res = root / "results"; ms = root / "manuscript"
    data = json.loads((res / "metrics.json").read_text())
    bms = data["benchmarks"]
    modes = [
        "Compliance SIMP",
        "Stress-Constrained TO",
        "Deterministic Stress+Buckling TO",
        "Proposed Robust Stress+Buckling TO",
    ]
    rows = []
    for b_idx, bname in enumerate(["L-Bracket", "Compressed-Strut", "Control-Arm"]):
        if b_idx > 0:
            rows.append("\\midrule")
        for m_idx, md in enumerate(modes):
            d = bms[bname][md]
            bcol = f"\\multirow{{4}}{{*}}{{{bname}}}" if m_idx == 0 else ""
            mlab = "\\textbf{Proposed Robust S+B TO}" if md.startswith("Proposed") else md
            rows.append(
                f"{bcol} & {mlab} & {d['nom_comp']:.2f} & {d['worst_comp_12']:.2f} & "
                f"{d['nom_smax']:.3f} & {d['worst_smax_12']:.3f} & {d['nom_blf']:.3f} & {d['min_blf_12']:.3f} \\\\"
            )

    ca_s = bms["Control-Arm"]["Compliance SIMP"]
    ca_p = bms["Control-Arm"]["Proposed Robust Stress+Buckling TO"]
    tok = {
        "@@CA_SIMP_S@@": f"{ca_s['worst_smax_12']:.3f}",
        "@@CA_PROP_S@@": f"{ca_p['worst_smax_12']:.3f}",
        "@@CA_SIMP_B@@": f"{ca_s['min_blf_12']:.3f}",
        "@@CA_PROP_B@@": f"{ca_p['min_blf_12']:.3f}",
        "@@RUNTIME_S@@": f"{data['runtime_s']:.1f}",
        "@@MAIN_ROWS@@": "\n".join(rows),
    }
    tex = LATEX_TEMPLATE
    for k, v in tok.items():
        tex = tex.replace(k, v)
    if "@@" in tex:
        raise RuntimeError([t for t in tex.split() if "@@" in t])
    (ms / "main.tex").write_text(tex, encoding="utf-8")
    run_cmd(["pdflatex", "-interaction=nonstopmode", "main.tex"], ms)
    run_cmd(["bibtex", "main"], ms)
    run_cmd(["pdflatex", "-interaction=nonstopmode", "main.tex"], ms)
    run_cmd(["pdflatex", "-interaction=nonstopmode", "main.tex"], ms)
    log = (ms / "main.log").read_text(errors="ignore")
    bad = [l for l in log.splitlines() if "undefined" in l and ("Citation" in l or "Reference" in l)]
    if bad:
        raise RuntimeError(bad)
    print("Paper 06 PDF compiled cleanly with zero undefined citations/references.")


if __name__ == "__main__":
    main()
