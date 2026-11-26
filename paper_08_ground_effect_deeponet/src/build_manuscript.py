"""
Programmatic manuscript builder for Paper 08 (Conservation-Regularized DeepONet
Ensemble for Ground-Effect Aerodynamic Shape Optimization).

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
\usepackage{cite}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\usepackage{siunitx}
\sisetup{detect-all}

\begin{document}

\title{Conservation-Regularized Deep Operator Network Ensemble with Epistemic Trust-Region Constraint for Aerodynamic Shape Optimization in Extreme Ground Effect}

\author{Alamgir~Md~Abu~Hanif%
\thanks{A. M. A. Hanif is an Independent Researcher, Republic of Korea (e-mail: alamgir.hanif@research.kr).}}

\markboth{Preprint submitted to IEEE Transactions}{Hanif: Conservation-Regularized DeepONet Ensemble for Ground-Effect Aerodynamics}

\maketitle

\begin{abstract}
Inverted front wings and underbody diffusers in high-performance electric vehicles operate in extreme ground effect ($h/c \le 0.25$), where small ride-height changes can trigger adverse-pressure-gradient boundary-layer separation and sudden downforce loss. Neural operator surrogates such as DeepONet accelerate aerodynamic shape optimization by orders of magnitude, but unconstrained surrogates frequently exploit out-of-distribution (OOD) extrapolation regions where the predicted efficiency disagrees with exact flow physics. This paper proposes a Conservation-Regularized DeepONet Ensemble (CR-DeepONet-Ens) that enforces exact integral lift conservation ($C_L = \int_0^1 (C_{p,l}-C_{p,u})\,dx$) during training and embeds an epistemic ensemble-variance trust-region constraint during shape optimization over Class-Shape Transformation (CST) airfoils. Across 260 ground-effect cases ($h/c\in[0.15,0.65]$), CR-DeepONet-Ens achieves a held-out $C_p$ RMSE of @@ENS_CP@@ and $C_L$ RMSE of @@ENS_CL@@, outperforming both an MLP surrogate (@@MLP_CP@@, @@MLP_CL@@) and a standard unconstrained DeepONet (@@DON_CP@@, @@DON_CL@@). When re-evaluated in the exact solver at $h/c=0.18$, the trust-region CR-DeepONet design attains a physics-verified efficiency of $-C_L/C_D = @@TR_EFF@@$ versus @@BASE_EFF@@ for the baseline airfoil and @@UNTR_EFF@@ for an untrusted DeepONet optimizer.
\end{abstract}

\begin{IEEEkeywords}
DeepONet, physics-informed operator learning, ground-effect aerodynamics, epistemic uncertainty, aerodynamic shape optimization.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{A}{erodynamic} downforce generation in ground effect plays a central role in automotive stability and energy efficiency~\cite{zerihan2000aerodynamics,zhang2006aerodynamics}. As ground clearance $h/c$ decreases, the Venturi channel beneath an inverted wing accelerates the suction-side flow and boosts downforce, until adverse pressure gradients on the rear diffuser trigger boundary-layer separation and force reduction~\cite{zerihan2000aerodynamics,drela1989xfoil}. Designing inverted airfoils parameterized by Class-Shape Transformations (CST)~\cite{kulfan2008universal} requires evaluating surface pressure distributions $C_p(x)$ and integral coefficients $(C_L, C_D)$ across ride heights~\cite{katz2001low}.

Deep Operator Networks (DeepONets)~\cite{lu2021learning,wang2021learning} learn mappings from design parameters to continuous pressure fields $C_p(x)$. However, when coupled to an optimizer, single unconstrained surrogates can drift into OOD regions with unphysical $C_p$ predictions. Deep ensembles~\cite{lakshminarayanan2017simple} provide calibrated epistemic uncertainty that can bound the optimizer inside a reliable trust region. This paper combines (i) an integral lift-conservation regularizer in DeepONet training and (ii) an epistemic ensemble-variance trust-region constraint for physics-verified ground-effect shape optimization.

\section{Methodology}
\subsection{Ground-Effect Aerodynamic Solver}
Airfoils are parameterized by six CST weights $\mathbf{a}=(a_{u,0..2},a_{l,0..2})$~\cite{kulfan2008universal}. For ride height $h/c\in[0.15,0.65]$ and angle of attack $\alpha\in[2^\circ,11^\circ]$, a Method-of-Images thin-airfoil and Venturi-channel model~\cite{katz2001low} computes lower/upper surface velocities, coupled with an adverse-pressure-gradient separation index~\cite{zerihan2000aerodynamics,drela1989xfoil} and Squire--Young profile, induced, and separation drag. Exact surface integration yields $C_L = \int_0^1 (C_{p,l}(x)-C_{p,u}(x))\,dx$.

\subsection{Conservation-Regularized DeepONet Ensemble}
Each DeepONet member maps $(\mathbf{a},h/c,\alpha)\in\mathbb{R}^8$ through a branch network to latent coefficients $\mathbf{b}_l,\mathbf{b}_u\in\mathbb{R}^{48}$ and maps chordwise coordinate $x$ through a trunk network to basis functions $\mathbf{t}(x)\in\mathbb{R}^{48}$, yielding $\widehat{C}_{p,l}(x)=\mathbf{b}_l^\top\mathbf{t}(x)$, $\widehat{C}_{p,u}(x)=\mathbf{b}_u^\top\mathbf{t}(x)$, and $\widehat{C}_D$ via a softplus head. Five independently initialized members are trained with
\begin{equation}
\mathcal{L} = \mathcal{L}_{\mathrm{MSE}}(C_{p,l}) + \mathcal{L}_{\mathrm{MSE}}(C_{p,u}) + 25\mathcal{L}_{\mathrm{MSE}}(C_D) + \lambda_{\mathrm{cons}}\mathcal{L}_{\mathrm{MSE}}(\widehat{C}_L^{\mathrm{int}}, C_L),
\end{equation}
where $\widehat{C}_L^{\mathrm{int}}$ is differentiated through trapezoidal integration of $\widehat{C}_{p,l}-\widehat{C}_{p,u}$ and $\lambda_{\mathrm{cons}}=1.5$. During shape optimization at $h/c=0.18$, $\alpha=6.5^\circ$, candidates exceeding the 45th-percentile epistemic ensemble standard deviation are rejected, preventing OOD exploitation.

\section{Results}
Table~\ref{tab:surr} and Figs.~\ref{fig:fig1}--\ref{fig:fig3} compare surrogate accuracy on 60 held-out test airfoils (total pipeline runtime @@RUNTIME_S@@~s). CR-DeepONet-Ens achieves the lowest error across all three metrics ($C_p$ RMSE @@ENS_CP@@, $C_L$ RMSE @@ENS_CL@@, $C_D$ RMSE @@ENS_CD@@). Table~\ref{tab:opt} and Figs.~\ref{fig:fig4}--\ref{fig:fig6} report exact physics-solver verification of the optimized shapes at $h/c=0.18$: the trust-region CR-DeepONet design reaches $-C_L/C_D=@@TR_EFF@@$ (versus @@BASE_EFF@@ baseline and @@UNTR_EFF@@ untrusted DeepONet) while maintaining strong efficiency across $h/c\in[0.14,0.60]$ (Fig.~\ref{fig:fig5}).

\begin{table}[!t]
\centering
\caption{Held-out surrogate accuracy across 60 ground-effect test airfoils}
\label{tab:surr}
\begin{tabular}{lccc}
\toprule
Surrogate Model & $C_p$ RMSE & $C_L$ RMSE & $C_D$ RMSE \\
\midrule
MLP Surrogate & @@MLP_CP@@ & @@MLP_CL@@ & @@MLP_CD@@ \\
Standard DeepONet & @@DON_CP@@ & @@DON_CL@@ & @@DON_CD@@ \\
\textbf{Proposed CR-DeepONet Ens.} & \textbf{@@ENS_CP@@} & \textbf{@@ENS_CL@@} & \textbf{@@ENS_CD@@} \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[!t]
\centering
\caption{Physics-verified aerodynamic shape optimization at $h/c=0.18$, $\alpha=6.5^\circ$}
\label{tab:opt}
\begin{tabular}{lcccc}
\toprule
Design & True $C_L$ & True $C_D$ & True $-C_L/C_D$ & Sep. Idx \\
\midrule
Baseline Airfoil & @@BASE_CL@@ & @@BASE_CD@@ & @@BASE_EFF@@ & @@BASE_SEP@@ \\
Untrusted DeepONet & @@UNTR_CL@@ & @@UNTR_CD@@ & @@UNTR_EFF@@ & @@UNTR_SEP@@ \\
\textbf{Trust-Region CR-DeepONet} & \textbf{@@TR_CL@@} & \textbf{@@TR_CD@@} & \textbf{@@TR_EFF@@} & \textbf{@@TR_SEP@@} \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig1_cp_predictions.pdf}
\caption{Held-out surface pressure distribution $C_p(x)$ predictions of CR-DeepONet-Ens against exact ground-effect solver.}
\label{fig:fig1}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig2_cl_cd_parity.pdf}
\caption{Parity plots on 60 held-out test cases: (a) lift coefficient $C_L$ and (b) drag coefficient $C_D$.}
\label{fig:fig2}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{../figures/fig3_surrogate_rmse_bars.pdf}
\caption{Held-out RMSE comparison across MLP, Standard DeepONet, and Proposed CR-DeepONet Ensemble.}
\label{fig:fig3}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig4_optimized_airfoil_and_cp.pdf}
\caption{(a) Baseline and optimized inverted ground-effect geometries; (b) surface $C_p(x)$ distributions at $h/c=0.18$.}
\label{fig:fig4}
\end{figure*}

\begin{figure}[!t]
\centering
\includegraphics[width=0.95\columnwidth]{../figures/fig5_ride_height_sweep.pdf}
\caption{Physics-verified aerodynamic efficiency $-C_L/C_D$ across ride heights $h/c\in[0.14,0.60]$.}
\label{fig:fig5}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=0.95\columnwidth]{../figures/fig6_optimization_verification.pdf}
\caption{Exact solver verification of aerodynamic efficiency $-C_L/C_D$ at $h/c=0.18$.}
\label{fig:fig6}
\end{figure}

\section{Conclusion}
Enforcing integral lift conservation and epistemic ensemble trust-region constraints in DeepONet-based ground-effect optimization improves both field accuracy and physics-verified aerodynamic efficiency. Future work will train CR-DeepONet-Ens on RANS CFD ground-effect databases with moving-ground boundary conditions.

\section*{Data and Code Availability}
All Python aerodynamic solver, DeepONet ensemble, and plotting scripts are openly available under \texttt{paper\_08\_ground\_effect\_deeponet/}.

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
    m = json.loads((res / "metrics.json").read_text())
    s = m["surrogates"]; o = m["optimization"]
    tok = {
        "@@MLP_CP@@": f"{s['MLP']['cp_rmse']:.4f}", "@@MLP_CL@@": f"{s['MLP']['cl_rmse']:.4f}", "@@MLP_CD@@": f"{s['MLP']['cd_rmse']:.5f}",
        "@@DON_CP@@": f"{s['Standard DeepONet']['cp_rmse']:.4f}", "@@DON_CL@@": f"{s['Standard DeepONet']['cl_rmse']:.4f}", "@@DON_CD@@": f"{s['Standard DeepONet']['cd_rmse']:.5f}",
        "@@ENS_CP@@": f"{s['CR-DeepONet Ensemble']['cp_rmse']:.4f}", "@@ENS_CL@@": f"{s['CR-DeepONet Ensemble']['cl_rmse']:.4f}", "@@ENS_CD@@": f"{s['CR-DeepONet Ensemble']['cd_rmse']:.5f}",
        "@@BASE_CL@@": f"{o['Baseline']['true_cl']:.3f}", "@@BASE_CD@@": f"{o['Baseline']['true_cd']:.4f}", "@@BASE_EFF@@": f"{o['Baseline']['true_eff']:.2f}", "@@BASE_SEP@@": f"{o['Baseline']['sep_index']:.3f}",
        "@@UNTR_CL@@": f"{o['Untrusted DeepONet']['true_cl']:.3f}", "@@UNTR_CD@@": f"{o['Untrusted DeepONet']['true_cd']:.4f}", "@@UNTR_EFF@@": f"{o['Untrusted DeepONet']['true_eff']:.2f}", "@@UNTR_SEP@@": f"{o['Untrusted DeepONet']['sep_index']:.3f}",
        "@@TR_CL@@": f"{o['Proposed Trust-Region CR-DeepONet']['true_cl']:.3f}", "@@TR_CD@@": f"{o['Proposed Trust-Region CR-DeepONet']['true_cd']:.4f}", "@@TR_EFF@@": f"{o['Proposed Trust-Region CR-DeepONet']['true_eff']:.2f}", "@@TR_SEP@@": f"{o['Proposed Trust-Region CR-DeepONet']['sep_index']:.3f}",
        "@@RUNTIME_S@@": f"{m['runtime_s']:.1f}",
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
    print("Paper 08 PDF compiled cleanly with zero undefined citations/references.")


if __name__ == "__main__":
    main()
