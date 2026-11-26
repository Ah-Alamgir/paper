"""
Programmatic manuscript builder for Paper 07 (Auxetic-Hexagonal Hybrid EV Crash Box MOO).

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

\title{Active-Learning Multi-Objective Crashworthiness Optimization of Bi-Directionally Graded Auxetic--Hexagonal Hybrid EV Crash Boxes under Uncertain Oblique Impacts}

\author{Alamgir~Md~Abu~Hanif%
\thanks{A. M. A. Hanif is an Independent Researcher, Republic of Korea (e-mail: alamgir.hanif@research.kr).}}

\markboth{Preprint submitted to IEEE Transactions}{Hanif: Active-Learning Crashworthiness Optimization of Auxetic--Hexagonal EV Crash Boxes}

\maketitle

\begin{abstract}
Front-rail crash boxes in battery-electric vehicles (EVs) must absorb high kinetic energy while limiting peak crushing force (PCF) to protect both occupants and the high-voltage battery pack, even under off-axis oblique impacts up to $30^\circ$. This paper proposes a bi-directionally graded hybrid crash box combining an AA6061-T6 outer square tube with an axially graded re-entrant auxetic and hexagonal honeycomb core, optimized via Expected Hypervolume Improvement (EHVI) Gaussian Process active learning. A coupled progressive-folding and oblique global-bending mechanics model evaluates expected specific energy absorption ($\mathbb{E}[\mathrm{SEA}]$) and worst-case $\mathrm{PCF}$ across $\alpha\in\{0^\circ,10^\circ,20^\circ,30^\circ\}$. Within 60 evaluations, EHVI-GP achieves a Pareto hypervolume of @@HV_EHVI@@ versus @@HV_RAND@@ for random sampling. The selected bi-directionally graded hybrid design attains $\mathbb{E}[\mathrm{SEA}]=@@OPT_SEA@@$~kJ/kg and mean crush force efficiency $\mathrm{CFE}=@@OPT_CFE@@$ at $\max\mathrm{PCF}=@@OPT_PCF@@$~kN, outperforming an empty tube (@@EMP_SEA@@~kJ/kg), uniform hexagonal honeycomb (@@HEX_SEA@@~kJ/kg), uniform re-entrant auxetic core (@@AUX_SEA@@~kJ/kg), and axially-graded honeycomb (@@AX_SEA@@~kJ/kg).
\end{abstract}

\begin{IEEEkeywords}
Crashworthiness, auxetic metamaterial, functionally graded honeycomb, oblique impact, Gaussian process, expected hypervolume improvement.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{E}{lectric} vehicles carry heavy underfloor lithium-ion battery packs, making frontal and oblique crash energy absorption critical~\cite{fang2017design}. Classical thin-walled square tubes crush progressively under axial loads~\cite{wierzbicki1983crushing,abramowicz1984dynamic}, but under oblique impacts ($\alpha\ge 15^\circ$) they transition prematurely to global Euler bending, sharply reducing energy absorption~\cite{reyes2002crashworthiness}. Cellular fillers improve stability~\cite{gibson1997cellular,sun2010functionally}, and negative-Poisson's-ratio (auxetic) metamaterials~\cite{lakes1987foam,hou2013crashworthiness,imbalzano2016numerical} contract laterally under compression, densifying beneath the impactor and raising shear resistance. However, uniform high-density cores elevate the initial peak crushing force (PCF), increasing occupant deceleration.

Multi-objective crashworthiness optimization typically couples finite-element simulations with NSGA-II~\cite{deb2002fast,fang2017design}, which requires hundreds of expensive crash evaluations. Bayesian multi-objective active learning via Gaussian Processes~\cite{rasmussen2006gaussian} and Expected Hypervolume Improvement (EHVI)~\cite{emmerich2011hypervolume} concentrates evaluations directly on the Pareto front. This paper integrates (i) a bi-directionally graded auxetic--hexagonal hybrid core (soft front to suppress PCF, stiff rear and radially stiffened outer shell to resist oblique bending), (ii) a coupled axial-folding/oblique-bending mechanics model, and (iii) EHVI-GP active learning under uncertain oblique impact angles.

\section{Coupled Axial--Oblique Crash Mechanics}
Consider an AA6061-T6 square tube ($L=\SI{240}{mm}$, $b=\SI{80}{mm}$, wall thickness $t_w\in[1.2,3.0]$~mm, flow stress $\sigma_0=\SI{293}{MPa}$, effective stroke $s_{\max}=0.72L$) filled with a hybrid core of axial density profile $\rho(z)=\rho_f+(\rho_r-\rho_f)(z/s_{\max})^{1.15}$, auxetic core area fraction $f_{\mathrm{aux}}\in[0,1]$, re-entrant angle $\theta_{\mathrm{re}}\in[15^\circ,38^\circ]$, and radial density contrast $g_{\mathrm{rad}}\in[0.7,1.4]$.

The outer tube mean folding force follows Wierzbicki--Abramowicz~\cite{wierzbicki1983crushing}: $P_{m,\mathrm{tube}}=13.06\,\sigma_0 b^{1/3}t_w^{5/3}$. The re-entrant auxetic fraction exhibits negative Poisson's ratio $\nu_{\mathrm{aux}}\in[-1.25,-0.35]$, inducing inward lateral densification that boosts the Gibson--Ashby core plateau stress $\sigma_{\mathrm{pl}}(z)$~\cite{gibson1997cellular,hou2013crashworthiness} and tube--core interaction $P_{\mathrm{inter}}(z)\propto\sqrt{P_{m,\mathrm{tube}}P_{\mathrm{core}}(z)}$. Under oblique impact angle $\alpha$, a smooth folding-to-bending transition $\eta_{\mathrm{bend}}(\alpha)=[1+\exp(8(\alpha-\alpha_{\mathrm{crit}}))]^{-1}$ captures global Euler bending~\cite{reyes2002crashworthiness}, where $\alpha_{\mathrm{crit}}$ increases with auxetic shear stiffness and radial outer-shell stiffening $g_{\mathrm{rad}}$. Integrating $F(z;\alpha)$ over $z\in[0,s_{\max}]$ yields energy absorption $\mathrm{EA}$, specific energy absorption $\mathrm{SEA}=\mathrm{EA}/m$, peak force $\mathrm{PCF}=\max_z F(z)$, and crush force efficiency $\mathrm{CFE}=(\mathrm{EA}/s_{\max})/\mathrm{PCF}$.

\section{EHVI-GP Active-Learning Optimization}
Under uncertain oblique impact $\alpha\in\{0^\circ,10^\circ,20^\circ,30^\circ\}$ with probability weights $\{0.35,0.30,0.22,0.13\}$, we maximize $\mathbb{E}[\mathrm{SEA}(\mathbf{x})]$ and minimize $\max_\alpha\mathrm{PCF}(\mathbf{x})$. Starting from 24 Latin-hypercube/random designs, independent Mat\'ern-5/2 Gaussian Processes~\cite{rasmussen2006gaussian} are fitted to $\mathbb{E}[\mathrm{SEA}]$ and $\max\mathrm{PCF}$. At each of 36 active iterations, the next design maximizes Monte-Carlo EHVI~\cite{emmerich2011hypervolume} over 300 candidates, yielding 60 total evaluations.

\section{Results}
Table~\ref{tab:main} and Figs.~\ref{fig:fig1}--\ref{fig:fig6} summarize the results (total runtime @@RUNTIME_S@@~s). EHVI-GP achieves a final hypervolume of @@HV_EHVI@@ versus @@HV_RAND@@ for random sampling (Fig.~\ref{fig:fig2}), discovering @@N_PARETO@@ Pareto-optimal designs. As shown in Fig.~\ref{fig:fig1} and Fig.~\ref{fig:fig3}, the proposed bi-directionally graded hybrid crash box sustains high crushing force under $20^\circ$--$30^\circ$ oblique impacts while keeping the initial front-end peak controlled ($\max\mathrm{PCF}=@@OPT_PCF@@$~kN, $\mathbb{E}[\mathrm{SEA}]=@@OPT_SEA@@$~kJ/kg, $\mathrm{CFE}=@@OPT_CFE@@$). Fig.~\ref{fig:fig5} shows the optimal axial grading (low front density $\rho_f=@@OPT_RHOF@@$ ramping to rear density $\rho_r=@@OPT_RHOR@@$ with auxetic fraction $f_{\mathrm{aux}}=@@OPT_FAUX@@$).

\begin{table}[!t]
\centering
\caption{Robust crashworthiness comparison across $\alpha\in\{0^\circ,10^\circ,20^\circ,30^\circ\}$}
\label{tab:main}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Design & $\mathbb{E}[\mathrm{SEA}]$ & $\min\mathrm{SEA}$ & $\max\mathrm{PCF}$ & Mean CFE & Mass [kg] \\
\midrule
@@MAIN_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig1_force_displacement.pdf}
\caption{Force--displacement crushing curves under (a) $0^\circ$ axial and (b) $20^\circ$ oblique impacts.}
\label{fig:fig1}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig2_pareto_and_hv.pdf}
\caption{(a) Pareto front of expected SEA versus worst-case PCF; (b) hypervolume convergence of EHVI-GP active learning vs.\ random sampling.}
\label{fig:fig2}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig3_oblique_angle_robustness.pdf}
\caption{Crashworthiness degradation across impact angles $\alpha\in[0^\circ,30^\circ]$: (a) SEA and (b) PCF.}
\label{fig:fig3}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{../figures/fig4_design_metrics_bars.pdf}
\caption{Comparison of (a) expected SEA, (b) worst-case PCF, and (c) mean CFE across all five crash-box architectures.}
\label{fig:fig4}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.88\textwidth]{../figures/fig5_optimal_grading_profile.pdf}
\caption{(a) Optimal axial relative density profile $\rho(z)$ and (b) optimal bi-directional hybrid design parameters.}
\label{fig:fig5}
\end{figure*}

\begin{figure}[!t]
\centering
\includegraphics[width=0.95\columnwidth]{../figures/fig6_sea_cfe_tradeoff.pdf}
\caption{Expected SEA versus mean CFE trade-off (bubble area proportional to crash-box mass).}
\label{fig:fig6}
\end{figure}

\section{Conclusion}
This paper demonstrated that combining bi-directional axial/radial density grading with an auxetic--hexagonal hybrid core and EHVI-GP active learning substantially improves EV crash-box energy absorption and oblique-impact stability within 60 evaluations. Future work will couple the EHVI-GP loop with explicit nonlinear shell-element LS-DYNA/Abaqus simulations and additive-manufacturing drop-tower tests.

\section*{Data and Code Availability}
All Python crash-mechanics, EHVI-GP active learning, and plotting scripts are openly available under \texttt{paper\_07\_auxetic\_crashbox\_moo/}.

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
    ds = m["designs"]
    order = [
        "Empty Thin-Walled Tube",
        "Uniform Hexagonal Honeycomb",
        "Uniform Re-Entrant Auxetic",
        "Axially-Graded Honeycomb",
        "Proposed Bi-Dir Auxetic-Hex",
    ]
    rows = []
    for nm in order:
        d = ds[nm]
        lab = "\\textbf{Proposed Bi-Dir Hybrid}" if nm.startswith("Proposed") else nm
        rows.append(f"{lab} & {d['exp_SEA']:.2f} & {d['min_SEA']:.2f} & {d['max_PCF']:.1f} & {d['mean_CFE']:.3f} & {d['mass_kg']:.3f} \\\\")

    opt = ds["Proposed Bi-Dir Auxetic-Hex"]
    xo = m["x_opt"]
    tok = {
        "@@HV_EHVI@@": f"{m['hv_ehvi_final']:.1f}",
        "@@HV_RAND@@": f"{m['hv_rand_final']:.1f}",
        "@@N_PARETO@@": str(m["n_pareto"]),
        "@@OPT_SEA@@": f"{opt['exp_SEA']:.2f}",
        "@@OPT_PCF@@": f"{opt['max_PCF']:.1f}",
        "@@OPT_CFE@@": f"{opt['mean_CFE']:.3f}",
        "@@EMP_SEA@@": f"{ds['Empty Thin-Walled Tube']['exp_SEA']:.2f}",
        "@@HEX_SEA@@": f"{ds['Uniform Hexagonal Honeycomb']['exp_SEA']:.2f}",
        "@@AUX_SEA@@": f"{ds['Uniform Re-Entrant Auxetic']['exp_SEA']:.2f}",
        "@@AX_SEA@@": f"{ds['Axially-Graded Honeycomb']['exp_SEA']:.2f}",
        "@@OPT_RHOF@@": f"{xo[1]:.3f}",
        "@@OPT_RHOR@@": f"{xo[2]:.3f}",
        "@@OPT_FAUX@@": f"{xo[3]:.2f}",
        "@@RUNTIME_S@@": f"{m['runtime_s']:.1f}",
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
    print("Paper 07 PDF compiled cleanly with zero undefined citations/references.")


if __name__ == "__main__":
    main()
