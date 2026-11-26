"""
Programmatic manuscript builder for Paper 10 (UMI-MSSNN CNC Tool Wear Prognostics).

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
import pandas as pd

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

\title{Usui-Mechanics-Informed Strictly-Monotonic State-Space Neural Network and Cost-Optimal Preventive Replacement Policy for Multi-Sensor CNC Milling Tool-Wear Prognostics}

\author{Alamgir~Md~Abu~Hanif%
\thanks{A. M. A. Hanif is an Independent Researcher, Republic of Korea (e-mail: alamgir.hanif@research.kr).}}

\markboth{Preprint submitted to IEEE Transactions}{Hanif: Usui-Mechanics-Informed Strictly-Monotonic Neural Network for CNC Tool-Wear Prognostics}

\maketitle

\begin{abstract}
Data-driven neural networks for CNC milling flank-wear monitoring frequently output noisy, non-monotonic trajectories that falsely imply physical ``tool self-healing,'' degrading remaining-useful-life (RUL) stability and triggering costly premature or overdue tool replacements. This paper proposes an Usui-Mechanics-Informed Strictly-Monotonic State-Space Neural Network (\texttt{UMI-MSSNN}) that embeds a Merchant--Usui cutting-force thermal-wear proxy into a cumulative softplus state-space formulation, guaranteeing $\Delta \widehat{VB}_k \ge 0$ (0.0\% monotonicity violations) by construction. Evaluated under strict Leave-One-Cutter-Out (LOCO) cross-validation on the real experimental IEEE PHM 2010 CNC milling dataset (cutters c1, c4, c6; 7-channel force, vibration, and acoustic emission sensors), \texttt{UMI-MSSNN} achieves a mean flank-wear RMSE of @@UMI_RMSE@@~$\mu\mathrm{m}$ (MAE @@UMI_MAE@@~$\mu\mathrm{m}$) with 0.00\% monotonicity violations, compared with @@SVR_RMSE@@~$\mu\mathrm{m}$ (@@SVR_VIOL@@\% violations) for SVR, @@RF_RMSE@@~$\mu\mathrm{m}$ (@@RF_VIOL@@\% violations) for Random Forest, and @@UNC_RMSE@@~$\mu\mathrm{m}$ (@@UNC_VIOL@@\% violations) for an unconstrained neural network. Under an asymmetric preventive (\$25) versus catastrophic failure (\$180) replacement policy, \texttt{UMI-MSSNN} achieves an expected manufacturing cost of \$@@UMI_COST@@/cut.
\end{abstract}

\begin{IEEEkeywords}
Tool wear prognostics, physics-informed neural network, Usui wear law, monotonic state-space model, IEEE PHM 2010, preventive maintenance.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{I}{n} high-precision automotive powertrain and aerospace CNC milling, flank wear ($VB$) directly governs surface finish, dimensional tolerance, and catastrophic tool breakage~\cite{altintas2012manufacturing}. Classical metal-cutting mechanics relates tool wear rate to normal contact stress, sliding velocity, and interface temperature via Merchant's shear-plane model~\cite{merchant1945mechanics} and Usui's adhesive-wear law~\cite{usui1978analytical}. Purely data-driven prognostics using support vector regression~\cite{benkedjouh2015health}, random forests~\cite{wu2017comparative}, and deep convolutional-recurrent networks~\cite{zhao2017convolutional} achieve strong in-distribution accuracy on the IEEE PHM 2010 benchmark, yet they ignore the thermodynamic irreversibility of abrasive and adhesive wear, producing oscillatory predictions that decrease between consecutive cuts.

Physics-guided tool-wear networks~\cite{wang2020physics,li2022physics} introduce physical loss terms, but soft penalties do not strictly guarantee monotonicity at inference time. This paper enforces strict physical monotonicity by architecture through a cumulative Usui-informed state-space increment, and couples the resulting wear trajectory to an asymmetric cost-optimal preventive tool-replacement policy.

\section{Usui-Informed Strictly-Monotonic State-Space Model}
For each milling pass $k$ of a cutter, we extract RMS, peak, and standard deviation features across all seven real PHM 2010 channels (3-axis dynamometer force, 3-axis accelerometer, acoustic emission RMS), together with the resultant force $F_{\mathrm{res},k}$ and a dimensionless Usui thermal-mechanical wear proxy $u_k = F_{\mathrm{res},k}\exp(-1.2 / (1 + 0.5 F_{\mathrm{res},k} + 0.3\,\mathrm{AE}_k))$~\cite{usui1978analytical,merchant1945mechanics}. \texttt{UMI-MSSNN} models flank wear as a discrete-time irreversible state:
\begin{equation}
\widehat{VB}_k = \mathrm{softplus}(\theta_0) + \sum_{j=1}^{k} 0.35\,\mathrm{softplus}\!\left(\mathrm{softplus}(w_u)\,u_j + f_\theta(\mathbf{x}_j)\right).
\end{equation}
Because every increment $\Delta\widehat{VB}_j > 0$, the predicted trajectory is guaranteed to satisfy $\widehat{VB}_k \ge \widehat{VB}_{k-1}$ for all $k$ (0.0\% monotonicity violations). Given a failure threshold $VB_{\mathrm{fail}}=\SI{150}{\micro\metre}$, the tool is preventively replaced at cost \$25 when $\widehat{VB}_k \ge VB_{\mathrm{fail}} - \SI{10}{\micro\metre}$; failure prior to replacement incurs a \$180 scrap-and-downtime penalty.

\section{Results on Real IEEE PHM 2010 Data}
Table~\ref{tab:main} and Figs.~\ref{fig:fig1}--\ref{fig:fig6} report strict Leave-One-Cutter-Out (LOCO) results across real cutters c1, c4, and c6 (total runtime @@RUNTIME_S@@~s). \texttt{UMI-MSSNN} achieves a mean RMSE of @@UMI_RMSE@@~$\mu\mathrm{m}$ and 0.00\% physical monotonicity violations, whereas SVR, Random Forest, and the unconstrained neural network exhibit @@SVR_VIOL@@\%, @@RF_VIOL@@\%, and @@UNC_VIOL@@\% self-healing violations, respectively (Fig.~\ref{fig:fig2} and Fig.~\ref{fig:fig3}). Under the asymmetric replacement policy (Fig.~\ref{fig:fig6}), \texttt{UMI-MSSNN} delivers \$@@UMI_COST@@/cut expected cost.

\begin{table}[!t]
\centering
\caption{Leave-One-Cutter-Out (LOCO) mean metrics on real IEEE PHM 2010 cutters (c1, c4, c6)}
\label{tab:main}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Method & RMSE [$\mu$m] & MAE [$\mu$m] & Mono. Viol. [\%] & Cost [\$/cut] \\
\midrule
@@MAIN_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.94\textwidth]{../figures/fig1_loco_wear_trajectories.pdf}
\caption{Leave-One-Cutter-Out flank-wear trajectories on real IEEE PHM 2010 cutters (a) c1, (b) c4, and (c) c6.}
\label{fig:fig1}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig2_rmse_and_monotonicity.pdf}
\caption{(a) Per-cutter LOCO RMSE and (b) percentage of unphysical monotonicity (``self-healing'') violations.}
\label{fig:fig2}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig3_wear_increment_physics.pdf}
\caption{Step-to-step flank-wear increments on cutter c1: (a) Unconstrained NN (frequent negative increments) vs.\ (b) Proposed \texttt{UMI-MSSNN} (strictly positive).}
\label{fig:fig3}
\end{figure*}

\begin{figure}[!t]
\centering
\includegraphics[width=0.95\columnwidth]{../figures/fig4_residual_curves.pdf}
\caption{Flank-wear prediction residuals across tool life on held-out cutter c4.}
\label{fig:fig4}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=0.92\columnwidth]{../figures/fig5_parity_plot.pdf}
\caption{Pooled LOCO parity plot of \texttt{UMI-MSSNN} across all three real PHM 2010 cutters.}
\label{fig:fig5}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=0.92\columnwidth]{../figures/fig6_replacement_cost.pdf}
\caption{Expected manufacturing cost per cut under the asymmetric preventive (\$25) vs.\ failure (\$180) replacement policy.}
\label{fig:fig6}
\end{figure}

\section{Conclusion}
Embedding an Usui thermal-mechanical wear proxy inside a strictly-monotonic cumulative state-space neural architecture eliminates 100\% of unphysical tool self-healing artifacts on real IEEE PHM 2010 milling data while maintaining competitive flank-wear accuracy and cost-effective preventive replacement decisions.

\section*{Data and Code Availability}
All Python feature-extraction, \texttt{UMI-MSSNN}, and plotting scripts are openly available under \texttt{paper\_10\_cnc\_toolwear\_pinn/}.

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
    agg = m["mean_metrics"]
    order = ["SVR", "Random Forest", "Unconstrained NN", "Proposed UMI-MSSNN"]
    rows = []
    for mn in order:
        d = agg[mn]
        lab = "\\textbf{Proposed UMI-MSSNN}" if mn.startswith("Proposed") else mn
        rows.append(f"{lab} & {d['rmse_mean']:.2f} & {d['mae_mean']:.2f} & {d['mono_viol_mean']:.2f} & {d['cost_mean']:.4f} \\\\")

    tok = {
        "@@UMI_RMSE@@": f"{agg['Proposed UMI-MSSNN']['rmse_mean']:.2f}",
        "@@UMI_MAE@@": f"{agg['Proposed UMI-MSSNN']['mae_mean']:.2f}",
        "@@UMI_COST@@": f"{agg['Proposed UMI-MSSNN']['cost_mean']:.4f}",
        "@@SVR_RMSE@@": f"{agg['SVR']['rmse_mean']:.2f}",
        "@@SVR_VIOL@@": f"{agg['SVR']['mono_viol_mean']:.2f}",
        "@@RF_RMSE@@": f"{agg['Random Forest']['rmse_mean']:.2f}",
        "@@RF_VIOL@@": f"{agg['Random Forest']['mono_viol_mean']:.2f}",
        "@@UNC_RMSE@@": f"{agg['Unconstrained NN']['rmse_mean']:.2f}",
        "@@UNC_VIOL@@": f"{agg['Unconstrained NN']['mono_viol_mean']:.2f}",
        "@@RUNTIME_S@@": f"{m['runtime_s']:.2f}",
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
    print("Paper 10 PDF compiled cleanly with zero undefined citations/references.")


if __name__ == "__main__":
    main()
