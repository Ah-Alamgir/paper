"""
Programmatic manuscript builder for Paper 09 (SI-CC-EcoACC).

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

\title{Shockwave-Informed Chance-Constrained Predictive Eco-Approach and Departure Control for Battery Electric Vehicles in Mixed Signalized Urban Corridors}

\author{Alamgir~Md~Abu~Hanif%
\thanks{A. M. A. Hanif is an Independent Researcher, Republic of Korea (e-mail: alamgir.hanif@research.kr).}}

\markboth{Preprint submitted to IEEE Transactions}{Hanif: Shockwave-Informed Chance-Constrained Eco-Approach Control for BEVs}

\maketitle

\begin{abstract}
Connected eco-approach and departure controllers reduce electric vehicle (EV) energy consumption at signalized intersections by utilizing Signal Phase and Timing (SPaT) broadcasts. In mixed urban traffic, however, standing queues of human-driven vehicles block the stop bar well after the signal turns green; queue-unaware eco-controllers accelerate into the back of the queue and waste energy in abrupt braking. This paper proposes Shockwave-Informed Chance-Constrained Eco-Approach and Departure Control (\texttt{SI-CC-EcoACC}), which combines Lighthill--Whitham--Richards (LWR) kinematic shockwave queue-dissipation estimation with a 95\% chance-constraint clearance margin and regenerative-braking-aware speed planning. Evaluated across a five-intersection (\SI{2.5}{km}) urban corridor under low, medium, and high traffic densities and up to 60\% V2X packet dropout, \texttt{SI-CC-EcoACC} reduces medium-traffic BEV energy consumption to @@MED_PROP_WH@@~Wh/km versus @@MED_IDM_WH@@~Wh/km for Human IDM (@@SAVE_VS_IDM@@\% reduction), @@MED_GLOSA_WH@@~Wh/km for Deterministic GLOSA, and @@MED_MPC_WH@@~Wh/km for Queue-Unaware Eco-MPC, while cutting RMS jerk from @@MED_IDM_J@@ to @@MED_PROP_J@@~$\mathrm{m/s^3}$.
\end{abstract}

\begin{IEEEkeywords}
Eco-driving, battery electric vehicle, LWR shockwave, chance-constrained control, SPaT, intelligent driver model.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{S}{ignalized} urban arterials induce frequent stop-and-go waves that account for a large share of battery electric vehicle (BEV) energy consumption~\cite{sciarretta2015optimal,asadi2011predictive}. Green Light Optimal Speed Advisory (GLOSA) and predictive eco-approach controllers~\cite{asadi2011predictive,sun2018robust} use V2I SPaT messages to plan smooth green-wave trajectories. Yet in mixed traffic with human-driven vehicles~\cite{treiber2000congested}, queues form during red phases and clear via kinematic shockwaves~\cite{lighthill1955kinematic,richards1956shock,yang2017eco}. Ignoring stochastic queue dissipation causes eco-vehicles to brake abruptly behind discharging queues. Stochastic MPC~\cite{moser2018flexible} addresses uncertainty via chance constraints. This paper unifies LWR shockwave queue-clearance prediction, a 95\% Gaussian chance-constraint buffer, and regen-friendly BEV longitudinal control in \texttt{SI-CC-EcoACC}.

\section{Corridor, Shockwave, and BEV Powertrain Modeling}
A \SI{1850}{kg} compact-SUV BEV traverses five signalized intersections ($x_i\in\{450,950,1450,1950,2400\}$~m, cycle \SI{60}{s}, green \SI{28}{s}). Battery electrical power $P_{\mathrm{batt}}(v,a)$ models aerodynamic drag, rolling resistance, speed-dependent PMSM traction efficiency ($\eta_t\approx 0.89$), auxiliary load (\SI{1.2}{kW}), and low-speed-fading regenerative braking ($\eta_r=0.80$, capped at \SI{-45}{kW}).

At each intersection, LWR shockwave theory~\cite{lighthill1955kinematic,richards1956shock,yang2017eco} estimates queue length $q(t)$ and dissipation time $t_{\mathrm{clear}} = q_{\mathrm{arr}}(C-G)/(q_{\mathrm{sat}}-q_{\mathrm{arr}})$ with uncertainty $\sigma_q = 0.18\,q + 2.5$~m. To guarantee queue-free passage with 95\% probability, \texttt{SI-CC-EcoACC} shifts the target green-entry time by $t_{\mathrm{clear,cc}} = t_{\mathrm{clear}} + 1.645\,\sigma_q/10$ and computes a smooth regen-optimal reference speed bounded by an IDM safety filter~\cite{treiber2000congested}.

\section{Results}
Table~\ref{tab:main} and Figs.~\ref{fig:fig1}--\ref{fig:fig6} compare \texttt{SI-CC-EcoACC} against Human IDM, Deterministic GLOSA, and Queue-Unaware Eco-MPC across low, medium, and high traffic densities (total runtime @@RUNTIME_S@@~s). Under medium traffic, \texttt{SI-CC-EcoACC} achieves @@MED_PROP_WH@@~Wh/km (@@SAVE_VS_IDM@@\% below Human IDM) with @@MED_PROP_STOPS@@ full stops and RMS jerk @@MED_PROP_J@@~$\mathrm{m/s^3}$ (Fig.~\ref{fig:fig6}). Under 60\% V2X packet dropout (Fig.~\ref{fig:fig5}), \texttt{SI-CC-EcoACC} retains its energy advantage over all baselines.

\begin{table}[!t]
\centering
\caption{Corridor energy consumption, stops, travel time, and RMS jerk across traffic densities}
\label{tab:main}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Traffic & Controller & Wh/km & Time [s] & Stops & RMS Jerk \\
\midrule
@@MAIN_ROWS@@
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[!t]
\centering
\includegraphics[width=0.96\columnwidth]{../figures/fig1_spacetime_trajectories.pdf}
\caption{Space--time trajectories across the five-intersection urban corridor under medium traffic.}
\label{fig:fig1}
\end{figure}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{../figures/fig2_speed_and_accel.pdf}
\caption{Medium-traffic (a) speed and (b) longitudinal acceleration profiles across the corridor.}
\label{fig:fig2}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.88\textwidth]{../figures/fig3_ev_power_profile.pdf}
\caption{BEV battery electrical power showing reduced traction spikes and smooth regenerative braking for \texttt{SI-CC-EcoACC}.}
\label{fig:fig3}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.90\textwidth]{../figures/fig4_traffic_level_comparison.pdf}
\caption{(a) Energy consumption (Wh/km) and (b) full stops across low, medium, and high traffic densities.}
\label{fig:fig4}
\end{figure*}

\begin{figure}[!t]
\centering
\includegraphics[width=0.94\columnwidth]{../figures/fig5_v2x_dropout_robustness.pdf}
\caption{Energy consumption under 0--60\% V2X packet dropout (medium traffic).}
\label{fig:fig5}
\end{figure}

\begin{figure}[!t]
\centering
\includegraphics[width=0.94\columnwidth]{../figures/fig6_energy_comfort_tradeoff.pdf}
\caption{Energy consumption versus ride comfort (RMS jerk) trade-off under medium traffic.}
\label{fig:fig6}
\end{figure}

\section{Conclusion}
\texttt{SI-CC-EcoACC} integrates LWR shockwave queue-clearance prediction with a 95\% chance-constraint margin and regen-aware speed planning, cutting BEV urban energy consumption by @@SAVE_VS_IDM@@\% over human driving while improving ride comfort and remaining resilient to V2X packet dropout.

\section*{Data and Code Availability}
All Python corridor-simulation, LWR shockwave, and plotting scripts are openly available under \texttt{paper\_09\_shockwave\_eco\_acc/}.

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
    s = m["summary"]
    ctrls = ["Human IDM", "Deterministic GLOSA", "Queue-Unaware Eco-MPC", "Proposed SI-CC-EcoACC"]
    rows = []
    for li, lvl in enumerate(["low", "medium", "high"]):
        if li > 0:
            rows.append("\\midrule")
        for ci, c in enumerate(ctrls):
            d = s[lvl][c]
            lcol = f"\\multirow{{4}}{{*}}{{{lvl.capitalize()}}}" if ci == 0 else ""
            clab = "\\textbf{Proposed SI-CC-EcoACC}" if c.startswith("Proposed") else c
            rows.append(f"{lcol} & {clab} & {d['wh_per_km']:.2f} & {d['travel_time_s']:.1f} & {d['stops']} & {d['rms_jerk']:.3f} \\\\")

    med = s["medium"]
    save_pct = 100.0 * (med["Human IDM"]["wh_per_km"] - med["Proposed SI-CC-EcoACC"]["wh_per_km"]) / med["Human IDM"]["wh_per_km"]
    tok = {
        "@@MED_PROP_WH@@": f"{med['Proposed SI-CC-EcoACC']['wh_per_km']:.2f}",
        "@@MED_IDM_WH@@": f"{med['Human IDM']['wh_per_km']:.2f}",
        "@@MED_GLOSA_WH@@": f"{med['Deterministic GLOSA']['wh_per_km']:.2f}",
        "@@MED_MPC_WH@@": f"{med['Queue-Unaware Eco-MPC']['wh_per_km']:.2f}",
        "@@SAVE_VS_IDM@@": f"{save_pct:.1f}",
        "@@MED_IDM_J@@": f"{med['Human IDM']['rms_jerk']:.3f}",
        "@@MED_PROP_J@@": f"{med['Proposed SI-CC-EcoACC']['rms_jerk']:.3f}",
        "@@MED_PROP_STOPS@@": str(med["Proposed SI-CC-EcoACC"]["stops"]),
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
    print("Paper 09 PDF compiled cleanly with zero undefined citations/references.")


if __name__ == "__main__":
    main()
