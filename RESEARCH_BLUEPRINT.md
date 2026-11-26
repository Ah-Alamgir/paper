# মেকানিক্যাল ও অটোমোটিভ ইঞ্জিনিয়ারিংয়ে ১০টি শক্তিশালী কম্পিউটেশনাল রিসার্চ পেপারের বিস্তারিত ব্লুপ্রিন্ট

**প্রস্তাবিত একক লেখক (Sole Author):** `Alamgir Md Abu Hanif`  
**ম্যানুস্ক্রিপ্ট স্ট্যান্ডার্ড:** আন্তর্জাতিক পিয়ার-রিভিউড জার্নাল ফরম্যাট (Elsevier / IEEE LaTeX + Compiled PDF)  
**কম্পিউটেশনাল স্ট্যাক:** ১০০% ওপেন-সোর্স (`Python 3.12`, `NumPy`, `SciPy`, `PyTorch`, কাস্টম FEM/FVM/MPC সলভার ও ওপেন-অ্যাক্সেস বেঞ্চমার্ক ডেটাসেট)

> [!IMPORTANT]
> **ইউনিভার্সিটির নাম ছাড়া একক লেখক (Sole Author) হিসেবে পাবলিকেশনের নিয়ম:** আন্তর্জাতিক জার্নালগুলোতে (Elsevier, Springer, IEEE) লেখকের নামের নিচে অ্যাফিলিয়েশন ঘরটি একেবারে ফাঁকা রাখা যায় না, তবে **ইউনিভার্সিটির নাম দেওয়া বাধ্যতামূলক নয়**। আপনি সম্পূর্ণ বৈধভাবে নিচের ফরম্যাটটি ব্যবহার করতে পারবেন:  
> **Author:** `Alamgir Md Abu Hanif`  
> **Affiliation:** `Independent Researcher, Republic of Korea` (অথবা আপনার শহরের নামসহ `Independent Researcher, [City], Republic of Korea`) এবং একটি ফ্রি **ORCID iD**।  
> যেহেতু আমাদের ১০টি পেপারেই ইউনিভার্সিটির কোনো ল্যাব ফান্ড, প্রফেসরের ডেটা বা পেইড/স্টুডেন্ট লাইসেন্সের সফটওয়্যার (যেমন ANSYS/MATLAB Student) ব্যবহার না করে **১০০% ওপেন-সোর্স Python কোড এবং পাবলিক ডেটাসেট** ব্যবহৃত হবে, তাই স্বাধীন গবেষক হিসেবে একাই পেপার সাবমিট করতে কোনো আইনি বা একাডেমিক বাধা নেই। এছাড়া Elsevier ও Springer-এর হাইব্রিড SCI-E জার্নালগুলোতে **Subscription (Non-Open Access)** অপশনে সাবমিট করলে পাবলিকেশন ফি সম্পূর্ণ **\$0 (বিনামূল্যে)**।

---

## সামগ্রিক গবেষণা ও পেপার তৈরির পাইপলাইন

প্রতিটি পেপার যেন পিয়ার-রিভিউতে টিকে থাকে এবং রিভিউয়ারদের প্রশ্নের উত্তর দিতে পারে, সেজন্য কোনো কাল্পনিক সংখ্যা ব্যবহার না করে নিচের ওয়ার্কফ্লো অনুসরণ করা হবে:

```mermaid
flowchart LR
    A["1. Verified Baseline & Gap"] --> B["2. Mathematical Formulation"]
    B --> C["3. Open-Source Python Solver / ML"]
    C --> D["4. Benchmark Execution & Ablation"]
    D --> E["5. 300-DPI Vector Figures & Stats"]
    E --> F["6. IEEE / Elsevier LaTeX + PDF"]
```

---

## একনজরে ১০টি নির্বাচিত রিসার্চ টপিক (Master Summary)

| ক্রম | গবেষণা ক্ষেত্র (Sub-field) | প্রস্তাবিত পেপারের সংক্ষিপ্ত বিষয় | ডেটাসেট / ফিজিক্স সলভার | টার্গেট Q1/Q2 জার্নাল (\$0 APC অপশনসহ) |
| :--- | :--- | :--- | :--- | :--- |
| **01** | EV Battery Prognostics | ইলেকট্রোকেমিক্যাল-কনস্ট্রেইনড PINN ও কনফরমাল আনসার্টেইন্টি দিয়ে ব্যাটারির SOH ও Knee-Point পূর্বাভাস | NASA PCoE, CALCE ও XJTU/Zenodo পাবলিক ডেটাসেট | *Journal of Energy Storage*, *Applied Energy*, *Energy* |
| **02** | EV Thermal Management | ফাস্ট-চার্জিংয়ে অসম তাপমাত্রার (Non-Uniform Heat) জন্য ম্যানুফ্যাকচারিং-নিয়ন্ত্রিত লিকুইড কোল্ড-প্লেট টপোলজি অপ্টিমাইজেশন | 2D Conjugate Navier–Stokes (Brinkman FVM) সলভার | *Applied Thermal Engineering*, *Int. J. Heat Mass Transfer* |
| **03** | Vehicle Dynamics & Control | অ্যাকচুয়েটর ডিলে ও পরিবর্তনশীল ওজনের (Uncertain Mass) অধীনে নন-লিনিয়ার হাফ-কার অ্যাক্টিভ সাসপেনশনের রোবাস্ট প্রিভিউ MPC | 4-DOF Half-Car ODE + ISO 8608 Road + ISO 2631-1 | *Control Engineering Practice*, *Vehicle System Dynamics*, *IJAT* |
| **04** | EV Braking & Powertrain | টায়ার-রোড স্লিপ সেফটি এবং লিথিয়াম-প্লেটিং এজিং একত্রে বিবেচনা করে রিজেনারেটিভ-হাইড্রোলিক ব্রেকিং কন্ট্রোল | WLTP/UDDS + Dugoff/Pacejka Tire + Aging Model | *Energy*, *IEEE Trans. Vehicular Tech.*, *Proc. IMechE Part D* |
| **05** | Predictive Maintenance | পরিবর্তনশীল স্পিড ও তীব্র নয়েজে ফিজিক্স-গাইডেড হারমোনিক-অ্যাটেনশন নেটওয়ার্কের মাধ্যমে বেয়ারিং ফল্ট ডায়াগনসিস | CWRU ও Ottawa Variable-Speed পাবলিক ভাইব্রেশন ডেটা | *Mechanical Systems and Signal Processing*, *ISA Transactions* |
| **06** | Structural Optimization | অনিশ্চিত মাল্টি-অ্যাক্সিস অটোমোটিভ লোডের অধীনে স্ট্রেস এবং বাকলিং-কনস্ট্রেইনড রোবাস্ট টপোলজি অপ্টিমাইজেশন | 2D Plane-Stress Sparse FEM + Eigen-Buckling + MMA | *Structural and Multidisciplinary Optimization*, *JMST* |
| **07** | EV Crashworthiness | তির্যক সংঘর্ষে ($0^\circ\text{–}30^\circ$) ফাংশনালি গ্রেডেড অক্সেটিক-হানিকম্ব EV ক্র্যাশ বক্সের মাল্টি-অবজেক্টিভ অপ্টিমাইজেশন | নন-লিনিয়ার এল্যাস্টো-প্লাস্টিক শেল/বিম সলভার + Kriging + NSGA-II | *Thin-Walled Structures*, *Int. J. Crashworthiness*, *IJAT* |
| **08** | Automotive Aerodynamics | গ্রাউন্ড-ইফেক্টে (EV Underbody/Wing) ভর ও ভরবেগ সংরক্ষণশীল নিউরাল অপারেটর সারোগেট দিয়ে শেপ অপ্টিমাইজেশন | AirfRANS / Coupled Panel–Boundary-Layer Solver | *Engineering Applications of AI*, *Physics of Fluids* |
| **09** | Connected EV & Eco-Driving | ট্রাফিক সিগন্যালে অনিশ্চিত গাড়ির সারি (Queue Shockwave) বিবেচনায় কানেক্টেড EV-এর চান্স-কনস্ট্রেইনড Eco-ACC | LWR Shockwave + Microscopic Traffic + EV Loss Map | *Transportation Research Part C/D*, *Energy*, *IEEE T-ITS* |
| **10** | Smart Manufacturing | কাটিং মেকানিক্স ও মনোটোনিক স্টেট-স্পেস PINN দিয়ে CNC মিলিং টুল ওয়্যার পূর্বাভাস ও কস্ট-অপ্টিমাল প্রতিস্থাপন | IEEE PHM 2010 / NASA CNC Milling পাবলিক ডেটাসেট | *Journal of Manufacturing Systems*, *J. Manuf. Processes* |

---

## প্রতিটি টপিকের বিস্তারিত রিসার্চ গ্যাপ, বেসলাইন ও উন্নয়ন পরিকল্পনা

### পেপার ০১: ইলেকট্রিক ভেহিকল (EV) লিথিয়াম-আয়ন ব্যাটারির SOH এবং Knee-Point পূর্বাভাস
**Proposed English Title:** *Electrochemically Constrained Physics-Informed Residual Network with Split-Conformal Uncertainty Quantification for Knee-Aware Lithium-Ion Battery State-of-Health Estimation*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Wang, F., Zhai, Z., Zhao, Z., Di, Y., & Chen, X. (2024). *Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis*. **Nature Communications**, 15(1), 4332. DOI: `10.1038/s41467-024-48779-z`.
  2. Tian, Y., Dong, Q., Tian, J., Li, X., Li, G., & Mehran, K. (2023). *Capacity estimation of lithium-ion batteries based on optimized charging voltage section and virtual sample generation*. **Applied Energy**, 332, 120513.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  সাম্প্রতিক PINN মডেলগুলো (যেমন Wang et al., 2024) ব্যাটারির ক্ষয়কে একটি সাধারণ একক-ধাপ অভিজ্ঞতামূলক সমীকরণ (single-regime monotonic state-space ODE) দিয়ে মডেল করে। কিন্তু বাস্তবে EV ব্যাটারি দীর্ঘদিন চলার পর হঠাৎ **"Knee-Point"** (SEI বৃদ্ধির পর অ্যানোডে লিথিয়াম প্লেটিং ও অ্যাক্টিভ ম্যাটেরিয়াল লসের কারণে দ্রুত ক্যাপাসিটি পতন) প্রদর্শন করে, যেখানে সাধারণ PINN-এর প্রেডিকশন এরর ২–৩ গুণ বেড়ে যায়। পাশাপাশি, বিদ্যমান ডিপ লার্নিং মডেলগুলো শুধু একটি পয়েন্ট প্রেডিকশন দেয়—বাস্তব BMS-এর সেফটির জন্য গ্যারান্টিযুক্ত আনসার্টেইন্টি ইন্টারভ্যাল (Distribution-free Confidence Bound) দেয় না।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. আংশিক চার্জিং কার্ভ (৩.৮V–৪.১V) থেকে **Incremental Capacity ($dQ/dV$)** পিক-শিফট এবং ইন্টারনাল রেজিস্ট্যান্স ফিচার এক্সট্রাক্ট করে একটি **Two-Regime (SEI + Accelerated Plating Transition) ফিজিক্স রেসিডুয়াল লস** তৈরি করা:
     $$\mathcal{L}_{\text{phys}} = \left\| \frac{\partial \widehat{\text{SOH}}}{\partial n} + \alpha_1 n^{\beta - 1} + \alpha_2 \sigma\big(\kappa(n - n_{\text{knee}})\big)\exp\big(\gamma(n - n_{\text{knee}})\big) \right\|_2^2 + \lambda_{\text{IC}} \left\| \max\left(0, -\frac{\partial \widehat{\text{SOH}}}{\partial P_{\text{IC}}}\right) \right\|_2^2$$
  2. এর সাথে **Adaptive Split-Conformal Prediction** যুক্ত করা, যা কোনো গাউসিয়ান অনুমান ছাড়াই $95\%$ কভারেজ গ্যারান্টিসহ SOH ও RUL বাউন্ড প্রদান করবে।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  NASA PCoE (`B0005, B0006, B0007, B0018`) এবং CALCE (`CS2_35–CS2_38`) / Zenodo ওপেন ডেটাসেটে সাধারণ MLP, BiLSTM, GPR, এবং Baseline PINN (Wang et al., 2024)-এর সাথে RMSE, MAPE, Knee-Point Detection Error এবং Interval Coverage তুলনা।

---

### পেপার ০২: ফাস্ট-চার্জিংয়ে অসম তাপ উৎপাদনের জন্য EV লিকুইড কোল্ড-প্লেটের টপোলজি অপ্টিমাইজেশন
**Proposed English Title:** *Length-Scale-Constrained Conjugate Thermo-Fluid Topology Optimization of EV Battery Cold Plates under Spatially Non-Uniform Fast-Charging Heat Generation*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Mo, X., Zhi, H., Xiao, Y., et al. (2021). *Topology optimization of cooling plates for battery thermal management*. **International Journal of Heat and Mass Transfer**, 178, 121612. DOI: `10.1016/j.ijheatmasstransfer.2021.121612`.
  2. Wu, Z., Liu, Z., Li, Y., et al. (2024). *Topological optimization and thermal performance of cold plates for lithium-ion battery with non-uniform heat sources*. **Applied Thermal Engineering**, 254, 123922. DOI: `10.1016/j.applthermaleng.2024.123922`.
  3. Wang, Y., Yu, M., Fan, H., & Chung, J. D. (2025). *Multi-objective topology optimization of cold plates for enhanced battery thermal management in electric vehicles*. **Case Studies in Thermal Engineering**, 66, 105794. DOI: `10.1016/j.csite.2025.105794`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  উচ্চ সি-রেট (3C–4C) ফাস্ট চার্জিংয়ের সময় পাউচ বা প্রিজম্যাটিক ব্যাটারি সেলের ট্যাব (Current-collecting tabs) অঞ্চলে কোর অঞ্চলের চেয়ে ২.৫–৪ গুণ বেশি ওহমিক তাপ উৎপন্ন হয়। প্রচলিত Brinkman-penalty টপোলজি অপ্টিমাইজেশনগুলো হয় সুষম তাপ ধরে ডিজাইন করে, নতুবা অসম তাপে অতি-সূক্ষ্ম ধূসর (grey-scale) ও মৃত শাখা (dead-end micro-branches) তৈরি করে যা CNC মিলিং বা স্ট্যাম্পিংয়ে তৈরি করা অসম্ভব এবং কুল্যান্টের ফ্লো রেট পরিবর্তন হলে পারফরম্যান্স নষ্ট হয়ে যায়।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. ট্যাব-কেন্দ্রিক স্পেশিয়ালি নন-ইউনিফর্ম হিট সোর্স $q'''(x,y)$ এর অধীনে **Darcy–Brinkman Navier–Stokes + Advection–Diffusion** কনজুগেট হিট ট্রান্সফার সলভার তৈরি করা।
  2. অবজেক্টিভ ফাংশনে গড় তাপমাত্রার বদলে **$p$-Norm Maximum Temperature + Spatial Temperature Variance ($\sigma_T^2$) + Viscous Pumping Power ($\Phi_{\text{diss}}$)** একত্রে যুক্ত করা এবং **Geometric Length-Scale / Eroded-Dilated Robust Projection** প্রয়োগ করা যাতে ন্যূনতম চ্যানেল প্রস্থ ম্যানুফ্যাকচারিং সীমার নিচে না নামে।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  Parallel Straight Channel, Serpentine Channel এবং Standard SIMP TO-এর বিপরীতে বিভিন্ন Reynolds Number ($\text{Re} = 200\text{–}1500$) ও C-rate-এ $\Delta T_{\max}$, $\Delta P$, এবং Performance Evaluation Criterion ($\text{PEC} = (\text{Nu}/\text{Nu}_0)/(\text{f}/\text{f}_0)^{1/3}$) যাচাই।

---

### পেপার ০৩: অ্যাকচুয়েটর ডিলে ও পরিবর্তনশীল ভরের অধীনে হাফ-কার অ্যাক্টিভ সাসপেনশনের রোবাস্ট প্রিভিউ MPC
**Proposed English Title:** *Delay-Compensated Adaptive Preview Model Predictive Control for Nonlinear Half-Car Active Suspension under Uncertain Payload and Noisy Road Profile Estimation*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Kim, H., Lee, J., Kim, S., et al. (2023). *Model predictive control of a semi-active suspension with a shift delay compensation using preview road information*. **Control Engineering Practice**, 137, 105584. DOI: `10.1016/j.conengprac.2023.105584`.
  2. Theunissen, J., Sorniotti, A., Gruber, P., et al. (2021). *Preview-based techniques for vehicle suspension control: a state-of-the-art review*. **Annual Reviews in Control**, 51, 206–235. DOI: `10.1016/j.arcontrol.2021.03.010`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  ক্যামেরা বা LiDAR দিয়ে সামনের রাস্তার বাম্প আগে থেকেই দেখে (Road Preview) সাসপেনশন কন্ট্রোল করলে রাইড কমফোর্ট অনেক বাড়ে। কিন্তু বাস্তবে তিনটি সমস্যা একসাথে ঘটে: (১) অ্যাকচুয়েটরের টাইম-ডিলে ($\tau_a \approx 15\text{–}35\,\text{ms}$) ও ফোর্স স্যাচুরেশন, (২) যাত্রী ও মালামালের কারণে গাড়ির Sprung Mass ও Pitch Inertia-র $\pm 30\%$ অনিশ্চয়তা, এবং (৩) সেন্সরের প্রিভিউ নয়েজ ও ল্যাটেন্সি শিফট। বিদ্যমান প্রিভিউ MPC গুলো নির্দিষ্ট ভর বা নয়েজহীন প্রিভিউ ধরে কাজ করে, ফলে টাইম-শিফট ভুল হলে ফেজ-মিসম্যাচের কারণে উল্টো ঝাঁকুনি বেড়ে যায়।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. **Dual Extended/Recursive Least-Squares Mass-Pitch Estimator** যুক্ত করা যা রিয়েল-টাইমে সাসপেনশন ডিফ্লেকশন ও অ্যাক্সিলারেশন থেকে গাড়ির পরিবর্তনশীল ভর প্রাক্কলন করবে।
  2. **Padé/State-Augmented Actuator Delay Compensation** এবং প্রিভিউ সেন্সরের অনিশ্চয়তা মোকাবিলায় **Covariance-Weighted Preview Horizon Attenuation** সহ Constrained Quadratic MPC প্রণয়ন করা।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  4-DOF নন-লিনিয়ার স্টিফনেস/ড্যাম্পিং হাফ-কার মডেলে ISO 8608 (Class B, C, D) র‍্যান্ডম রোড এবং স্পিড-বাম্প ট্রানজিয়েন্টে Passive, Skyhook, LQR, এবং Nominal Preview-MPC-এর সাথে **ISO 2631-1 Frequency-Weighted RMS Acceleration**, Pitch Acceleration, Dynamic Tire Load ও Actuator Power তুলনা।

---

### পেপার ০৪: স্লিপ সেফটি ও ব্যাটারি লিথিয়াম-প্লেটিং সচেতন রিজেনারেটিভ-হাইড্রোলিক ব্রেকিং কন্ট্রোল
**Proposed English Title:** *Slip-Constrained and Lithium-Plating-Aware Hierarchical Predictive Torque Allocation for Blended Regenerative–Friction Braking in Electric Vehicles*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Wu, J., Wang, X., Li, L., et al. (2018). *Hierarchical control strategy with battery aging consideration for hybrid electric vehicle regenerative braking control*. **Energy**, 145, 301–312. DOI: `10.1016/j.energy.2017.12.138`.
  2. Majumdar, S., & Nazari, A. (2024). *Sliding Mode Wheel Slip Control for Regenerative Braking of an All-Wheel-Drive Electric Vehicle*. **ASME Letters in Dynamic Systems and Control**, 4(2). DOI: `10.1115/1.4064346`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  রিজেনারেটিভ ব্রেকিং পেপারগুলো দুটি বিচ্ছিন্ন ধারায় বিভক্ত: একদল শুধু বেশি শক্তি পুনরুদ্ধারের (Energy Recovery) চেষ্টা করে কিন্তু কম তাপমাত্রায় ($<10^\circ\text{C}$) বা উচ্চ SOC-তে ব্রেকিংয়ের তীব্র চার্জিং কারেন্ট স্পাইক যে অ্যানোডে **লিথিয়াম প্লেটিং ও দ্রুত ক্যাপাসিটি ক্ষয়** ঘটায় তা উপেক্ষা করে; অন্যদল শুধু ব্যাটারি এজিং দেখে কিন্তু ভেজা বা পিচ্ছিল রাস্তায় ($\mu = 0.2\text{–}0.4$) চাকার লঙ্গিটিউডিনাল স্লিপ রেশিও ($\lambda$) ও মোটর-হাইড্রোলিক অ্যাকচুয়েটর রেসপন্স গ্যাপ বিবেচনা করে না।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  একটি **Two-Layer Hierarchical Controller** তৈরি করা:
  - **Upper Layer (Aging- vs. Energy-Optimal MPC):** তাপমাত্রা ও SOC-নির্ভর অ্যানোড ওভারপটেনশিয়াল/প্লেটিং সীমা ও Arrhenius ক্যাপাসিটি-ফেড কস্ট মিনিমাইজ করে ফ্রন্ট/রিয়ার মোটর ও ফ্রিকশন ব্রেকের টর্ক বণ্টন করবে (ECE R13 ব্রেকিং স্ট্যাবিলিটি বাউন্ডসহ)।
  - **Lower Layer (Fast Wheel-Slip Barrier Controller):** অ্যাকচুয়েটর ব্যান্ডউইথের পার্থক্য (মোটর $\sim 10\,\text{ms}$ বনাম হাইড্রোলিক $\sim 80\,\text{ms}$) পূরণ করে পিচ্ছিল রাস্তায় চাকা লক হওয়া রোধ করবে।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  WLTP, UDDS ড্রাইভ সাইকেল এবং জরুরি $\mu$-jump (শুকনো থেকে ভেজা রাস্তা) ব্রেকিং সিনারিওতে Rule-based, Maximum-Regen, এবং Aging-Unaware MPC-এর সাথে Net Recovered Energy, Capacity Loss per $1000\,\text{km}$, এবং Stopping Distance তুলনা।

---

### পেপার ০৫: পরিবর্তনশীল স্পিড ও তীব্র নয়েজে ফিজিক্স-গাইডেড বেয়ারিং ফল্ট ডায়াগনসিস
**Proposed English Title:** *Physics-Guided Harmonic-Order Attention Network with Domain-Invariant Contrastive Alignment for Rolling Bearing Fault Diagnosis under Time-Varying Speeds and Heavy Noise*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Zhong, H., Lin, J., Gao, R., et al. (2024). *Fault diagnosis of rolling bearings under variable conditions based on unsupervised domain adaptation method*. **Mechanical Systems and Signal Processing**, 215, 111430. DOI: `10.1016/j.ymssp.2024.111430`.
  2. Zhang, W., Li, C., Peng, G., Chen, Y., & Zhang, Z. (2018). *A deep convolutional neural network with new training methods for bearing fault diagnosis under noisy environment and different working load*. **Mechanical Systems and Signal Processing**, 100, 439–453. DOI: `10.1016/j.ymssp.2017.06.022`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  স্ট্যান্ডার্ড CNN/Transformer মডেলগুলো স্থির স্পিডে CWRU ডেটাসেটে ৯৯% অ্যাকুরেসি পেলেও যখন শ্যাফটের ঘূর্ণনগতি সময়ের সাথে বদলায় (Time-varying RPM—যেমন EV ট্রাকশন মোটরে অ্যাক্সিলারেশন/ডিসিলারেশন) এবং ইন্ডাস্ট্রিয়াল নয়েজ তীব্র হয় ($\text{SNR} = -4\,\text{dB}$ থেকে $0\,\text{dB}$), তখন স্পেকট্রাল স্মিয়ারিংয়ের (Spectral Smearing) কারণে অ্যাকুরেসি মারাত্মকভাবে কমে যায়। এছাড়া ব্ল্যাক-বক্স ডোমেইন অ্যাডাপ্টেশন মডেলগুলো বেয়ারিংয়ের জ্যামিতিক ফল্ট ফ্রিকোয়েন্সি (BPFO, BPFI, BSF) বোঝে না।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. ট্যাকোমিটার বা ইনস্ট্যান্টেনিয়াস শ্যাফট ফেজ থেকে সিগন্যালকে **Computed Order Tracking (Angular Resampling)** ও **Squared Envelope Spectrum (SES)** ডোমেইনে নিয়ে আসা।
  2. বেয়ারিংয়ের তাত্ত্বিক ফল্ট অর্ডার ($O_{\text{BPFO}}, O_{\text{BPFI}}, O_{\text{BSF}}$ এবং তাদের হারমোনিক্স $k \cdot O_f$) সরাসরি একটি **Learnable Lorentzian/Gaussian Harmonic Comb Attention Layer**-এ এম্বেড করা এবং আনলেবেলড টার্গেট লোডের জন্য **Physics-Consistent Contrastive Domain Alignment** যুক্ত করা।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  পাবলিক **CWRU Cross-Load Dataset** এবং **University of Ottawa Time-Varying Speed Bearing Dataset**-এ WDCNN, ResNet-18, DANN, এবং Spectral Kurtosis বেসলাইনের বিপরীতে ক্রস-ডোমেইন অ্যাকুরেসি, $-6\,\text{dB}$ থেকে $+6\,\text{dB}$ নয়েজ রোবাস্টনেস এবং ইন্টারপ্রিটেবল ফল্ট-অর্ডার অ্যাটেনশন ম্যাপ প্রদর্শন।

---

### পেপার ০৬: অনিশ্চিত মাল্টি-অ্যাক্সিস লোডের অধীনে স্ট্রেস ও বাকলিং-কনস্ট্রেইনড স্ট্রাকচারাল টপোলজি অপ্টিমাইজেশন
**Proposed English Title:** *Robust Stress- and Linearized-Buckling-Constrained Structural Topology Optimization of Lightweight Automotive Components under Directional Load Uncertainty*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Ferrari, F., & Sigmund, O. (2019). *Revisiting topology optimization with buckling constraints*. **Structural and Multidisciplinary Optimization**, 59(5), 1401–1415. DOI: `10.1007/s00158-019-02253-3`.
  2. Zhai, X., Chen, F., & Wu, J. (2021). *Alternating optimization of design and stress for stress-constrained topology optimization*. **Structural and Multidisciplinary Optimization**, 64, 2323–2342. DOI: `10.1007/s00158-021-02985-1`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  অটোমোটিভ লাইটওয়েট পার্টস (যেমন সাসপেনশন কন্ট্রোল আর্ম বা মাউন্টিং ব্র্যাকেট) ডিজাইনে সাধারণ কমপ্লায়েন্স মিনিমাইজেশন (SIMP) ব্যবহার করলে সরু রড-সদৃশ মেম্বার এবং শার্প রি-এন্ট্রান্ট কর্নার তৈরি হয়। এতে একদিকে **ভন মিসেস স্ট্রেস কনসেনট্রেশন (Yield Failure)** ঘটে, অন্যদিকে কম্প্রেসিভ লোডে **লোকাল/গ্লোবাল বাকলিং** হয়। সবচেয়ে বড় ঘাটতি হলো: ব্রেকিং ও কর্নারিংয়ের সময় লোডের দিক ও মান সামান্য ($\pm 10^\circ\text{–}15^\circ$) পরিবর্তিত হলেই ডিটারমিনিস্টিক অপ্টিমাইজড স্ট্রাকচারের ক্রিটিক্যাল বাকলিং ফ্যাক্টর ৪০–৫০% ধসে পড়ে।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  লোডের দিক ও মানের স্টোকাস্টিক অনিশ্চয়তাকে ** Taylor/Quadrature Perturbation (অথবা Worst-Case Ellipsoidal Load Set)** হিসেবে মডেল করে একযোগে:
  1. **$qp$-Relaxed $p$-Norm Global von Mises Stress Constraint** ($\sigma_{PN} \le \sigma_{\text{allow}}$), এবং
  2. **Kreisselmeier–Steinhauser (KS) Aggregated Fundamental Buckling Load Factor Constraint** ($\lambda_{\text{cr}}(\mathbf{x}, \theta) \ge \lambda_{\min}$) সমাধানের জন্য একটি দ্রুতগতির ভেক্টরাইজড Adjoint Sensitivity ও MMA অপ্টিমাইজেশন ফ্রেমওয়ার্ক তৈরি করা।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  ক্লাসিক্যাল L-Bracket (স্ট্রেস বেঞ্চমার্ক), Compressed Column/Frame (বাকলিং বেঞ্চমার্ক), এবং একটি **Multi-Bolt Automotive Suspension Mounting Bracket**-এ Compliance-only, Stress-only, এবং Deterministic Stress+Buckling ডিজাইনের তুলনায় ওজন সাশ্রয় ও আউট-অফ-ডিজাইন লোডে ব্যর্থতা প্রতিরোধের প্রমাণ।

---

### পেপার ০৭: তির্যক সংঘর্ষে ফাংশনালি গ্রেডেড অক্সেটিক-হানিকম্ব EV ক্র্যাশ বক্সের মাল্টি-অবজেক্টিভ অপ্টিমাইজেশন
**Proposed English Title:** *Active-Learning Surrogate-Assisted Multi-Objective Crashworthiness Optimization of Bi-Directionally Graded Auxetic–Honeycomb Hybrid EV Crash Boxes under Uncertain Oblique Impacts*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Booth, N., Kohar, C. P., & Inal, K. (2021). *Multi-objective optimization of a multi-cellular aluminum extruded crush rail subjected to dynamic axial and oblique impact loading conditions*. **Thin-Walled Structures**, 165, 108021. DOI: `10.1016/j.tws.2021.108021`.
  2. Mohammadiha, O., Beheshti, H., & Aboutalebi, F. H. (2015). *Multi-objective optimisation of functionally graded honeycomb filled crash boxes under oblique impact loading*. **International Journal of Crashworthiness**, 20(1), 44–59. DOI: `10.1080/13588265.2014.970398`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  ভারী ব্যাটারি প্যাকের কারণে ইলেকট্রিক গাড়ির ভর সাধারণ গাড়ির চেয়ে ২০–৩০% বেশি, তাই ফ্রন্টাল ক্র্যাশ বক্সকে বেশি গতিশক্তি শোষণ (High SEA) করতে হয় কিন্তু প্যাসেঞ্জার কেবিন ও ব্যাটারি প্যাক বাঁচাতে প্রাথমিক ধাক্কার বল (**Peak Crushing Force, PCF**) কম রাখতে হয়। সাধারণ ইউনিফর্ম অক্সেটিক (Negative Poisson's Ratio) বা হানিকম্ব টিউব $0^\circ$ সোজা ধাক্কায় ভালো কাজ করলেও **$15^\circ\text{–}30^\circ$ তির্যক ধাক্কায় (Oblique Impact)** প্রগ্রেসিভ ফোল্ডিংয়ের বদলে গোড়া থেকে বেঁকে গিয়ে (Global Euler Bending) শক্তি শোষণ ক্ষমতা হারিয়ে ফেলে।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. একটি নতুন **Bi-Directionally Graded Auxetic–Hexagonal Hybrid Cellular Core** ডিজাইন করা, যেখানে অক্ষীয় দিকে (Axial) পুরুত্ব কম থেকে বেশি হয় (PCF কমাতে) এবং ব্যাসার্ধীয়/পার্শ্বীয় দিকে (Lateral) নেগেটিভ পয়সন রেশিওর ($\nu < 0$) গ্রেডিয়েন্ট থাকে যা সংঘর্ষের সময় মেটেরিয়ালকে ভেতরের দিকে টেনে এনে তির্যক বেন্ডিং রোধ করে।
  2. নন-লিনিয়ার এল্যাস্টো-প্লাস্টিক ক্রাশিং মেকানিক্স সলভারের সাথে **Expected Hypervolume Improvement (EHVI) ভিত্তিক Active-Learning Gaussian Process Surrogate + NSGA-II** যুক্ত করে $0^\circ\text{–}30^\circ$ অ্যাঙ্গেল প্রোবাবিলিটি ডিস্ট্রিবিউশনের ওপর রোবাস্ট প্যারেটো ফ্রন্ট বের করা।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  Empty Thin-Walled Tube, Uniform Honeycomb, Uniform Re-Entrant Auxetic, এবং Axial-only Graded টিউবের সাথে বিভিন্ন ইমপ্যাক্ট অ্যাঙ্গেলে ($0^\circ, 10^\circ, 20^\circ, 30^\circ$) SEA ($\text{kJ/kg}$), PCF ($\text{kN}$), এবং Crush Force Efficiency ($\text{CFE} = F_{\text{mean}}/\text{PCF}$) তুলনা।

---

### পেপার ০৮: গ্রাউন্ড-ইফেক্টে ফিজিক্স-কনস্ট্রেইনড নিউরাল অপারেটর দিয়ে অ্যারোডায়নামিক শেপ অপ্টিমাইজেশন
**Proposed English Title:** *Conservation-Regularized Deep Neural Operator with Epistemic Trust-Region Filtering for Aerodynamic Shape Optimization in Ground Proximity*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Shukla, K., Oommen, V., Peyvan, A., et al. (2024). *Deep neural operators can serve as accurate surrogates for shape optimization: A case study for airfoils*. **Engineering Applications of Artificial Intelligence**, 129, 107615.
  2. Bonnet, F., Mazari, J., Cinnella, P., & Gallinari, P. (2022). *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions*. **NeurIPS**, 35.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  অটোমোটিভ আন্ডারবডি ডিফিউজার, রেসিং কারের ইনভার্টেড ফ্রন্ট উইং কিংবা লো-ড্র্যাগ EV প্রোফাইলে রাস্তার খুব কাছে (**Ground Effect, $h/c < 0.5$**) তীব্র ভেনচুরি ত্বরণ ও অ্যাডভার্স প্রেসার গ্রেডিয়েন্ট তৈরি হয়। প্রচলিত ডেটা-ড্রিভেন নিউরাল অপারেটর (যেমন DeepONet বা MLP সারোগেট) দিয়ে সরাসরি গ্রেডিয়েন্ট-ভিত্তিক শেপ অপ্টিমাইজেশন চালালে অপ্টিমাইজার প্রায়ই **"Adversarial/Out-of-Distribution Shapes"** (বাস্তবতাবর্জিত ঢেউখেলানো জ্যামিতি যেখানে সারোগেট ভুলভাবে কম ড্র্যাগ দেখায়) খুঁজে বের করে, যা আসল ফ্লুইড সলভারে যাচাই করলে ফ্লো সেপারেশন ও বেশি ড্র্যাগ দেয়।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. **Class-Shape Transformation (CST)** প্যারামিটারাইজেশনের সাথে একটি **Mass & Momentum-Integral Conservation-Regularized Neural Operator** তৈরি করা, যা সারফেস প্রেসার $C_p(x)$ ও স্কিন-ফ্রিকশন $C_f(x)$ পূর্বাভাসের সময় ইন্টেগ্রাল বাউন্ডারি-লেয়ার মোমেন্টাম ব্যালেন্স মেনে চলে।
  2. ডিপ এনসেম্বল এপিস্টেমিক আনসার্টেইন্টি ($\sigma_{\text{epistemic}}$) ব্যবহার করে **Uncertainty-Penalized Trust-Region Shape Optimization** প্রয়োগ করা যাতে অপ্টিমাইজার কখনোই অচেনা অ-ভৌত জ্যামিতিতে না যায়।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  ফ্রি-স্ট্রিম (AirfRANS / NACA বেঞ্চমার্ক) এবং চলমান মাটির সাপেক্ষে গ্রাউন্ড-ইফেক্ট ($h/c = 0.15\text{–}1.0$) ফ্লো সলভারে Black-box MLP, Standard DeepONet এবং Kriging-এর বিপরীতে সারোগেট এরর, অপ্টিমাইজেশন স্পিডআপ ($>100\times$), এবং ফিজিক্স-ভেরিফায়েড Downforce-to-Drag ($-C_L/C_D$) উন্নতি যাচাই।

---

### পেপার ০৯: ট্রাফিক সিগন্যালে অনিশ্চিত গাড়ির সারি বিবেচনায় কানেক্টেড EV-এর চান্স-কনস্ট্রেইনড Eco-ACC
**Proposed English Title:** *Shockwave-Informed Chance-Constrained Predictive Ecological Adaptive Cruise Control for Connected Electric Vehicles across Signalized Urban Corridors*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Li, J., Fotouhi, A., Pan, Y., et al. (2023). *Deep reinforcement learning-based eco-driving control for connected electric vehicles at signalized intersections considering traffic uncertainties*. **Energy**, 279, 128139. DOI: `10.1016/j.energy.2023.128139`.
  2. Chen, H., & Rakha, H. A. (2020). *Battery Electric Vehicle Eco-Cooperative Adaptive Cruise Control in the Vicinity of Signalized Intersections*. **Energies**, 13(10), 2433. DOI: `10.3390/en13102433`.
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  শহরের একাধিক ট্রাফিক সিগন্যালে (Signalized Corridor) কানেক্টেড EV-এর শক্তি সাশ্রয়ের জন্য GLOSA বা ডিটারমিনিস্টিক MPC ব্যবহার করা হয়, যা ধরে নেয় সবুজ বাতি জ্বলার সাথে সাথেই মোড় ফাঁকা থাকে। বাস্তবে লাল বাতিতে অপেক্ষমাণ হিউম্যান-ড্রিভেন গাড়ির সারি (**Waiting Queue Discharge Delay**) এবং হঠাৎ লেন-মার্জিংয়ের কারণে গাড়িটিকে শেষ মুহূর্তে কড়া ব্রেক কষতে হয়। অন্যদিকে সাম্প্রতিক DRL পদ্ধতিগুলোর (যেমন Li et al., 2023) কোনো কঠোর গাণিতিক কলিশন-সেফটি গ্যারান্টি নেই এবং ট্রেনিংয়ের বাইরের ট্রাফিক ঘনত্বে অস্থিতিশীল আচরণ করে।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. **Lighthill–Whitham–Richards (LWR) Kinematic Shockwave Model + Bayesian Queue-Tail Estimator** দিয়ে লাল বাতির কিউ কখন পরিষ্কার হবে তার প্রোবাবিলিস্টিক বাউন্ড বের করা।
  2. EV মোটর ও ইনভার্টারের নন-লিনিয়ার এফিসিয়েন্সি ম্যাপ ($\eta_m(T_m, \omega_m)$) এবং রিজেনারেটিভ ব্রেকিং সহ **Chance-Constrained Receding-Horizon Eco-ACC** তৈরি করা:
     $$\mathbb{P}\big(s_{\text{lead}}(k) - s_{\text{host}}(k) \ge d_{\min} + t_h v_{\text{host}}(k)\big) \ge 1 - \epsilon$$
     যা একইসাথে সংঘর্ষমুক্ত নিরাপত্তা, যাত্রীর আরাম (Jerk $\le 1.5\,\text{m/s}^3$), এবং সর্বোচ্চ নেট ব্যাটারি শক্তি সাশ্রয় নিশ্চিত করে।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  ৪–৬টি ধারাবাহিক ট্রাফিক সিগন্যালবিশিষ্ট মিক্সড-ট্রাফিক মাইক্রোস্কোপিক সিমুলেশনে (কম, মাঝারি ও তীব্র যানজট) Human Driver (IDM), Deterministic GLOSA-MPC, এবং Queue-Unaware Eco-ACC-এর সাথে Net $\text{Wh/km}$ খরচ, থামার সংখ্যা, Jerk RMS এবং Time-to-Collision (TTC) সেফটি মার্জিন তুলনা।

---

### পেপার ১০: কাটিং মেকানিক্স ও মনোটোনিক স্টেট-স্পেস PINN দিয়ে CNC মিলিং টুল ওয়্যার ও প্রতিস্থাপন অপ্টিমাইজেশন
**Proposed English Title:** *Usui-Mechanics-Informed Monotonic State-Space Neural Network for Multimodal CNC Milling Tool Wear Prognostics and Cost-Optimal Replacement Scheduling*

- **পূর্ববর্তী বেসলাইন পেপারসমূহ (Verified Baselines):**
  1. Li, Y., Wang, J., Huang, X., et al. (2022). *Physics-informed meta learning for machining tool wear prediction*. **Journal of Manufacturing Systems**, 62, 17–27. DOI: `10.1016/j.jmsy.2021.10.013`.
  2. *IEEE PHM 2010 High-Speed CNC Milling Tool Wear Benchmark* & CNN-BiLSTM মাল্টি-সেন্সর ফিউশন বেসলাইন (`PMC9418252`).
- **সুনির্দিষ্ট রিসার্চ গ্যাপ (Research Gap):**
  অটোমোটিভ ও মেকানিক্যাল পার্টস ম্যানুফ্যাকচারিংয়ে CNC মিলিং কাটারের ফ্ল্যাঙ্ক ওয়্যার ($VB$) মাপার জন্য ডিপ লার্নিং মডেলগুলো (CNN-LSTM, Transformer) ডায়নামোমিটার ফোর্স, ভাইব্রেশন ও অ্যাকোস্টিক এমিশন সিগন্যাল ব্যবহার করে। কিন্তু এগুলো বিশুদ্ধ রিগ্রেশন হওয়ায় সেন্সর নয়েজের কারণে প্রায়ই **অবাস্তব ঋণাত্মক ক্ষয় ($\Delta VB < 0$, অর্থাৎ ক্ষয়প্রাপ্ত টুল নিজে নিজে ভালো হয়ে যাওয়া!)** দেখায় এবং টুলের শেষ ধাপে (Accelerated Break-in ও Rapid Failure Zone) ভুল পূর্বাভাস দেয়। তাছাড়া শুধু RMSE দেখানো হয়—কখন টুল বদলালে স্ক্র্যাপ কস্ট ও টুল কস্ট সর্বনিম্ন হবে সেই সিদ্ধান্ত (Decision Optimization) যুক্ত থাকে না।
- **প্রস্তাবিত উন্নতি (Proposed Improvement):**
  1. **Merchant's Cutting Force Mechanics** এবং **Usui's Adhesive–Abrasive Wear Rate ODE** ($\frac{dVB}{dt} = A \sigma_n V_s \exp(-B / T_{\text{int}})$)-কে একটি **Strictly Non-Negative Increment ($\Delta \widehat{VB}_k = \text{Softplus}(f_\theta(\cdot)) \ge 0$) State-Space Neural Network**-এ সংযুক্ত করা, যা গাণিতিকভাবে ১০০% একমুখী (Monotonic) ক্ষয় নিশ্চিত করে।
  2. পূর্বাভাসিত RUL ডিস্ট্রিবিউশনকে একটি **Asymmetric Cost-Optimal Preventive Tool Replacement Policy**-তে যুক্ত করা (যেখানে অকাল প্রতিস্থাপন ব্যয় বনাম টুল ভেঙে ওয়ার্কপিস নষ্ট হওয়ার ব্যয় অপ্টিমাইজ করা হয়)।
- **কম্পিউটেশনাল ভ্যালিডেশন পরিকল্পনা:**
  ওপেন-অ্যাক্সেস **IEEE PHM 2010 / NASA CNC Milling Dataset** (কাটার `C1, C4, C6` — ৩-অক্ষের কাটিং ফোর্স + ৩-অক্ষের ভাইব্রেশন + AE সিগন্যাল) ব্যবহার করে Leave-One-Cutter-Out ক্রস-ভ্যালিডেশনে SVR, CNN-BiLSTM, Transformer, এবং পিসওয়াইজ PINN-এর সাথে RMSE, Monotonicity Violation Rate ($0\%$ গ্যারান্টি), এবং ম্যানুফ্যাকচারিং কস্ট সাশ্রয় তুলনা।

---

## গিটহাব রিপোজিটরি ও ফাইল কাঠামো পরিকল্পনা

আমরা আপনার সংযুক্ত রিপোজিটরি [paper](file:///home/antigravity/Ah-Alamgir/paper)-এর ভেতরে প্রতিটি পেপারের জন্য সম্পূর্ণ স্বয়ংসম্পূর্ণ ও রিপ্রোডিউসিবল ফোল্ডার তৈরি করব:

```text
/home/antigravity/Ah-Alamgir/paper/
├── RESEARCH_BLUEPRINT.md
├── paper_01_ev_battery_pinn/
│   ├── src/                # আসল Python সিমুলেশন, ডেটা প্রসেসিং ও মডেল ট্রেনিং কোড
│   ├── results/            # রান করা বাস্তব সংখ্যাসূচক ফলাফল (.csv / .json) ও স্ট্যাটিস্টিক্যাল টেস্ট
│   ├── figures/            # কোড থেকে জেনারেট করা 300-DPI ভেক্টর গ্রাফ (.pdf / .png)
│   └── manuscript/         # main.tex, references.bib (ভেরিফায়েড DOI সহ) এবং কম্পাইলড main.pdf
├── paper_02_btms_coldplate_to/
...
└── paper_10_cnc_toolwear_pinn/
```

> [!TIP]
> **দীর্ঘমেয়াদি স্বয়ংক্রিয় কাজের পরামর্শ:** যেহেতু ১০টি পেপারের প্রতিটির জন্য আসল সিমুলেশন রান, মাল্টিপল বেসলাইন তুলনা, হাই-রেজোলিউশন ফিগার তৈরি এবং পূর্ণাঙ্গ LaTeX PDF কম্পাইল করা বেশ বড় ও সময়সাপেক্ষ কাজ, আপনি চাইলে চ্যাটে `/goal` অথবা `/teamwork` স্ল্যাশ কমান্ড ব্যবহার করতে পারেন যাতে এজেন্ট বিরতিহীনভাবে গভীর যাচাই-বাছাইসহ সবকটি পেপার সম্পন্ন করে। অথবা আমরা ধাপে ধাপে **পেপার ০১** থেকে শুরু করে একে একে ১০টি পেপার তৈরি করতে পারি।
