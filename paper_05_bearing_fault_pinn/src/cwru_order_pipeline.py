"""
Real CWRU Bearing Vibration Loader, Non-Stationary EV Speed-Transient Synthesis,
and Computed Order Tracking (COT) Demodulated Order-Spectrum Pipeline for Paper 05.

Loads real experimental recordings from Case Western Reserve University (CWRU)
SKF 6205-2RS drive-end bearings across 4 motor loads (0, 1, 2, 3 HP) and 10 health
states (Normal + IR/B/OR across 0.007", 0.014", 0.021" fault diameters).

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy import signal
from scipy.interpolate import interp1d

CWRU_ROOT = Path("/tmp/datasets_cache/cwru_meta/Data")

# Exact SKF 6205-2RS-JEM Drive-End Deep-Groove Ball Bearing Geometry
SKF_6205 = {
    "N_b": 9,
    "d_inch": 0.3126,
    "D_inch": 1.5370,
    "contact_angle_deg": 0.0,
}


def skf6205_characteristic_orders() -> dict[str, float]:
    """Compute exact dimensionless fault characteristic orders (cycles / shaft rev)."""
    nb = SKF_6205["N_b"]
    ratio = (SKF_6205["d_inch"] / SKF_6205["D_inch"]) * np.cos(np.deg2rad(SKF_6205["contact_angle_deg"]))
    o_ftf = 0.5 * (1.0 - ratio)
    o_bpfo = 0.5 * nb * (1.0 - ratio)
    o_bpfi = 0.5 * nb * (1.0 + ratio)
    o_bsf = (1.0 / (2.0 * ratio)) * (1.0 - ratio ** 2)
    return {
        "FTF": float(o_ftf),          # 0.3983
        "BPFO": float(o_bpfo),        # 3.5848
        "BPFI": float(o_bpfi),        # 5.4152
        "BSF": float(o_bsf),          # 2.3567
        "2BSF": float(2.0 * o_bsf),   # 4.7135 (ball strikes inner + outer race per rev)
    }


CLASS_SPECS_10 = [
    (0, "Normal", "Normal", "Normal", 0.000),
    (1, "IR007", "12k_DE", "IR007", 0.007),
    (2, "IR014", "12k_DE", "IR014", 0.014),
    (3, "IR021", "12k_DE", "IR021", 0.021),
    (4, "B007",  "12k_DE", "B007",  0.007),
    (5, "B014",  "12k_DE", "B014",  0.014),
    (6, "B021",  "12k_DE", "B021",  0.021),
    (7, "OR007", "12k_DE", "OR007@6", 0.007),
    (8, "OR014", "12k_DE", "OR014@6", 0.014),
    (9, "OR021", "12k_DE", "OR021@6", 0.021),
]

LOAD_RPM_DEFAULT = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}
FS_TARGET = 12000.0

# Order-spectrum grid: 8 shaft revolutions, 128 samples/rev -> dO = 0.125 up to O_max = 28.0 (224 bins)
N_REVS = 8
SAMPLES_PER_REV = 128
N_ANG = N_REVS * SAMPLES_PER_REV  # 1024 angular points
MAX_ORDER = 28.0
N_ORDER_BINS = int(round(MAX_ORDER * N_REVS))  # 224 bins (O in [0.125, 28.0])
ORDER_GRID = (np.arange(1, N_ORDER_BINS + 1, dtype=np.float32) / float(N_REVS))


def _load_cwru_mat_signal(folder: str, prefix: str, load_hp: int) -> tuple[np.ndarray, float]:
    """Load real DE vibration signal and shaft RPM, resampling 48k Normal files to 12k Hz."""
    fpath = CWRU_ROOT / folder / f"{prefix}_{load_hp}.mat"
    mat = sio.loadmat(str(fpath))
    de_key = [k for k in mat.keys() if k.endswith("DE_time")][0]
    rpm_keys = [k for k in mat.keys() if k.endswith("RPM")]

    sig = np.asarray(mat[de_key], dtype=np.float64).ravel()
    rpm = float(np.asarray(mat[rpm_keys[0]]).ravel()[0]) if rpm_keys else LOAD_RPM_DEFAULT[load_hp]

    # Normal_0..3 in CWRU are recorded at 48 kHz (~243k-485k samples); decimate cleanly to 12 kHz
    if folder == "Normal" and len(sig) > 180000:
        sig = signal.resample_poly(sig, up=1, down=4)
    # Zero-mean unit-RMS per raw recording before physical speed scaling & noise injection
    sig = sig - np.mean(sig)
    sig = sig / max(np.std(sig), 1e-8)
    return sig.astype(np.float32), rpm


def load_raw_cwru_bank() -> dict[tuple[int, int], dict]:
    """Returns dict keyed by `(load_hp, class_id)` containing full 12 kHz CWRU signal & metadata."""
    bank: dict[tuple[int, int], dict] = {}
    for load_hp in (0, 1, 2, 3):
        for cid, cname, folder, prefix, sev in CLASS_SPECS_10:
            sig, rpm = _load_cwru_mat_signal(folder, prefix, load_hp)
            mode4 = 0 if cid == 0 else (1 if "IR" in cname else (2 if cname.startswith("B") else 3))
            bank[(load_hp, cid)] = {
                "signal": sig,
                "rpm": rpm,
                "fr_hz": rpm / 60.0,
                "class_id": cid,
                "class_name": cname,
                "mode4_id": mode4,
                "severity_in": sev,
                "load_hp": load_hp,
            }
    return bank


# Precompute 4th-order Butterworth high-frequency structural resonance bandpass [1600, 5400] Hz
_SOS_BP = signal.butter(4, [1600.0 / (0.5 * FS_TARGET), 5400.0 / (0.5 * FS_TARGET)], btype="bandpass", output="sos")


def synthesize_variable_speed_segment(
    raw_sig: np.ndarray,
    start_idx: int,
    fr0_hz: float,
    win_len: int,
    speed_var_pct: float,
    snr_db: float | None,
    rng: np.random.RandomState,
    tach_jitter_pct: float = 0.006,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract a real CWRU waveform segment and apply physically consistent continuous-phase
    rotational speed modulation (EV motor run-up / coast-down + harmonic torque ripple)
    plus industrial background noise at `snr_db`.
    Returns `(x_noisy_time, fr_true_hz, fr_tach_hz)` each of length `win_len`.
    """
    t = np.arange(win_len, dtype=np.float64) / FS_TARGET
    T_dur = t[-1]

    if speed_var_pct <= 1e-4:
        ratio_t = np.ones_like(t)
    else:
        # Random run-up or coast-down ramp + sinusoidal load ripple within [1 - sv, 1 + sv]
        sv = speed_var_pct
        ramp = rng.uniform(-0.75 * sv, 0.75 * sv) * 2.0 * (t / T_dur - 0.5)
        f_mod = rng.uniform(1.8, 4.5)
        phase0 = rng.uniform(0.0, 2.0 * np.pi)
        rip = rng.uniform(0.25 * sv, 0.55 * sv) * np.sin(2.0 * np.pi * f_mod * t + phase0)
        ratio_t = np.clip(1.0 + ramp + rip, 0.55, 1.55)

    fr_true = fr0_hz * ratio_t
    # Equivalent stationary CWRU time coordinate tau(t) = int_0^t ratio(u) du
    dt = 1.0 / FS_TARGET
    tau_samples = np.cumsum(ratio_t) * dt * FS_TARGET
    max_needed = int(np.ceil(tau_samples[-1])) + 8
    if start_idx + max_needed >= len(raw_sig):
        start_idx = max(0, len(raw_sig) - max_needed - 2)
    ref_slice = raw_sig[start_idx : start_idx + max_needed]

    idx_grid = np.arange(len(ref_slice), dtype=np.float64)
    f_interp = interp1d(idx_grid, ref_slice, kind="linear", bounds_error=False, fill_value="extrapolate")
    # Bearing impact amplitude scales approximately with (fr / fr0)^0.85
    x_clean = (ratio_t ** 0.85) * f_interp(tau_samples - tau_samples[0])
    x_clean = x_clean - np.mean(x_clean)

    if snr_db is not None:
        p_sig = float(np.mean(x_clean ** 2))
        p_noise = p_sig / (10.0 ** (snr_db / 10.0))
        # Realistic industrial noise: 85% broadband Gaussian + 15% sporadic electromagnetic/gear spikes
        white = rng.randn(win_len)
        imp_mask = (rng.rand(win_len) < 0.012).astype(np.float64)
        imp = imp_mask * rng.randn(win_len) * 3.2
        raw_n = white + 0.35 * imp
        raw_n = raw_n / max(np.std(raw_n), 1e-8)
        x_obs = x_clean + np.sqrt(p_noise) * raw_n
    else:
        x_obs = x_clean

    # Realistic low-pass encoder/tachometer measurement with slight speed-estimation jitter
    tach_err = 1.0 + tach_jitter_pct * np.sin(2.0 * np.pi * 2.5 * t + rng.uniform(0, 6.28))
    fr_tach = fr_true * tach_err
    return x_obs.astype(np.float32), fr_true.astype(np.float32), fr_tach.astype(np.float32)


def extract_cot_and_freq_spectra(
    x_time: np.ndarray,
    fr_tach: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute:
      1. `oses` [224]: Order-Domain Squared Envelope Spectrum via Computed Order Tracking (COT)
      2. `fes`  [224]: Conventional Frequency-Domain Envelope Spectrum normalized by mean shaft speed
                       (suffers severe spectral smearing when `fr_tach` varies in time!)
      3. `x_ang`[1024]: Angular-resampled envelope waveform
    """
    # 1. Resonant band-pass demodulation + squared analytic Hilbert envelope
    x_bp = signal.sosfiltfilt(_SOS_BP, x_time.astype(np.float64))
    env = np.abs(signal.hilbert(x_bp))
    env_ac = env - np.mean(env)

    # 2. Computed Order Tracking (COT): integrate shaft phase theta(t) = 2*pi * int fr_tach(t) dt
    dt = 1.0 / FS_TARGET
    revs_cum = np.cumsum(fr_tach.astype(np.float64)) * dt
    revs_cum = revs_cum - revs_cum[0]

    # Uniform angular grid over N_REVS = 8 shaft revolutions (1024 points)
    rev_Span = min(float(revs_cum[-1]) * 0.98, float(N_REVS))
    u_revs = np.linspace(0.0, rev_Span, N_ANG, endpoint=False)
    env_ang = np.interp(u_revs, revs_cum, env_ac)
    win_hann = np.hanning(N_ANG)
    spec_ang = np.abs(np.fft.rfft(env_ang * win_hann)) / (0.5 * N_ANG)
    # Resample onto exact fixed ORDER_GRID [0.125 .. 28.0] in case rev_Span < N_REVS
    orders_native = np.arange(len(spec_ang), dtype=np.float64) / max(rev_Span, 1.0)
    oses = np.interp(ORDER_GRID, orders_native, spec_ang)
    oses = oses / (np.linalg.norm(oses) + 1e-6)

    # 3. Conventional Frequency-Domain Envelope Spectrum (normalized by mean shaft speed without COT)
    fr_mean = float(np.mean(fr_tach))
    n_fft = len(env_ac)
    spec_f = np.abs(np.fft.rfft(env_ac * np.hanning(n_fft))) / (0.5 * n_fft)
    freqs_hz = np.fft.rfftfreq(n_fft, d=dt)
    pseudo_orders = freqs_hz / max(fr_mean, 1.0)
    fes = np.interp(ORDER_GRID, pseudo_orders, spec_f)
    fes = fes / (np.linalg.norm(fes) + 1e-6)

    # Standardized 1024-sample raw time waveform for 1D-CNN baselines (WDCNN, DRSN)
    x_raw_1024 = x_time[:1024].astype(np.float32)
    x_raw_1024 = (x_raw_1024 - np.mean(x_raw_1024)) / (np.std(x_raw_1024) + 1e-6)
    return oses.astype(np.float32), fes.astype(np.float32), x_raw_1024


def build_domain_dataset(
    bank: dict[tuple[int, int], dict],
    load_hp: int,
    n_per_class: int = 56,
    speed_var_pct: float = 0.0,
    snr_db: float | None = 2.0,
    split_region: str = "first_half",
    seed: int = 42,
    classes_subset: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """
    Build a strictly non-overlapping windowed dataset for a given load/speed/noise domain.
    `split_region` ('first_half' vs 'second_half') guarantees zero temporal window overlap
    even when source and target share healthy reference classes.
    """
    rng = np.random.RandomState(seed)
    win_len = 4096  # 0.341 s @ 12 kHz (~10 shaft revolutions)
    cids = classes_subset if classes_subset is not None else [c[0] for c in CLASS_SPECS_10]

    oses_list, fes_list, raw_list, y10_list, y4_list = [], [], [], [], []
    for cid in cids:
        rec = bank[(load_hp, cid)]
        sig = rec["signal"]
        half = len(sig) // 2
        seg = sig[:half] if split_region == "first_half" else sig[half:]
        max_start = max(1, len(seg) - int(win_len * 1.55) - 10)
        starts = np.linspace(0, max_start, n_per_class, dtype=int)

        for st in starts:
            x_t, _, fr_tach = synthesize_variable_speed_segment(
                seg, int(st), rec["fr_hz"], win_len, speed_var_pct, snr_db, rng
            )
            oses, fes, x_raw = extract_cot_and_freq_spectra(x_t, fr_tach)
            oses_list.append(oses)
            fes_list.append(fes)
            raw_list.append(x_raw)
            y10_list.append(cid)
            y4_list.append(rec["mode4_id"])

    return {
        "oses": np.stack(oses_list, axis=0),
        "fes": np.stack(fes_list, axis=0),
        "raw": np.stack(raw_list, axis=0),
        "y10": np.array(y10_list, dtype=np.int64),
        "y4": np.array(y4_list, dtype=np.int64),
    }
