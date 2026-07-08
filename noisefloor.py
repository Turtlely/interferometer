"""
noisefloor.py
=============
Measures the baseline displacement noise floor of the interferometer.

Protocol
--------
1. PID lock to quadrature (NDI=0) near V_CENTER.
2. Freeze the PID — hold the piezo voltage fixed.
3. Capture a long NDI time series with the scope.
4. Convert NDI → displacement [nm] via the linear approximation:
       x(t) = NDI(t) / (4π/λ)
5. Compute the power spectral density (PSD) using Welch's method.
   Output is in nm/√Hz — the displacement noise floor as a function
   of frequency.
6. Repeat N_AVERAGES captures and average the PSDs for a cleaner estimate.

The result shows:
  - Which frequency bands have the most vibration energy
  - The noise floor below which vibrations are undetectable
  - Any mechanical resonances or interference lines (50/60 Hz mains etc.)
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
from scipy.signal import welch, windows
import json
import os
import time
import glob
import csv
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME        = "rp-f0efe0.local"
CALIBRATION_DIR = 'calibrations'

# PID lock
PID_P             = 0.005
PID_I             = 0.005
PID_RATE_HZ       = 200
PID_SETPOINT      = 0.0
LOCK_THRESHOLD    = 0.10   # mean NDI over a short window must stay below this
LOCK_HOLD_S       = 10.0   # hold for 10s — long enough to confirm creep has settled
LOCK_TIMEOUT_S    = 300.0
V_MIN             = 0.0
V_MAX             = 1.0
PIEZO_PRESOAK_S   = 60.0   # initial presoak at V_qp_estimate before stage 1
CREEP_SOAK_S      = 120.0  # hold at V_qp_actual after stage 1 lock to let creep decay

# Noise floor measurement
N_AVERAGES      = 24       # more captures = smoother PSD estimate
FREQ_MIN        = 0.01     # Hz
FREQ_MAX        = 10.0     # Hz

# Use the full scope buffer as one Welch segment — maximises frequency resolution.
# At 1907 Hz and 16384 samples: resolution = 1907/16384 = 0.116 Hz.
# No within-capture averaging — averaging happens across captures instead.
WELCH_NPERSEG   = 16384    # full scope buffer = one segment
WELCH_OVERLAP   = 0.0      # no overlap needed when each capture is one segment

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('noisefloor', RUN_TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

# ── Load calibration ──────────────────────────────────────────────────────────

def load_latest_calibration(cal_dir):
    pattern = os.path.join(cal_dir, '*', 'calibration.json')
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No calibration.json found under {cal_dir}/")
    path = matches[-1]
    print(f"Loading calibration: {path}")
    with open(path) as f:
        return json.load(f), path

cal, cal_path = load_latest_calibration(CALIBRATION_DIR)

WAVELENGTH = cal['wavelength_nm']
ALPHA      = 4 * np.pi / WAVELENGTH   # rad/nm — linear sensitivity at quadrature

print(f"Wavelength : {WAVELENGTH} nm")
print(f"Alpha      : {ALPHA:.6f} rad/nm  →  displacement = arcsin(NDI) / alpha")

def spline_from_cal(key):
    si = cal['piezo_model'][key]
    return np.array(si['knots']), np.array(si['coeffs']), int(si['degree']), float(si['f0'])

def eval_fp(spline_info, V):
    knots, coeffs, degree, f0 = spline_info
    return BSpline(knots, coeffs, degree, extrapolate=True).derivative()(
        np.asarray(V, dtype=float))

spline_up     = spline_from_cal('spline_up')
V_qp_estimate = float(cal['piezo_model']['recommended_qp']['voltage'] or 0.5)
fp_estimate   = float(eval_fp(spline_up, np.array([V_qp_estimate]))[0])

print(f"Recommended QP : V={V_qp_estimate:.4f} V   f'={fp_estimate:.1f} nm/V")

# ── Hardware ──────────────────────────────────────────────────────────────────

p   = Pyrpl(config='', hostname=HOSTNAME, gui=False)
r   = p.rp
s   = r.scope
asg = r.asg1

asg.output_direct = 'out1'
asg.waveform      = 'dc'
asg.amplitude     = 0.0
asg.offset        = float(np.clip(V_qp_estimate, V_MIN, V_MAX))
s.input1          = 'in1'
s.input2          = 'in2'
p.rp.pwm0.input   = 'off'
p.rp.pwm1.input   = 'off'

def read_ndi():
    v1 = float(s.voltage_in1)
    v2 = float(s.voltage_in2)
    total = v1 + v2
    return (v1 - v2) / total if abs(total) > 1e-3 else 0.0

def set_voltage(v):
    v_c = float(np.clip(v, V_MIN, V_MAX))
    if abs(v_c - v) > 1e-6:
        print(f"  WARNING: {v:.4f} V clipped to {v_c:.4f} V")
    asg.offset = v_c
    return v_c

# ── PID lock ──────────────────────────────────────────────────────────────────

def run_pid_lock(start_voltage=None):
    """
    Lock NDI to 0 via software PID.
    If start_voltage is None, runs the initial presoak at V_qp_estimate first.
    If start_voltage is given (e.g. V_qp_actual from stage 1), starts there
    directly with no presoak — used for the stage 2 re-lock after creep soak.
    """
    if start_voltage is None:
        print(f"\nPre-soaking at V={V_qp_estimate:.4f} V for {PIEZO_PRESOAK_S:.0f}s "
              f"to let piezo creep decay...")
        set_voltage(V_qp_estimate)
        time.sleep(PIEZO_PRESOAK_S)
        print(f"  NDI after presoak: {read_ndi():.4f}")
        v_start = V_qp_estimate
    else:
        v_start = start_voltage
        print(f"\nStage 2 PID lock starting from V={v_start:.4f} V  "
              f"(no presoak — voltage already soaked)")

    print(f"PID lock  (threshold={LOCK_THRESHOLD}, hold={LOCK_HOLD_S}s)")
    dt          = 1.0 / PID_RATE_HZ
    v_current   = set_voltage(v_start)
    integral    = 0.0
    lock_since  = None
    ndi_history = []
    t_start     = time.perf_counter()

    while True:
        t_now   = time.perf_counter()
        elapsed = t_now - t_start
        if elapsed > LOCK_TIMEOUT_S:
            raise RuntimeError(f"PID lock timed out after {elapsed:.1f}s")
        ndi       = read_ndi()
        integral += (PID_SETPOINT - ndi) * dt
        v_current = set_voltage(
            v_current + PID_P*(PID_SETPOINT - ndi) + PID_I*integral)

        # Lock check uses a rolling mean over ~0.5s to avoid vibrations
        # preventing the lock from triggering on instantaneous noise spikes.
        ndi_history.append(ndi)
        if len(ndi_history) > int(0.5 / dt):
            ndi_history.pop(0)
        mean_ndi = abs(np.mean(ndi_history))

        if mean_ndi < LOCK_THRESHOLD:
            if lock_since is None: lock_since = t_now
            elif t_now - lock_since >= LOCK_HOLD_S:
                print(f"  Locked V={v_current:.4f} V  "
                      f"mean|NDI|={mean_ndi:.4f}  ({elapsed:.1f}s)")
                return v_current
        else:
            lock_since = None
        t_next = t_start + (round((t_now - t_start)/dt) + 1) * dt
        while time.perf_counter() < t_next:
            pass

# ── Scope capture ─────────────────────────────────────────────────────────────

def capture_ndi_with_correction(V_qp, n_captures=N_AVERAGES):
    """
    Capture N_AVERAGES scope buffers with a slow inter-capture correction
    to track piezo creep.

    The correction uses the mean NDI over each full ~8.5s capture as an
    error signal. This only acts on timescales >= 8.5s (< 0.12 Hz), so
    vibrations above ~0.12 Hz are completely unaffected.

    A hard per-capture voltage clamp (MAX_CORRECTION) prevents the
    correction from overshooting into the wrong fringe.
    """
    v_current    = V_qp
    SLOW_GAIN    = 0.01    # V per NDI — pure proportional, no integrator
    MAX_CORR     = 0.008   # V — hard clamp per capture (~65 nm at f'=8274 nm/V)

    ndi_captures  = []
    disp_captures = []
    fs_captures   = []

    for k in range(n_captures):
        set_voltage(v_current)
        print(f"  Capture {k+1}/{n_captures}  V={v_current:.4f} V  ",
              end="", flush=True)

        s.decimation     = 65536
        s.average        = True
        s.trigger_source = 'immediately'
        actual_fs        = 125e6 / 65536
        actual_dur       = s.data_length / actual_fs

        s._start_trace_acquisition()
        time.sleep(actual_dur + 0.3)
        while not s.curve_ready():
            time.sleep(0.01)

        ch1_raw = np.array(s._data_ch1)
        ch2_raw = np.array(s._data_ch2)

        ch1_n = ((ch1_raw - cal['in1']['v_min']) /
                 (cal['in1']['v_max'] - cal['in1']['v_min']))
        ch2_n = ((ch2_raw - cal['in2']['v_min']) /
                 (cal['in2']['v_max'] - cal['in2']['v_min']))
        total = ch1_n + ch2_n
        ndi   = np.where(np.abs(total) > 1e-3, (ch1_n - ch2_n) / total, 0.0)
        # Displacement via arcsin inversion: x = arcsin(NDI) / alpha
        # More accurate than the linear model (NDI/alpha) when operating
        # away from quadrature, since sin(x) < x means NDI/alpha
        # underestimates displacement. Clips NDI to [-1, 1] before arcsin
        # to handle noise spikes. Breaks down if |NDI| is consistently
        # near 1 (far from quadrature) — monitor mean NDI per capture.
        disp  = np.arcsin(np.clip(ndi, -1.0, 1.0)) / ALPHA

        ndi_captures.append(ndi)
        disp_captures.append(disp)
        fs_captures.append(actual_fs)

        mean_ndi = float(np.mean(ndi))
        rms_nm   = float(np.sqrt(np.mean(disp**2)))
        print(f"mean NDI={mean_ndi:+.4f}  RMS={rms_nm:.3f} nm")

        # Inter-capture proportional correction — tracks slow creep only.
        # No integrator: avoids oscillation from alternating sign corrections.
        correction = float(np.clip(SLOW_GAIN * mean_ndi, -MAX_CORR, MAX_CORR))
        v_current  = float(np.clip(v_current - correction, V_MIN, V_MAX))

    return ndi_captures, disp_captures, fs_captures[0]

# ── Main measurement — two-stage lock to minimise piezo creep ────────────────
#
# Stage 1: initial lock — finds the true quadrature voltage V_qp_actual.
#   The PID moves the voltage from V_qp_estimate to wherever the fringe
#   actually is, inducing creep proportional to that voltage step.
#
# Creep soak: hold at V_qp_actual for CREEP_SOAK_S seconds.
#   Piezo creep follows A*log(1 + t/tau). After ~120s the creep rate
#   has decayed by ~2 orders of magnitude relative to t=0.
#
# Stage 2: re-lock from V_qp_actual.
#   The fringe has drifted slightly during the soak, but the PID now
#   only needs a tiny voltage correction (mV rather than tens of mV),
#   inducing negligible new creep. Captures start immediately after.

print("\n══ Stage 1: initial lock ══")
V_qp_stage1 = run_pid_lock()

print(f"\n══ Creep soak: holding V={V_qp_stage1:.4f} V for {CREEP_SOAK_S:.0f}s ══")
print("  (letting piezo creep decay before stage 2 lock)")
set_voltage(V_qp_stage1)
t_soak = time.perf_counter()
while time.perf_counter() - t_soak < CREEP_SOAK_S:
    elapsed_soak = time.perf_counter() - t_soak
    ndi_now = read_ndi()
    print(f"  t={elapsed_soak:5.1f}s  NDI={ndi_now:+.4f}", end='\r', flush=True)
    time.sleep(5.0)
print(f"\n  Soak complete.  NDI={read_ndi():+.4f}")

print("\n══ Stage 2: re-lock from soaked voltage ══")
MAX_LOCK_ATTEMPTS = 3
for attempt in range(1, MAX_LOCK_ATTEMPTS + 1):
    V_qp = run_pid_lock(start_voltage=V_qp_stage1)

    # Settle check: median NDI over 10s
    print(f"  Settle check: reading NDI for 10s...", end=' ', flush=True)
    settle_samples = []
    t_settle = time.perf_counter()
    while time.perf_counter() - t_settle < 10.0:
        settle_samples.append(read_ndi())
        time.sleep(1.0 / PID_RATE_HZ)
    median_ndi = float(np.median(settle_samples))
    print(f"median NDI = {median_ndi:.4f}  "
          f"({'OK' if abs(median_ndi) < LOCK_THRESHOLD else 'DRIFTED'})")

    if abs(median_ndi) < LOCK_THRESHOLD:
        break
    if attempt < MAX_LOCK_ATTEMPTS:
        print(f"  Drifted (attempt {attempt}/{MAX_LOCK_ATTEMPTS}), re-locking...")
        V_qp_stage1 = V_qp   # update soak voltage to latest locked position
    else:
        print(f"  WARNING: could not hold lock after {MAX_LOCK_ATTEMPTS} attempts. "
              f"Proceeding with median NDI={median_ndi:.4f}.")

fp_actual = float(eval_fp(spline_up, np.array([V_qp]))[0])
print(f"f'(V_qp) = {fp_actual:.1f} nm/V")
print(f"\nCapturing {N_AVERAGES} noise floor traces with slow drift correction...")

ndi_list, disp_list, actual_fs = capture_ndi_with_correction(V_qp)

psd_sum   = None
freqs_psd = None

for disp_nm in disp_list:
    nperseg  = min(WELCH_NPERSEG, len(disp_nm))
    noverlap = int(nperseg * WELCH_OVERLAP)
    f_w, psd = welch(disp_nm, fs=actual_fs,
                     nperseg=nperseg, noverlap=noverlap,
                     window='hann', scaling='density')
    if psd_sum is None:
        psd_sum, freqs_psd = psd.copy(), f_w
    else:
        psd_sum += psd

all_ndi  = np.concatenate(ndi_list)
disp_all = np.concatenate(disp_list)
t_all    = np.arange(len(all_ndi)) / actual_fs

# Average PSD across captures
psd_avg  = psd_sum / N_AVERAGES
asd      = np.sqrt(psd_avg)    # amplitude spectral density [nm/√Hz]

print(f"\nTotal duration  : {len(t_all)/actual_fs:.1f} s")
print(f"Sample rate     : {actual_fs:.1f} Hz")
print(f"Frequency res   : {freqs_psd[1]-freqs_psd[0]:.4f} Hz")
print(f"RMS displacement: {np.sqrt(np.mean(disp_all**2)):.4f} nm  "
      f"(over full {len(t_all)/actual_fs:.1f}s)")

# Band-limited RMS in the frequency band of interest
band_mask = (freqs_psd >= FREQ_MIN) & (freqs_psd <= FREQ_MAX)
df        = freqs_psd[1] - freqs_psd[0]
rms_band  = float(np.sqrt(np.sum(psd_avg[band_mask]) * df))
print(f"RMS in [{FREQ_MIN}, {FREQ_MAX}] Hz : {rms_band:.4f} nm")

# Noise floor at each frequency of interest (for comparison with sensitivitytest)
print(f"\nNoise floor at key frequencies:")
for f_check in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
    if f_check < freqs_psd[1]: continue
    idx  = np.argmin(np.abs(freqs_psd - f_check))
    print(f"  {f_check:5.1f} Hz : {asd[idx]:.4f} nm/√Hz  "
          f"(PSD={psd_avg[idx]:.4e} nm²/Hz)")

# ── Save data ─────────────────────────────────────────────────────────────────

# PSD / ASD
with open(os.path.join(OUTPUT_DIR, 'noise_floor_psd.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['freq_Hz', 'psd_nm2_per_Hz', 'asd_nm_per_rtHz'])
    for k in range(len(freqs_psd)):
        w.writerow([round(float(freqs_psd[k]), 6),
                    round(float(psd_avg[k]), 10),
                    round(float(asd[k]), 10)])
print("Saved noise_floor_psd.csv")

# Full time series
with open(os.path.join(OUTPUT_DIR, 'noise_floor_timeseries.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['time_s', 'ndi', 'displacement_nm'])
    for k in range(len(t_all)):
        w.writerow([round(float(t_all[k]), 6),
                    round(float(all_ndi[k]), 6),
                    round(float(disp_all[k]), 6)])
print("Saved noise_floor_timeseries.csv")

# Summary
summary = {
    'timestamp':         RUN_TIMESTAMP,
    'calibration':       cal_path,
    'wavelength_nm':     WAVELENGTH,
    'V_qp':              round(float(V_qp), 6),
    'fp_nm_per_V':       round(fp_actual, 2),
    'n_averages':        N_AVERAGES,
    'actual_fs_hz':      round(actual_fs, 2),
    'total_duration_s':  round(len(t_all)/actual_fs, 2),
    'freq_resolution_hz': round(float(freqs_psd[1]-freqs_psd[0]), 5),
    'rms_total_nm':      round(float(np.sqrt(np.mean(disp_all**2))), 4),
    'rms_band_nm':       round(rms_band, 4),
    'freq_band_hz':      [FREQ_MIN, FREQ_MAX],
}
import json as _json
with open(os.path.join(OUTPUT_DIR, 'summary.json'), 'w') as f:
    _json.dump(summary, f, indent=4)
print("Saved summary.json")
print(_json.dumps(summary, indent=4))

# ── Ramp down ─────────────────────────────────────────────────────────────────

print("\nRamping down to 0 V...")
v = float(asg.offset)
for i in range(200):
    asg.offset = float(v * (1 - i/200))
    time.sleep(0.005)
asg.offset = 0.0
asg.output_direct = 'off'
print("Done.")

# ── Plots ─────────────────────────────────────────────────────────────────────

# ── Peterson 1993 NLNM / NHNM models ─────────────────────────────────────────
# Tables 3 & 4 from Peterson (1993), Open-File Report 93-322.
# Format: (period [s], A [dB], B) where
#   Pa(T) = A + B*log10(T)   [dB rel. (m/s^2)^2/Hz]  piecewise linear in log-T
# Interpolated between breakpoints, constant outside bounds.

_NLNM = np.array([
    [0.10,  -162.36, 5.64],
    [0.17,  -166.70, 0.00],
    [0.40,  -170.00,-8.30],
    [0.80,  -166.40, 28.9],
    [1.24,  -168.60, 52.48],
    [2.40,  -159.98, 29.81],
    [4.30,  -141.10, 0.00],
    [5.00,  -71.36, -99.77],
    [6.00,  -97.26, -66.49],
    [10.0,  -132.18,-31.57],
    [12.0,  -205.27, 36.16],
    [15.6,  -37.65,-104.33],
    [21.9,  -114.37,-47.10],
    [31.6,  -160.58,-16.28],
    [45.0,  -187.50, 0.00],
    [70.0,  -216.47, 15.70],
    [101.0, -185.00, 0.00],
    [154.0, -168.34, -7.61],
    [328.0, -217.43, 11.90],
    [600.0, -258.28, 26.60],
    [10000, -346.88, 48.75],
])

_NHNM = np.array([
    [0.10,  -108.73, -17.23],
    [0.22,  -150.34, -80.50],
    [0.32,  -122.31, -23.87],
    [0.80,  -116.85,  32.51],
    [3.80,   -83.49,  -9.27],
    [4.60,   -70.66, -32.95],
    [6.30,   -53.22, -25.12],
    [7.90,   -71.40,  -0.9 ],
    [15.40,  -97.93,  13.55],
    [20.00, -119.42,  17.78],
    [354.8, -155.53,   0.00],
    [10000, -155.53,   0.00],
])

def peterson_displacement_psd(freqs_hz, table):
    """
    Evaluate Peterson model at given frequencies, return displacement PSD in nm²/Hz.

    Peterson gives acceleration PSD Pa(T) [dB rel. (m/s²)²/Hz] piecewise linear
    in log10(T). Convert:
      Pa_lin  [(m/s²)²/Hz] = 10^(Pa_dB/10)
      Pd_lin  [m²/Hz]      = Pa_lin / (2π f)^4
      Pd_nm   [nm²/Hz]     = Pd_lin * 1e18
    """
    periods = 1.0 / np.where(freqs_hz > 0, freqs_hz, 1e-10)
    pa_dB   = np.zeros_like(periods)
    T_bp    = table[:, 0]
    A_bp    = table[:, 1]
    B_bp    = table[:, 2]

    for i, T in enumerate(periods):
        # Find the segment: largest breakpoint T_bp[j] <= T
        idx = np.searchsorted(T_bp, T, side='right') - 1
        idx = np.clip(idx, 0, len(T_bp) - 1)
        pa_dB[i] = A_bp[idx] + B_bp[idx] * np.log10(T)

    pa_lin  = 10.0 ** (pa_dB / 10.0)           # (m/s²)²/Hz
    omega   = 2 * np.pi * freqs_hz
    pd_m2   = pa_lin / np.where(omega > 0, omega**4, 1e-100)   # m²/Hz
    pd_nm2  = pd_m2 * 1e18                       # nm²/Hz
    return pd_nm2

# Evaluate Peterson models over the measurement frequency range
f_peterson = freqs_psd[1:]   # skip DC
nlnm_psd   = peterson_displacement_psd(f_peterson, _NLNM)   # nm²/Hz
nhnm_psd   = peterson_displacement_psd(f_peterson, _NHNM)   # nm²/Hz
nlnm_asd   = np.sqrt(nlnm_psd)   # nm/√Hz
nhnm_asd   = np.sqrt(nhnm_psd)   # nm/√Hz

# The inter-capture correction suppresses signals below ~1/capture_duration Hz.
# Mark this region as unreliable on the plots.
capture_dur   = s.data_length / (125e6 / 65536)
f_unreliable  = 1.0 / capture_dur   # ~0.116 Hz

# Plot 1: ASD zoomed to band of interest [FREQ_MIN, FREQ_MAX]
fig1, ax = plt.subplots(figsize=(13, 6))
band_mask_plot = (freqs_psd >= FREQ_MIN * 0.5) & (freqs_psd <= FREQ_MAX * 3)
f_plot = freqs_psd[band_mask_plot]

ax.semilogy(f_plot, asd[band_mask_plot],
            color='steelblue', lw=1.5, label='measured ASD')

# Peterson models clipped to plotted band
pm = (f_peterson >= FREQ_MIN * 0.5) & (f_peterson <= FREQ_MAX * 3)
ax.semilogy(f_peterson[pm], nlnm_asd[pm],
            color='green', lw=1.5, ls='--', label='Peterson NLNM')
ax.semilogy(f_peterson[pm], nhnm_asd[pm],
            color='red',   lw=1.5, ls='--', label='Peterson NHNM')
ax.fill_between(f_peterson[pm], nlnm_asd[pm], nhnm_asd[pm],
                color='gray', alpha=0.10, label='Peterson envelope')

ax.axvspan(FREQ_MIN, FREQ_MAX, color='gold', alpha=0.15,
           label=f'band of interest [{FREQ_MIN}, {FREQ_MAX}] Hz')
ax.axvspan(freqs_psd[1], f_unreliable, color='red', alpha=0.08,
           label=f'suppressed by correction (< {f_unreliable:.3f} Hz)')
ax.axvline(f_unreliable, color='red', ls=':', lw=1.0, alpha=0.6)
ax.set_xlabel("Frequency (Hz)", fontsize=13)
ax.set_ylabel("Displacement ASD (nm/√Hz)", fontsize=13)
ax.set_title(f"Noise floor — band of interest  |  {RUN_TIMESTAMP}\n"
             f"V_qp={V_qp:.4f} V   {N_AVERAGES} averages   "
             f"freq. resolution={freqs_psd[1]-freqs_psd[0]:.3f} Hz   "
             f"band RMS={rms_band:.4f} nm", fontsize=11)
ax.tick_params(labelsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, which='both')
ax.set_xlim(FREQ_MIN, FREQ_MAX * 3)
fig1.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'plot_noise_floor_band.png'), dpi=150)
print("Saved plot_noise_floor_band.png")

# Plot 2: full ASD log-log from lowest freq to Nyquist + Peterson overlay
fig2, ax = plt.subplots(figsize=(13, 6))
ax.loglog(freqs_psd[1:], asd[1:],
          color='steelblue', lw=1.0, label='measured ASD')
ax.loglog(f_peterson, nlnm_asd,
          color='green', lw=1.5, ls='--', label='Peterson NLNM')
ax.loglog(f_peterson, nhnm_asd,
          color='red',   lw=1.5, ls='--', label='Peterson NHNM')
ax.fill_between(f_peterson, nlnm_asd, nhnm_asd,
                color='gray', alpha=0.10, label='Peterson envelope')
ax.axvspan(FREQ_MIN, FREQ_MAX, color='gold', alpha=0.15,
           label=f'band of interest [{FREQ_MIN}, {FREQ_MAX}] Hz')
ax.axvspan(freqs_psd[1], f_unreliable, color='red', alpha=0.08,
           label=f'suppressed by correction (< {f_unreliable:.3f} Hz)')
ax.axvline(f_unreliable, color='red', ls=':', lw=1.0, alpha=0.6)
ax.set_xlabel("Frequency (Hz)", fontsize=13)
ax.set_ylabel("Displacement ASD (nm/√Hz)", fontsize=13)
ax.set_title(f"Noise floor — full spectrum vs Peterson models  |  {RUN_TIMESTAMP}\n"
             f"freq. resolution={freqs_psd[1]-freqs_psd[0]:.3f} Hz   "
             f"sample rate={actual_fs:.0f} Hz", fontsize=11)
ax.tick_params(labelsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, which='both')
ax.set_xlim(freqs_psd[1], actual_fs / 2)
fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'plot_noise_floor_full.png'), dpi=150)
print("Saved plot_noise_floor_full.png")

# Plot 3: displacement time series
fig3, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
fig3.suptitle(f"Displacement time series  |  {RUN_TIMESTAMP}", fontsize=12)
axes[0].plot(t_all, all_ndi, color='purple', lw=0.5, alpha=0.7)
axes[0].axhline(0, color='gray', ls='--', lw=0.6)
axes[0].set_ylabel("NDI", fontsize=13)
axes[0].set_title("Raw NDI (should stay near 0 if locked)", fontsize=11)
axes[0].tick_params(labelsize=11)
axes[0].grid(True, alpha=0.3)
axes[1].plot(t_all, disp_all, color='steelblue', lw=0.5, alpha=0.7)
axes[1].axhline(0, color='gray', ls='--', lw=0.6)
axes[1].set_xlabel("Time (s)", fontsize=13)
axes[1].set_ylabel("Displacement (nm)", fontsize=13)
axes[1].set_title(f"Inferred displacement  RMS={np.sqrt(np.mean(disp_all**2)):.3f} nm",
                  fontsize=11)
axes[1].tick_params(labelsize=11)
axes[1].grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'plot_timeseries.png'), dpi=150)
print("Saved plot_timeseries.png")

plt.show()