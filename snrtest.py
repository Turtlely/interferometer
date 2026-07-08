"""
snrtest.py
==================
Determines the minimum detectable displacement amplitude and bandwidth
of the interferometer by applying sinusoidal dithers of varying amplitude
and frequency to the piezo, then analysing the NDI signal via FFT.

Protocol per (amplitude, frequency) point
------------------------------------------
1. PID lock to quadrature (NDI=0) near V_CENTER. Lock once, freeze, scan all.
2. Apply a sinusoidal dither via the ASG: V(t) = V_qp + A_V*sin(2pi*f*t)
   where A_V = A_nm / f'(V_qp) [the calibration piezo sensitivity in nm/V].
3. Capture NDI with the scope for N_PERIODS dither cycles.
4. FFT the NDI. SNR = peak amplitude at f / RMS of nearby noise bins.

Linear approximation
--------------------
Near quadrature: NDI ~ (4pi/lambda) * x for x << lambda.
With lambda=1553.5 nm and max A=10 nm: (4pi/lambda)*10 = 0.08 << 1. Valid.

Noise floor
-----------
The noise floor is estimated as the RMS of FFT bins in a narrow band
ADJACENT to (but not including) the dither peak. This is robust even when
most bins are near zero -- median of near-zero bins gives 0, RMS doesn't.
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.interpolate import BSpline
import json
import os
import time
import glob
import csv
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME          = "rp-f0efe0.local"
CALIBRATION_DIR   = 'calibrations'

# PID lock
PID_P             = 0.005
PID_I             = 0.005
PID_RATE_HZ       = 200
PID_SETPOINT      = 0.0
LOCK_THRESHOLD    = 0.05
LOCK_HOLD_S       = 5.0
LOCK_TIMEOUT_S    = 30.0
V_MIN             = 0.0
V_MAX             = 1.0

# Dither scan
AMPLITUDES_NM     = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]  # mirror displacement [nm]
FREQUENCIES_HZ    = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]  # dither frequency [Hz]
N_PERIODS         = 5      # full dither periods to capture per measurement

# SNR: peak / RMS of NOISE_SIDE_BINS bins on each side of the peak (not including peak)
NOISE_SIDE_BINS   = 5
SNR_THRESHOLD     = 3.0    # SNR above which we call it detected

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('snrtests', RUN_TIMESTAMP)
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
ALPHA      = 4 * np.pi / WAVELENGTH   # rad/nm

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

print(f"Wavelength      : {WAVELENGTH} nm")
print(f"Recommended QP  : V={V_qp_estimate:.4f} V   f'={fp_estimate:.1f} nm/V")
print(f"Linear scale    : 1 nm → {ALPHA:.4f} NDI units at quadrature")

# ── Hardware ──────────────────────────────────────────────────────────────────

p   = Pyrpl(config='', hostname=HOSTNAME, gui=False)
r   = p.rp
s   = r.scope
asg = r.asg1

asg.output_direct = 'out1'
asg.waveform      = 'dc'
asg.amplitude     = 0.0
asg.offset        = float(np.clip(V_qp_estimate, V_MIN, V_MAX))
s.input1 = 'in1'
s.input2 = 'in2'
p.rp.pwm0.input = 'off'
p.rp.pwm1.input = 'off'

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

def run_pid_lock():
    print(f"\nPID lock  (threshold={LOCK_THRESHOLD}, hold={LOCK_HOLD_S}s)")
    dt         = 1.0 / PID_RATE_HZ
    v_current  = set_voltage(V_qp_estimate)
    integral   = 0.0
    lock_since = None
    t_start    = time.perf_counter()

    while True:
        t_now   = time.perf_counter()
        elapsed = t_now - t_start
        if elapsed > LOCK_TIMEOUT_S:
            raise RuntimeError(f"PID lock timed out after {elapsed:.1f}s")
        ndi       = read_ndi()
        integral += (PID_SETPOINT - ndi) * dt
        v_current = set_voltage(v_current + PID_P*(PID_SETPOINT-ndi) + PID_I*integral)
        if abs(ndi) < LOCK_THRESHOLD:
            if lock_since is None: lock_since = t_now
            elif t_now - lock_since >= LOCK_HOLD_S:
                print(f"  Locked V={v_current:.4f} V  NDI={ndi:.4f}  ({elapsed:.1f}s)")
                return v_current
        else:
            lock_since = None
        t_next = t_start + (round((t_now-t_start)/dt)+1)*dt
        while time.perf_counter() < t_next:
            pass

# ── Dither measurement ────────────────────────────────────────────────────────

def measure_dither(V_qp, amplitude_nm, freq_hz):
    """
    Apply a sine dither and capture NDI. Returns a results dict or None if skipped.

    Noise floor: RMS of the NOISE_SIDE_BINS FFT bins immediately adjacent
    to the peak on both sides. This is physically meaningful (local noise
    density near the signal frequency) and never zero even when the
    broadband noise floor is very low.
    """
    fp  = float(eval_fp(spline_up, np.array([V_qp]))[0])
    A_V = amplitude_nm / fp if abs(fp) > 1e-3 else 0.0

    if V_qp + A_V > V_MAX or V_qp - A_V < V_MIN:
        print(f"    SKIP: A_V={A_V*1000:.3f} mV exceeds voltage limits")
        return None

    # Choose decimation so scope covers N_PERIODS dither cycles
    duration      = N_PERIODS / freq_hz
    scope_samples = s.data_length            # 16384
    req_dt        = duration / scope_samples
    valid_dec     = [2**n for n in range(0, 17)]
    decimation    = min(valid_dec, key=lambda d: abs(d - req_dt / 8e-9))
    actual_fs     = 125e6 / decimation
    actual_dur    = scope_samples / actual_fs

    s.decimation     = decimation
    s.average        = True
    s.trigger_source = 'immediately'

    # Apply dither via ASG
    asg.setup(waveform='sin', frequency=freq_hz,
              amplitude=A_V, offset=V_qp,
              trigger_source='immediately')

    # Capture
    s._start_trace_acquisition()
    time.sleep(actual_dur + 0.2)
    while not s.curve_ready():
        time.sleep(0.01)

    ch1_raw = np.array(s._data_ch1)
    ch2_raw = np.array(s._data_ch2)

    # Restore DC hold
    asg.setup(waveform='dc', amplitude=0.0, offset=V_qp,
              trigger_source='immediately')

    # Normalise and compute NDI
    ch1_n = (ch1_raw - cal['in1']['v_min']) / (cal['in1']['v_max'] - cal['in1']['v_min'])
    ch2_n = (ch2_raw - cal['in2']['v_min']) / (cal['in2']['v_max'] - cal['in2']['v_min'])
    total = ch1_n + ch2_n
    ndi   = np.where(np.abs(total) > 1e-3, (ch1_n - ch2_n) / total, 0.0)

    # FFT with Hanning window
    # Normalise by sum(window)/N so that amplitudes are in NDI units
    n      = len(ndi)
    win    = np.hanning(n)
    norm   = np.sum(win)              # correct amplitude for Hanning window
    fft_c  = np.fft.rfft(ndi * win)
    # One-sided amplitude spectrum: ×2 for all bins except DC and Nyquist
    fft_mag = np.abs(fft_c) * 2 / norm
    fft_mag[0] /= 2                   # DC: no factor of 2
    if n % 2 == 0:
        fft_mag[-1] /= 2              # Nyquist: no factor of 2
    freqs  = np.fft.rfftfreq(n, d=1.0/actual_fs)

    peak_bin = int(np.argmin(np.abs(freqs - freq_hz)))
    peak_amp = fft_mag[peak_bin]

    # Noise floor: RMS of adjacent bins on both sides, excluding the peak bin
    lo = max(1, peak_bin - NOISE_SIDE_BINS)      # skip DC (bin 0)
    hi = min(len(fft_mag)-1, peak_bin + NOISE_SIDE_BINS)
    noise_bins = np.concatenate([
        fft_mag[lo:peak_bin],
        fft_mag[peak_bin+1:hi+1]
    ])
    noise_floor = float(np.sqrt(np.mean(noise_bins**2))) if len(noise_bins) else 0.0
    snr         = peak_amp / noise_floor if noise_floor > 0 else np.inf

    # Convert to displacement via linear approximation: x = NDI / alpha
    disp_fft = fft_mag / ALPHA

    return {
        'freqs':             freqs,
        'fft_mag_ndi':       fft_mag,
        'fft_mag_disp_nm':   disp_fft,
        'peak_bin':          peak_bin,
        'peak_amp_ndi':      peak_amp,
        'peak_amp_disp_nm':  peak_amp / ALPHA,
        'noise_floor_ndi':   noise_floor,
        'noise_floor_disp_nm': noise_floor / ALPHA,
        'snr':               snr,
        'ndi_time':          ndi,
        'scope_t':           np.arange(n) / actual_fs,
        'actual_fs':         actual_fs,
        'actual_dur':        actual_dur,
        'A_V':               A_V,
        'decimation':        decimation,
    }

# ── Main scan ─────────────────────────────────────────────────────────────────

V_qp = run_pid_lock()

time.sleep(0.5)
ndi_check = read_ndi()
print(f"NDI after settle: {ndi_check:.4f}  "
      f"({'OK' if abs(ndi_check) < LOCK_THRESHOLD else 'WARNING: drifted'})")

fp_actual = float(eval_fp(spline_up, np.array([V_qp]))[0])
print(f"f'(V_qp) = {fp_actual:.1f} nm/V  "
      f"(1 nm → {1e3/fp_actual:.3f} mV dither amplitude)")

snr_grid      = np.full((len(AMPLITUDES_NM), len(FREQUENCIES_HZ)), np.nan)
detected_grid = np.zeros((len(AMPLITUDES_NM), len(FREQUENCIES_HZ)), dtype=bool)
results       = []
# Store results indexed by frequency for per-frequency FFT plots
freq_results  = {f: [] for f in FREQUENCIES_HZ}

print(f"\nScanning {len(AMPLITUDES_NM)} amplitudes × {len(FREQUENCIES_HZ)} frequencies")

for i, amp_nm in enumerate(AMPLITUDES_NM):
    for j, freq_hz in enumerate(FREQUENCIES_HZ):
        print(f"  A={amp_nm:5.1f} nm  f={freq_hz:5.1f} Hz  ", end='', flush=True)

        res = measure_dither(V_qp, amp_nm, freq_hz)
        if res is None:
            print("SKIPPED")
            continue

        snr      = res['snr']
        detected = snr >= SNR_THRESHOLD
        snr_grid[i, j]      = snr
        detected_grid[i, j] = detected

        print(f"SNR={snr:8.1f}  "
              f"peak={res['peak_amp_disp_nm']:.4f} nm  "
              f"noise={res['noise_floor_disp_nm']:.4f} nm  "
              f"{'DETECTED' if detected else 'below threshold'}")

        results.append({
            'amplitude_nm':        amp_nm,
            'frequency_hz':        freq_hz,
            'A_V_mV':              round(res['A_V']*1000, 4),
            'snr':                 round(snr, 2),
            'detected':            detected,
            'peak_amp_ndi':        round(res['peak_amp_ndi'], 6),
            'peak_amp_disp_nm':    round(res['peak_amp_disp_nm'], 6),
            'noise_floor_ndi':     round(res['noise_floor_ndi'], 6),
            'noise_floor_disp_nm': round(res['noise_floor_disp_nm'], 6),
            'actual_fs_hz':        round(res['actual_fs'], 1),
            'actual_dur_s':        round(res['actual_dur'], 3),
            'decimation':          res['decimation'],
        })

        freq_results[freq_hz].append({
            'amplitude_nm': amp_nm,
            'res':          res,
            'detected':     detected,
            'snr':          snr,
        })

        # Per-point CSVs
        spec_path = os.path.join(OUTPUT_DIR,
            f'spectrum_A{amp_nm:.1f}nm_f{freq_hz:.1f}Hz.csv')
        with open(spec_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['freq_Hz', 'fft_mag_NDI', 'fft_mag_disp_nm'])
            for k in range(len(res['freqs'])):
                w.writerow([round(float(res['freqs'][k]), 4),
                             round(float(res['fft_mag_ndi'][k]), 8),
                             round(float(res['fft_mag_disp_nm'][k]), 8)])

# ── Save summary CSV ──────────────────────────────────────────────────────────

if results:
    with open(os.path.join(OUTPUT_DIR, 'sensitivity_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    print("\nSaved sensitivity_summary.csv")

# ── Ramp down ─────────────────────────────────────────────────────────────────

print("Ramping down to 0 V...")
v = float(asg.offset)
for i in range(200):
    asg.offset = float(v * (1 - i/200))
    time.sleep(0.005)
asg.offset = 0.0
asg.output_direct = 'off'
print("Done.")

# ── Plots ─────────────────────────────────────────────────────────────────────

COLORS = plt.cm.plasma(np.linspace(0.1, 0.9, len(AMPLITUDES_NM)))

# ── FFT plots: one figure per frequency, all amplitudes overlaid ──────────────
for freq_hz, freq_data in freq_results.items():
    if not freq_data:
        continue

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle(f"FFT spectra at f={freq_hz} Hz  |  {RUN_TIMESTAMP}", fontsize=13)

    for entry in freq_data:
        amp_nm  = entry['amplitude_nm']
        res     = entry['res']
        snr     = entry['snr']
        det     = entry['detected']
        color   = COLORS[AMPLITUDES_NM.index(amp_nm)]
        ls      = '-' if det else '--'
        label   = (f"{amp_nm} nm  SNR={snr:.1f}  "
                   f"{'✓' if det else '✗'}")

        ax.semilogy(res['freqs'], res['fft_mag_disp_nm'],
                    color=color, lw=1.2, ls=ls, alpha=0.85, label=label)

    # Mark dither frequency
    ax.axvline(freq_hz, color='red', ls=':', lw=1.0, alpha=0.6,
               label=f'dither @ {freq_hz} Hz')

    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Displacement amplitude (nm/√Hz)", fontsize=12)
    ax.set_title(f"All amplitudes at {freq_hz} Hz  "
                 f"(solid=detected, dashed=not detected)", fontsize=11)
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, which='both')

    # Zoom x-axis to show relevant range around dither frequency
    ax.set_xlim(0, min(freq_hz * 10 + 1, res['freqs'][-1]))

    fig.tight_layout()
    fname = os.path.join(OUTPUT_DIR, f'plot_fft_f{freq_hz:.1f}Hz.png')
    fig.savefig(fname, dpi=150)
    print(f"Saved plot_fft_f{freq_hz:.1f}Hz.png")
    plt.close(fig)

# ── SNR heatmap ───────────────────────────────────────────────────────────────
amp_arr  = np.array(AMPLITUDES_NM)
freq_arr = np.array(FREQUENCIES_HZ)

valid_snr = snr_grid[np.isfinite(snr_grid) & (snr_grid > 0)]
vmin = valid_snr.min() if len(valid_snr) else 0.1
vmax = valid_snr.max() if len(valid_snr) else 1.0

fig_h, ax = plt.subplots(figsize=(10, 7))
snr_plot = np.where(np.isfinite(snr_grid) & (snr_grid > 0), snr_grid, vmin*0.5)
im = ax.pcolormesh(freq_arr, amp_arr, snr_plot,
                   norm=LogNorm(vmin=vmin, vmax=vmax),
                   cmap='viridis', shading='nearest')
if np.any(np.isfinite(snr_grid)):
    try:
        ax.contour(freq_arr, amp_arr, snr_grid,
                   levels=[SNR_THRESHOLD], colors='red',
                   linewidths=2, linestyles='--')
    except Exception:
        pass
ax.set_xscale('log');  ax.set_yscale('log')
ax.set_xlabel("Dither frequency (Hz)", fontsize=13)
ax.set_ylabel("Displacement amplitude (nm)", fontsize=13)
ax.set_title(f"SNR heatmap  |  {RUN_TIMESTAMP}\n"
             f"red dashed = SNR={SNR_THRESHOLD} detection threshold", fontsize=12)
ax.tick_params(labelsize=12)
cbar = fig_h.colorbar(im, ax=ax)
cbar.set_label("SNR", fontsize=12)
# Annotate cells
for i, amp in enumerate(amp_arr):
    for j, freq in enumerate(freq_arr):
        if np.isfinite(snr_grid[i, j]):
            ax.text(freq, amp, f"{snr_grid[i,j]:.0f}",
                    ha='center', va='center', fontsize=8, color='white')
fig_h.tight_layout()
fig_h.savefig(os.path.join(OUTPUT_DIR, 'plot_snr_heatmap.png'), dpi=150)
print("Saved plot_snr_heatmap.png")

# ── Detection map ─────────────────────────────────────────────────────────────
fig_d, ax = plt.subplots(figsize=(10, 7))
ax.pcolormesh(freq_arr, amp_arr, detected_grid.astype(float),
              cmap='RdYlGn', vmin=0, vmax=1, shading='nearest')
ax.set_xscale('log');  ax.set_yscale('log')
ax.set_xlabel("Dither frequency (Hz)", fontsize=13)
ax.set_ylabel("Displacement amplitude (nm)", fontsize=13)
ax.set_title(f"Detection map  (green=detected  red=not detected)  |  {RUN_TIMESTAMP}",
             fontsize=12)
ax.tick_params(labelsize=12)
for i, amp in enumerate(amp_arr):
    for j, freq in enumerate(freq_arr):
        if np.isfinite(snr_grid[i, j]):
            ax.text(freq, amp, f"{snr_grid[i,j]:.0f}",
                    ha='center', va='center', fontsize=9, color='black')
fig_d.tight_layout()
fig_d.savefig(os.path.join(OUTPUT_DIR, 'plot_detection_map.png'), dpi=150)
print("Saved plot_detection_map.png")

plt.show()