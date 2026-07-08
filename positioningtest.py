"""
positioningtest.py
==================
Locks the interferometer to quadrature, then navigates to a series of
target displacements and holds each one using a cascaded PID.

Cascaded PID
------------
Stage 1 (inner, fast, 200 Hz):
    Drives NDI → NDI_setpoint.
    Fights environmental vibrations in real time.
    NDI_setpoint starts at 0 (quadrature) and is slowly adjusted by Stage 2.

Stage 2 (outer, slow, ~1 Hz):
    Compares measured displacement x_meas to x_target.
    Nudges NDI_setpoint to steer Stage 1 toward the target.
    x_meas = arcsin(NDI) / ALPHA  (valid for |displacement| << lambda/4)

Signal flow:
    x_target → [Stage 2] → NDI_setpoint → [Stage 1] → V_piezo
                                                            ↓
                               x_meas ← arcsin(NDI) ← piezo

The open-loop voltage from the calibration spline is used to pre-position
the piezo near each target before closing the loop, so Stage 2 only needs
to make small corrections.

Noise floor comparison
----------------------
Loads the most recent noisefloor run's ASD to compare the residual
position error PSD against the free-running noise floor.
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import BSpline
from scipy.signal import welch
import json
import os
import sys
import time
import glob
import csv
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME            = "rp-f0efe0.local"
CALIBRATION_DIR     = 'calibrations'
NOISEFLOOR_DIR      = 'noisefloor'

# Target displacements to hold [nm]
TARGET_DISPLACEMENTS_NM = [1.0, 5.0, 10.0, 20.0]
HOLD_DURATION_S         = 30.0    # seconds to hold at each target
SETTLE_DURATION_S       = 5.0     # seconds between targets

# PID lock (initial quadrature lock — same as noisefloor.py)
PID_P               = 0.005
PID_I               = 0.005
PID_RATE_HZ         = 1000
LOCK_THRESHOLD      = 0.10
LOCK_HOLD_S         = 10.0
LOCK_TIMEOUT_S      = 300.0
V_MIN               = 0.0
V_MAX               = 1.0
PIEZO_PRESOAK_S     = 60.0
CREEP_SOAK_S        = 120.0

# Cascaded position PID — load from auto-tuner if available
S1_P            = 0.005
S1_I            = 0.005
if os.path.exists('pid_gains.json'):
    with open('pid_gains.json') as _f:
        _g = json.load(_f)
    S1_P = float(_g.get('S1_P', S1_P))
    S1_I = float(_g.get('S1_I', S1_I))
    print(f"Loaded PID gains from pid_gains.json: P={S1_P:.5f}  I={S1_I:.5f}")
else:
    print(f"Using default PID gains: P={S1_P:.5f}  I={S1_I:.5f}  "
          f"(run pidtuner.py to optimise)")
S2_RATE_HZ          = 1.0     # Stage 2: displacement → NDI_setpoint (slow)
S2_P                = 0.002   # Stage 2 proportional [NDI/nm]
S2_MAX_SETPOINT     = 0.3     # clamp NDI_setpoint to stay in linear region

# Scope for recording hold data
SCOPE_DECIMATION    = 65536   # ~1907 Hz sample rate
WELCH_NPERSEG       = 2048    # frequency resolution for residual PSD

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('positioningtests', RUN_TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

# ── Load calibration ──────────────────────────────────────────────────────────

def load_latest(base_dir, filename):
    pattern = os.path.join(base_dir, '*', filename)
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {filename} found under {base_dir}/")
    return matches[-1]

cal_path = load_latest(CALIBRATION_DIR, 'calibration.json')
print(f"Calibration : {cal_path}")
with open(cal_path) as f:
    cal = json.load(f)

WAVELENGTH = cal['wavelength_nm']
ALPHA      = 4 * np.pi / WAVELENGTH   # rad/nm

def spline_from_cal(key):
    si = cal['piezo_model'][key]
    return np.array(si['knots']), np.array(si['coeffs']), int(si['degree']), float(si['f0'])

def eval_f(spline_info, V):
    knots, coeffs, degree, f0 = spline_info
    return BSpline(knots, coeffs, degree, extrapolate=True)(
        np.asarray(V, dtype=float)) - f0

def eval_fp(spline_info, V):
    knots, coeffs, degree, f0 = spline_info
    return BSpline(knots, coeffs, degree, extrapolate=True).derivative()(
        np.asarray(V, dtype=float))

spline_up     = spline_from_cal('spline_up')
V_qp_estimate = float(cal['piezo_model']['recommended_qp']['voltage'] or 0.5)
print(f"QP estimate : V={V_qp_estimate:.4f} V")
print(f"Wavelength  : {WAVELENGTH} nm   alpha={ALPHA:.6f} rad/nm")

# ── Load noise floor ASD for comparison ──────────────────────────────────────

nf_freqs, nf_asd = None, None
try:
    nf_path = load_latest(NOISEFLOOR_DIR, 'noise_floor_psd.csv')
    print(f"Noise floor : {nf_path}")
    nf_data  = np.loadtxt(nf_path, delimiter=',', skiprows=1)
    nf_freqs = nf_data[:, 0]
    nf_asd   = nf_data[:, 2]   # nm/√Hz column
except FileNotFoundError:
    print("No noise floor file found — will skip comparison overlay.")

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
    if abs(v_c - v) > 1e-4:
        print(f"  WARNING: {v:.5f} V clipped to {v_c:.5f} V")
    asg.offset = v_c
    return v_c

def ndi_to_disp(ndi):
    """Displacement from quadrature [nm] via arcsin inversion."""
    return float(np.arcsin(np.clip(ndi, -1.0, 1.0)) / ALPHA)

# ── PID lock (two-stage, same as noisefloor.py) ───────────────────────────────

def run_pid_lock(start_voltage=None):
    if start_voltage is None:
        print(f"\nPre-soaking at V={V_qp_estimate:.4f} V for {PIEZO_PRESOAK_S:.0f}s...")
        set_voltage(V_qp_estimate)
        time.sleep(PIEZO_PRESOAK_S)
        print(f"  NDI after presoak: {read_ndi():.4f}")
        v_start = V_qp_estimate
    else:
        v_start = start_voltage
        print(f"\nStage 2 lock from V={v_start:.4f} V")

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
        integral += (0.0 - ndi) * dt
        v_current = set_voltage(v_current + PID_P*(0.0 - ndi) + PID_I*integral)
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

# ── Cascaded position PID ─────────────────────────────────────────────────────

def hold_position(V_qp, x_target_nm, duration_s, label=''):
    """
    Hold the interferometer at x_target_nm from quadrature for duration_s.

    Stage 1 (200 Hz): drives NDI → ndi_setpoint.
    Stage 2 (1 Hz):   drives x_meas → x_target by adjusting ndi_setpoint.

    Returns arrays: time_s, displacement_nm, ndi_raw, v_piezo
    """
    # Pre-position open-loop using calibration spline
    f_qp     = eval_f(spline_up, np.array([V_qp]))[0]
    f_target = f_qp + x_target_nm

    # Find V that gives f(V) = f_target
    V_grid  = np.linspace(V_MIN, V_MAX, 10000)
    f_grid  = eval_f(spline_up, V_grid)
    delta   = f_grid - f_target
    idx     = np.where(np.diff(np.sign(delta)))[0]
    if len(idx) == 0:
        print(f"  WARNING: cannot reach {x_target_nm:.1f} nm target via spline — "
              f"holding at V_qp")
        V_prepos = V_qp
    else:
        # Find closest crossing above V_qp
        valid = [i for i in idx if V_grid[i] >= V_qp - 0.05]
        i0    = valid[0] if valid else idx[0]
        V_prepos = float(np.interp(0., [delta[i0], delta[i0+1]],
                                       [V_grid[i0], V_grid[i0+1]]))

    print(f"\n  [{label}] Pre-positioning to V={V_prepos:.4f} V  "
          f"(target {x_target_nm:+.1f} nm from QP)")
    set_voltage(V_prepos)
    time.sleep(SETTLE_DURATION_S)

    # Expected NDI at the target (for reference — Stage 2 will find the actual value)
    ndi_target_expected = float(np.sin(ALPHA * x_target_nm))
    print(f"  [{label}] Expected NDI at target: {ndi_target_expected:.4f}")

    # Cascaded PID hold
    dt_s1      = 1.0 / PID_RATE_HZ
    dt_s2      = 1.0 / S2_RATE_HZ
    v_current  = V_prepos
    integral   = 0.0             # Stage 1 integrator
    ndi_sp     = ndi_target_expected  # Stage 1 setpoint — adjusted by Stage 2

    times, disps, ndis, voltages = [], [], [], []

    t_start   = time.perf_counter()
    t_last_s2 = t_start

    print(f"  [{label}] Holding for {duration_s}s...", flush=True)

    while time.perf_counter() - t_start < duration_s:
        t_now   = time.perf_counter()
        elapsed = t_now - t_start

        # ── Stage 1: NDI → voltage (200 Hz) ──────────────────────────────
        ndi      = read_ndi()
        error_s1 = ndi_sp - ndi
        integral += error_s1 * dt_s1
        v_current = set_voltage(v_current + S1_P*error_s1 + S1_I*integral)

        x_meas = ndi_to_disp(ndi - ndi_sp) + x_target_nm
        times.append(elapsed)
        disps.append(x_meas)
        ndis.append(ndi)
        voltages.append(v_current)

        # ── Stage 2: displacement → NDI_setpoint (1 Hz) ──────────────────
        if t_now - t_last_s2 >= dt_s2:
            x_error  = x_target_nm - x_meas
            dndi_sp  = S2_P * x_error   # nudge setpoint toward target
            ndi_sp   = float(np.clip(ndi_sp + dndi_sp,
                                     -S2_MAX_SETPOINT, S2_MAX_SETPOINT))
            t_last_s2 = t_now

        # Busy-wait for accurate Stage 1 timing
        t_next = t_start + len(times) * dt_s1
        while time.perf_counter() < t_next:
            pass

    t_arr   = np.array(times)
    x_arr   = np.array(disps)
    ndi_arr = np.array(ndis)
    v_arr   = np.array(voltages)

    rms = float(np.std(x_arr - x_target_nm))
    print(f"  [{label}] Done.  residual RMS = {rms:.3f} nm  "
          f"mean = {np.mean(x_arr):.3f} nm  "
          f"(target {x_target_nm:.1f} nm)")

    return t_arr, x_arr, ndi_arr, v_arr, rms

# ── Main ──────────────────────────────────────────────────────────────────────

# Two-stage lock
print("\n══ Stage 1: initial lock ══")
V_qp_s1 = run_pid_lock()

print(f"\n══ Creep soak {CREEP_SOAK_S:.0f}s at V={V_qp_s1:.4f} V ══")
set_voltage(V_qp_s1)
t0 = time.perf_counter()
while time.perf_counter() - t0 < CREEP_SOAK_S:
    time.sleep(5.0)
    print(f"  t={time.perf_counter()-t0:.0f}s  NDI={read_ndi():+.4f}", end='\r', flush=True)
print()

print("\n══ Stage 2: re-lock ══")
V_qp = run_pid_lock(start_voltage=V_qp_s1)
print(f"Locked at V_qp = {V_qp:.4f} V")

# ── Run through each target displacement ──────────────────────────────────────

results = []

for x_target in TARGET_DISPLACEMENTS_NM:
    label = f"{x_target:+.1f} nm"
    t_arr, x_arr, ndi_arr, v_arr, rms = hold_position(
        V_qp, x_target, HOLD_DURATION_S, label=label)

    # Residual PSD
    actual_fs = PID_RATE_HZ
    f_w, psd  = welch(x_arr - x_target, fs=actual_fs,
                      nperseg=min(WELCH_NPERSEG, len(x_arr)),
                      window='hann', scaling='density')
    asd = np.sqrt(psd)

    results.append({
        'x_target':   x_target,
        'label':      label,
        't':          t_arr,
        'x':          x_arr,
        'ndi':        ndi_arr,
        'v':          v_arr,
        'rms':        rms,
        'freqs':      f_w,
        'asd':        asd,
    })

    # Return to QP between targets
    if x_target != TARGET_DISPLACEMENTS_NM[-1]:
        print(f"  Returning to V_qp={V_qp:.4f} V before next target...")
        set_voltage(V_qp)
        time.sleep(2.0)

# ── Ramp down ─────────────────────────────────────────────────────────────────

print("\nRamping down to 0 V...")
v = float(asg.offset)
for i in range(200):
    asg.offset = float(v * (1 - i/200))
    time.sleep(0.005)
asg.offset = 0.0
asg.output_direct = 'off'
print("Done.")

# ── Save CSV ──────────────────────────────────────────────────────────────────

summary_rows = []
for res in results:
    csv_path = os.path.join(OUTPUT_DIR,
        f"timeseries_{res['x_target']:+.1f}nm.csv".replace('+', 'p').replace('-', 'n'))
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s', 'displacement_nm', 'ndi', 'voltage_V'])
        for i in range(len(res['t'])):
            w.writerow([round(float(res['t'][i]), 5),
                        round(float(res['x'][i]), 5),
                        round(float(res['ndi'][i]), 6),
                        round(float(res['v'][i]), 6)])

    asd_path = os.path.join(OUTPUT_DIR,
        f"asd_{res['x_target']:+.1f}nm.csv".replace('+', 'p').replace('-', 'n'))
    with open(asd_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['freq_Hz', 'asd_nm_per_rtHz'])
        for i in range(len(res['freqs'])):
            w.writerow([round(float(res['freqs'][i]), 5),
                        round(float(res['asd'][i]), 8)])

    summary_rows.append({
        'target_nm':   res['x_target'],
        'residual_rms_nm': round(res['rms'], 4),
    })

with open(os.path.join(OUTPUT_DIR, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['target_nm', 'residual_rms_nm'])
    w.writeheader()
    w.writerows(summary_rows)

print("\nSummary:")
for row in summary_rows:
    print(f"  {row['target_nm']:+5.1f} nm target:  residual RMS = {row['residual_rms_nm']:.4f} nm")

# ── Plots ─────────────────────────────────────────────────────────────────────

COLORS = plt.cm.plasma(np.linspace(0.1, 0.85, len(results)))

# Plot 1: displacement time series for all targets
fig1, axes = plt.subplots(len(results), 1, figsize=(13, 3*len(results)),
                           sharex=False)
if len(results) == 1:
    axes = [axes]
fig1.suptitle(f"Position hold time series  |  {RUN_TIMESTAMP}\n"
              f"V_qp={V_qp:.4f} V   hold={HOLD_DURATION_S}s each", fontsize=12)
for ax, res, col in zip(axes, results, COLORS):
    ax.plot(res['t'], res['x'], color=col, lw=0.7, alpha=0.8)
    ax.axhline(res['x_target'], color='black', ls='--', lw=1.0,
               label=f"target = {res['x_target']:.1f} nm")
    ax.axhspan(res['x_target'] - res['rms'],
               res['x_target'] + res['rms'],
               color=col, alpha=0.15, label=f"±RMS = ±{res['rms']:.3f} nm")
    ax.set_ylabel("Displacement (nm)", fontsize=11)
    ax.set_title(f"Target {res['label']}  |  residual RMS = {res['rms']:.3f} nm",
                 fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)", fontsize=12)
fig1.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'plot_timeseries.png'), dpi=150)
print("Saved plot_timeseries.png")

# Plot 2: residual PSD overlaid with noise floor
fig2, axes = plt.subplots(1, 2, figsize=(15, 6))
fig2.suptitle(f"Residual position ASD vs free-running noise floor  |  {RUN_TIMESTAMP}",
              fontsize=12)

for col_idx, (ax, title, xlim) in enumerate([
    (axes[0], "Full spectrum", None),
    (axes[1], "Zoomed: 0.1 – 10 Hz", (0.1, 10.0)),
]):
    if nf_freqs is not None and nf_asd is not None:
        ax.loglog(nf_freqs[1:], nf_asd[1:],
                  color='black', lw=1.5, ls='--', alpha=0.6,
                  label='free-running noise floor')

    for res, col in zip(results, COLORS):
        mask = res['freqs'] > 0
        ax.loglog(res['freqs'][mask], res['asd'][mask],
                  color=col, lw=1.0, alpha=0.85,
                  label=f"held at {res['label']}  RMS={res['rms']:.3f} nm")

    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Displacement ASD (nm/√Hz)", fontsize=12)
    ax.set_title(title, fontsize=11)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=9)
    if xlim:
        ax.set_xlim(xlim)

fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'plot_asd_comparison.png'), dpi=150)
print("Saved plot_asd_comparison.png")

# Plot 3: RMS residual vs target displacement
fig3, ax = plt.subplots(figsize=(8, 5))
targets = [r['x_target'] for r in results]
rms_vals = [r['rms'] for r in results]
ax.plot(targets, rms_vals, 'o-', color='steelblue', lw=2, ms=8)
for t, r in zip(targets, rms_vals):
    ax.annotate(f"{r:.3f} nm", (t, r),
                textcoords='offset points', xytext=(5, 5), fontsize=10)
ax.set_xlabel("Target displacement (nm)", fontsize=13)
ax.set_ylabel("Residual RMS (nm)", fontsize=13)
ax.set_title(f"Positioning accuracy vs target  |  {RUN_TIMESTAMP}", fontsize=12)
ax.tick_params(labelsize=12)
ax.grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'plot_rms_vs_target.png'), dpi=150)
print("Saved plot_rms_vs_target.png")

plt.show()