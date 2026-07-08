"""
pidtuner.py
===========
Automatically finds the optimal Stage 1 PID gains for the position
hold loop in positioningtest.py.

Method
------
1. Two-stage lock to quadrature (same as positioningtest.py).
2. Sweep S1_P values over a log-spaced grid with S1_I = 0 (P-only first).
3. At each P gain, hold at quadrature for TRIAL_DURATION_S and record
   the residual NDI RMS.
4. Find the P gain that minimises residual RMS — that's the optimal P.
5. With P fixed, sweep S1_I values and find the optimal I.
6. Report the best (P, I) pair and plot the tuning curves.

The optimal gains are saved to pid_gains.json for use by positioningtest.py.

Why not Ziegler-Nichols?
The Z-N method requires driving the loop to sustained oscillation, which
risks losing lock. Instead we directly minimise residual RMS — more
robust and directly optimises what we care about.
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
import json
import os
import time
import glob
import csv
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME        = "rp-f0efe0.local"
CALIBRATION_DIR = 'calibrations'

# PID lock config (same as positioningtest.py)
PID_RATE_HZ     = 200
LOCK_THRESHOLD  = 0.10
LOCK_HOLD_S     = 10.0
LOCK_TIMEOUT_S  = 300.0
V_MIN           = 0.0
V_MAX           = 1.0
PIEZO_PRESOAK_S = 60.0
CREEP_SOAK_S    = 120.0

# Tuning sweep
TRIAL_DURATION_S = 10.0   # seconds per gain setting — longer = more accurate
N_SETTLE         = 1.0    # seconds to let transients die before measuring RMS

# P sweep (I=0): log-spaced from very small to just below oscillation
P_VALUES = np.logspace(-4, -1, 20)   # 0.0001 to 0.1

# I sweep (P fixed at best): log-spaced
I_VALUES = np.logspace(-4, -1, 15)   # 0.0001 to 0.1

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('pidtuner', RUN_TIMESTAMP)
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
ALPHA      = 4 * np.pi / WAVELENGTH

def spline_from_cal(key):
    si = cal['piezo_model'][key]
    return np.array(si['knots']), np.array(si['coeffs']), int(si['degree']), float(si['f0'])

spline_up     = spline_from_cal('spline_up')
V_qp_estimate = float(cal['piezo_model']['recommended_qp']['voltage'] or 0.5)
print(f"QP estimate : V={V_qp_estimate:.4f} V")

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

# ── PID lock ──────────────────────────────────────────────────────────────────

def run_pid_lock(start_voltage=None, p=0.005, i=0.005):
    if start_voltage is None:
        print(f"\nPre-soaking at V={V_qp_estimate:.4f} V for {PIEZO_PRESOAK_S:.0f}s...")
        set_voltage(V_qp_estimate)
        time.sleep(PIEZO_PRESOAK_S)
        print(f"  NDI after presoak: {read_ndi():.4f}")
        v_start = V_qp_estimate
    else:
        v_start = start_voltage
        print(f"\nLock from V={v_start:.4f} V")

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
        v_current = set_voltage(v_current + p*(0.0 - ndi) + i*integral)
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
        t_next = t_start + (round((t_now-t_start)/dt)+1)*dt
        while time.perf_counter() < t_next:
            pass

# ── Trial: measure residual NDI RMS at a given P, I ─────────────────────────

def run_trial(V_qp, p_gain, i_gain, duration=TRIAL_DURATION_S):
    """
    Run the PID at (p_gain, i_gain) holding at NDI=0 for duration seconds.
    Returns (rms_ndi, peak_ndi, oscillating).
    oscillating=True if the loop went unstable (NDI RMS > 0.5).
    """
    dt         = 1.0 / PID_RATE_HZ
    v_current  = V_qp
    integral   = 0.0
    ndi_record = []
    t_start    = time.perf_counter()

    while time.perf_counter() - t_start < duration:
        ndi       = read_ndi()
        integral += (0.0 - ndi) * dt
        v_current = set_voltage(v_current + p_gain*(0.0 - ndi) + i_gain*integral)
        ndi_record.append(ndi)

        # Abort early if clearly oscillating
        if len(ndi_record) > 50 and np.std(ndi_record[-50:]) > 0.6:
            return None, None, True

        t_next = t_start + len(ndi_record) * dt
        while time.perf_counter() < t_next:
            pass

    arr   = np.array(ndi_record)
    # Skip settle period
    skip  = int(N_SETTLE * PID_RATE_HZ)
    arr   = arr[skip:]
    rms   = float(np.std(arr))
    peak  = float(np.max(np.abs(arr)))
    return rms, peak, False

# ── Main: two-stage lock then sweep ──────────────────────────────────────────

print("\n══ Stage 1: initial lock ══")
V_qp_s1 = run_pid_lock()

print(f"\n══ Creep soak {CREEP_SOAK_S:.0f}s ══")
set_voltage(V_qp_s1)
t0 = time.perf_counter()
while time.perf_counter() - t0 < CREEP_SOAK_S:
    time.sleep(5.0)
    print(f"  t={time.perf_counter()-t0:.0f}s  NDI={read_ndi():+.4f}", end='\r', flush=True)
print()

print("\n══ Stage 2: re-lock ══")
V_qp = run_pid_lock(start_voltage=V_qp_s1)

# ── P sweep (I = 0) ───────────────────────────────────────────────────────────

print(f"\n══ P sweep ({len(P_VALUES)} values, I=0) ══")
p_rms    = []
p_peak   = []
p_stable = []

for p_val in P_VALUES:
    rms, peak, osc = run_trial(V_qp, p_gain=p_val, i_gain=0.0)
    stable = not osc
    if osc:
        rms, peak = np.nan, np.nan
    p_rms.append(rms)
    p_peak.append(peak)
    p_stable.append(stable)
    status = f"RMS={rms:.4f}  peak={peak:.4f}" if stable else "OSCILLATING"
    print(f"  P={p_val:.5f}  {status}")
    if osc:
        print("  (stopping P sweep — oscillation detected)")
        # Pad remaining with nan
        remaining = len(P_VALUES) - len(p_rms)
        p_rms  += [np.nan] * remaining
        p_peak += [np.nan] * remaining
        p_stable += [False] * remaining
        break
    # Re-lock between trials to reset integrator state
    set_voltage(V_qp)
    time.sleep(0.5)

p_rms   = np.array(p_rms)
p_stable = np.array(p_stable)

# Best P: minimum RMS among stable trials
valid_mask = p_stable & np.isfinite(p_rms)
if not np.any(valid_mask):
    raise RuntimeError("No stable P values found — reduce P_VALUES range")
best_p_idx = int(np.nanargmin(np.where(valid_mask, p_rms, np.inf)))
best_p     = float(P_VALUES[best_p_idx])
best_p_rms = float(p_rms[best_p_idx])
print(f"\nBest P = {best_p:.5f}  (RMS={best_p_rms:.4f})")

# ── I sweep (P = best_p) ──────────────────────────────────────────────────────

print(f"\n══ I sweep ({len(I_VALUES)} values, P={best_p:.5f}) ══")
i_rms    = []
i_peak   = []
i_stable = []

for i_val in I_VALUES:
    rms, peak, osc = run_trial(V_qp, p_gain=best_p, i_gain=i_val)
    stable = not osc
    if osc:
        rms, peak = np.nan, np.nan
    i_rms.append(rms)
    i_peak.append(peak)
    i_stable.append(stable)
    status = f"RMS={rms:.4f}  peak={peak:.4f}" if stable else "OSCILLATING"
    print(f"  I={i_val:.5f}  {status}")
    if osc:
        print("  (stopping I sweep — oscillation detected)")
        remaining = len(I_VALUES) - len(i_rms)
        i_rms    += [np.nan] * remaining
        i_peak   += [np.nan] * remaining
        i_stable += [False] * remaining
        break
    set_voltage(V_qp)
    time.sleep(0.5)

i_rms    = np.array(i_rms)
i_stable = np.array(i_stable)

valid_i = i_stable & np.isfinite(i_rms)
if np.any(valid_i):
    best_i_idx = int(np.nanargmin(np.where(valid_i, i_rms, np.inf)))
    best_i     = float(I_VALUES[best_i_idx])
    best_i_rms = float(i_rms[best_i_idx])
else:
    best_i     = 0.0
    best_i_rms = best_p_rms
    print("  No stable I values found — using I=0")
print(f"Best I = {best_i:.5f}  (RMS={best_i_rms:.4f})")

# ── Ramp down ─────────────────────────────────────────────────────────────────

print("\nRamping down to 0 V...")
v = float(asg.offset)
for i in range(200):
    asg.offset = float(v * (1 - i/200))
    time.sleep(0.005)
asg.offset = 0.0
asg.output_direct = 'off'
print("Done.")

# ── Save results ──────────────────────────────────────────────────────────────

gains = {
    'timestamp':    RUN_TIMESTAMP,
    'S1_P':         round(best_p, 6),
    'S1_I':         round(best_i, 6),
    'best_rms_ndi': round(best_i_rms, 6),
    'best_rms_nm':  round(best_i_rms / ALPHA, 4),
    'p_sweep': {'P': P_VALUES.tolist(), 'rms': p_rms.tolist()},
    'i_sweep': {'I': I_VALUES.tolist(), 'rms': i_rms.tolist()},
}

gains_path = os.path.join(OUTPUT_DIR, 'pid_gains.json')
with open(gains_path, 'w') as f:
    json.dump(gains, f, indent=4)
# Also write to the root so positioningtest.py can find it easily
with open('pid_gains.json', 'w') as f:
    json.dump(gains, f, indent=4)

print(f"\n{'═'*50}")
print(f"Optimal gains:  S1_P = {best_p:.5f}   S1_I = {best_i:.5f}")
print(f"Best RMS: {best_i_rms:.4f} NDI = {best_i_rms/ALPHA:.3f} nm")
print(f"Saved to pid_gains.json")
print(f"{'═'*50}")

# ── Plots ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"PID auto-tuning sweep  |  {RUN_TIMESTAMP}\n"
             f"optimal: P={best_p:.5f}  I={best_i:.5f}  "
             f"RMS={best_i_rms/ALPHA:.3f} nm", fontsize=12)

# P sweep
ax = axes[0]
valid = np.isfinite(p_rms)
ax.semilogx(P_VALUES[valid], p_rms[valid] / ALPHA,
            'o-', color='steelblue', lw=1.5, ms=6)
ax.axvline(best_p, color='red', ls='--', lw=1.5,
           label=f'best P={best_p:.5f}')
ax.set_xlabel("S1_P (proportional gain)", fontsize=12)
ax.set_ylabel("Residual RMS (nm)", fontsize=12)
ax.set_title("P sweep  (I = 0)", fontsize=11)
ax.tick_params(labelsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, which='both')

# I sweep
ax = axes[1]
valid_i_mask = np.isfinite(i_rms)
if np.any(valid_i_mask):
    ax.semilogx(I_VALUES[valid_i_mask], i_rms[valid_i_mask] / ALPHA,
                's-', color='tomato', lw=1.5, ms=6)
    ax.axvline(best_i, color='red', ls='--', lw=1.5,
               label=f'best I={best_i:.5f}')
    ax.axhline(best_p_rms / ALPHA, color='gray', ls=':', lw=1.0,
               label=f'P-only RMS={best_p_rms/ALPHA:.3f} nm')
    ax.legend(fontsize=10)
ax.set_xlabel("S1_I (integrator gain)", fontsize=12)
ax.set_ylabel("Residual RMS (nm)", fontsize=12)
ax.set_title(f"I sweep  (P = {best_p:.5f})", fontsize=11)
ax.tick_params(labelsize=11)
ax.grid(True, alpha=0.3, which='both')

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'plot_tuning_curves.png'), dpi=150)
print("Saved plot_tuning_curves.png")

# CSV
with open(os.path.join(OUTPUT_DIR, 'tuning_data.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sweep', 'gain_value', 'other_gain', 'rms_ndi', 'rms_nm', 'stable'])
    for j, p_val in enumerate(P_VALUES):
        w.writerow(['P', round(float(p_val),7), 0.0,
                    round(float(p_rms[j]),6) if np.isfinite(p_rms[j]) else '',
                    round(float(p_rms[j])/ALPHA,4) if np.isfinite(p_rms[j]) else '',
                    p_stable[j]])
    for j, i_val in enumerate(I_VALUES):
        rms_i = i_rms[j] if j < len(i_rms) else np.nan
        w.writerow(['I', round(float(i_val),7), round(best_p,7),
                    round(float(rms_i),6) if np.isfinite(rms_i) else '',
                    round(float(rms_i)/ALPHA,4) if np.isfinite(rms_i) else '',
                    i_stable[j] if j < len(i_stable) else False])
print("Saved tuning_data.csv")

plt.show()