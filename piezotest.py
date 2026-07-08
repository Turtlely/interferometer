"""
piezotest.py
============
Applies a known displacement to the piezo and checks how well the
measured NDI matches the calibration model prediction.

The target displacement is DISPLACEMENT_FRACTION * lambda. At 1/4:
  start: NDI=0 (quadrature, positive slope)
  end:   NDI=1 (peak) — unambiguous, model-independent ground truth.

Steps
-----
1. Load the most recent calibration (or a specified one).
2. Software PID loop to lock NDI → 0 at a positive-slope quadrature point
   near V_CENTER (~0.5 V). The actual locked voltage V_qp is recorded.
3. Compute V_target: the voltage at which
   f(V_target) - f(V_qp) = DISPLACEMENT_FRACTION * lambda.
4. Verify NDI is still near 0 immediately before the ramp starts.
   Abort if it has drifted beyond PRETEST_LOCK_THRESHOLD.
5. Ramp from V_qp to V_target while the Red Pitaya scope captures both
   channels.
6. Compare measured NDI to model prediction. Plot and save results.
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
import json
import os
import sys
import time
import glob
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME         = "rp-f0efe0.local"
CALIBRATION_DIR  = 'calibrations'   # looks for most recent run inside here

# PID lock parameters
PID_P            = 0.005  # proportional gain [V/NDI]
PID_I            = 0.005  # integrator gain [V/(NDI·s)]
PID_RATE_HZ      = 200    # software PID loop rate [Hz]
PID_SETPOINT     = 0.0    # target NDI value
LOCK_THRESHOLD   = 0.05   # |NDI| must stay below this to count as locked
LOCK_HOLD_S      = 5.0    # must stay locked for this many seconds
LOCK_TIMEOUT_S   = 30.0   # give up if not locked within this time
V_MIN            = 0.0    # piezo voltage hard limits
V_MAX            = 1.0

# Ramp parameters — the scope captures the full displacement ramp
DISPLACEMENT_FRACTION = 0.125   # fraction of lambda to displace (0.25 = lambda/4)
RAMP_DURATION_S       = 2.0    # how long the ramp takes [s]
PRETEST_LOCK_THRESHOLD = 0.05  # abort if |NDI| exceeds this right before ramp

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('piezotests', RUN_TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

# ── Load calibration ──────────────────────────────────────────────────────────

def load_latest_calibration(cal_dir):
    """Load calibration.json from the most recent timestamped run folder."""
    pattern = os.path.join(cal_dir, '*', 'calibration.json')
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No calibration.json found under {cal_dir}/. "
            "Run calibration.py first.")
    path = matches[-1]
    print(f"Loading calibration: {path}")
    with open(path) as f:
        return json.load(f), path

cal, cal_path = load_latest_calibration(CALIBRATION_DIR)

WAVELENGTH = cal['wavelength_nm']
print(f"Wavelength: {WAVELENGTH} nm")

def spline_from_cal(direction):
    """
    Reconstruct a BSpline from the calibration JSON.
    direction: 'up' or 'down'
    """
    key_map = {'up': 'spline_up', 'down': 'spline_dn'}
    key = key_map[direction]
    si  = cal['piezo_model'][key]
    knots  = np.array(si['knots'])
    coeffs = np.array(si['coeffs'])
    degree = int(si['degree'])
    f0     = float(si['f0'])
    return knots, coeffs, degree, f0

def eval_f(spline_info, V):
    knots, coeffs, degree, f0 = spline_info
    spl = BSpline(knots, coeffs, degree, extrapolate=True)
    return spl(np.asarray(V, dtype=float)) - f0

def eval_fp(spline_info, V):
    knots, coeffs, degree, f0 = spline_info
    spl = BSpline(knots, coeffs, degree, extrapolate=True)
    return spl.derivative()(np.asarray(V, dtype=float))

# Load both stroke models (we'll use 'up' for extension ramp)
try:
    spline_up = spline_from_cal('up')
    spline_dn = spline_from_cal('down')
    print("Loaded spline models for up and down strokes.")
except KeyError:
    raise KeyError(
        "calibration.json does not contain piezo_model/spline_up or spline_dn. "
        "Make sure calibration.py saves these fields.")

# Recommended QP near 0.5V (from calibration)
rec_qp = cal['piezo_model'].get('recommended_qp', {})
V_qp_estimate = float(rec_qp.get('voltage', 0.5))
print(f"Calibration recommended QP voltage: {V_qp_estimate:.4f} V")

# ── Compute V_target: f(V_target) - f(V_qp) = lambda ────────────────────────

def find_v_for_displacement(spline_info, v_start, target_displacement_nm,
                             v_min=V_MIN, v_max=V_MAX, n_grid=10000):
    """
    Find V_target such that f(V_target) - f(v_start) = target_displacement_nm.
    Uses a dense grid evaluation then interpolates for sub-grid precision.
    Returns None if the target displacement is not reachable within [v_min, v_max].
    """
    V_grid    = np.linspace(v_min, v_max, n_grid)
    f_grid    = eval_f(spline_info, V_grid)
    f_start   = eval_f(spline_info, np.array([v_start]))[0]
    delta     = f_grid - f_start - target_displacement_nm

    sign_changes = np.where(np.diff(np.sign(delta)))[0]
    if len(sign_changes) == 0:
        return None
    # Take the first crossing above v_start
    for idx in sign_changes:
        if V_grid[idx] > v_start:
            v_target = float(np.interp(
                0., [delta[idx], delta[idx+1]], [V_grid[idx], V_grid[idx+1]]))
            return v_target
    return None

# ── Hardware setup ────────────────────────────────────────────────────────────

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
    """Read a single NDI value from the scope's current voltage registers."""
    v1 = float(s.voltage_in1)
    v2 = float(s.voltage_in2)
    total = v1 + v2
    if abs(total) < 1e-3:
        return 0.0
    return (v1 - v2) / total

def set_voltage(v):
    v_clipped = float(np.clip(v, V_MIN, V_MAX))
    if abs(v_clipped - v) > 1e-6:
        print(f"  WARNING: voltage {v:.4f} V clipped to {v_clipped:.4f} V "
              f"(limits [{V_MIN}, {V_MAX}] V)")
    asg.offset = v_clipped
    return v_clipped

# ── Step 2: software PID lock to quadrature ──────────────────────────────────

print(f"\nStarting PID lock  (target NDI=0, threshold={LOCK_THRESHOLD}, "
      f"hold={LOCK_HOLD_S}s, timeout={LOCK_TIMEOUT_S}s)")
print(f"Starting near V={V_qp_estimate:.4f} V")

dt          = 1.0 / PID_RATE_HZ
v_current   = set_voltage(V_qp_estimate)
integral    = 0.0
lock_since  = None
t_start     = time.perf_counter()
V_qp_actual = v_current
locked      = False

pid_times, pid_ndi, pid_voltages = [], [], []

try:
    while True:
        t_now = time.perf_counter()
        elapsed = t_now - t_start

        if elapsed > LOCK_TIMEOUT_S:
            print(f"  Lock timed out after {elapsed:.1f}s  "
                  f"(last NDI={pid_ndi[-1]:.4f} if pid_ndi else 'n/a')")
            break

        ndi = read_ndi()
        error = PID_SETPOINT - ndi

        integral  += error * dt
        correction = PID_P * error + PID_I * integral
        v_current  = set_voltage(v_current + correction)

        pid_times.append(elapsed)
        pid_ndi.append(ndi)
        pid_voltages.append(v_current)

        if abs(ndi) < LOCK_THRESHOLD:
            if lock_since is None:
                lock_since = t_now
            elif t_now - lock_since >= LOCK_HOLD_S:
                V_qp_actual = v_current
                locked = True
                print(f"  Locked!  V_qp_actual={V_qp_actual:.4f} V  "
                      f"NDI={ndi:.4f}  (after {elapsed:.1f}s)")
                break
        else:
            lock_since = None

        # Busy-wait for accurate timing
        t_next = t_start + len(pid_times) * dt
        while time.perf_counter() < t_next:
            pass

except KeyboardInterrupt:
    print("  PID lock interrupted by user.")

if not locked:
    print("WARNING: PID did not lock. Proceeding with best estimate voltage.")
    V_qp_actual = v_current

# ── Step 3: compute V_target ─────────────────────────────────────────────────

target_displacement_nm = DISPLACEMENT_FRACTION * WAVELENGTH
print(f"\nComputing V_target for {DISPLACEMENT_FRACTION}*lambda = "
      f"{target_displacement_nm:.2f} nm mirror displacement "
      f"from V_qp={V_qp_actual:.4f} V")

# Brief settling pause — let the piezo and electronics stabilise
time.sleep(0.5)
ndi_check = read_ndi()
print(f"  NDI at lock point (after settle): {ndi_check:.4f}  "
      f"({'OK' if abs(ndi_check) < LOCK_THRESHOLD else 'WARNING: drifted'})")

V_target = find_v_for_displacement(spline_up, V_qp_actual, target_displacement_nm)

if V_target is None:
    raise RuntimeError(
        f"Cannot achieve {DISPLACEMENT_FRACTION}*lambda "
        f"({target_displacement_nm:.1f} nm) displacement "
        f"from V={V_qp_actual:.4f} V within [{V_MIN}, {V_MAX}] V. "
        "Check calibration model or reduce DISPLACEMENT_FRACTION.")

delta_V  = V_target - V_qp_actual
f_at_qp  = eval_f(spline_up, np.array([V_qp_actual]))[0]
f_at_tgt = eval_f(spline_up, np.array([V_target]))[0]

print(f"  V_target   = {V_target:.4f} V")
print(f"  ΔV         = {delta_V:.4f} V")
print(f"  f(V_qp)    = {f_at_qp:.2f} nm")
print(f"  f(V_tgt)   = {f_at_tgt:.2f} nm")
print(f"  Δf         = {f_at_tgt - f_at_qp:.2f} nm  "
      f"(target: {target_displacement_nm:.2f} nm)")
print(f"  Expected NDI at end: sin(2π × {DISPLACEMENT_FRACTION}) = "
      f"{np.sin(2*np.pi*DISPLACEMENT_FRACTION):.4f}")

# ── Step 4: verify still locked, then capture ramp ───────────────────────────

print(f"\nPreparing scope capture for {RAMP_DURATION_S}s ramp  "
      f"({V_qp_actual:.4f} → {V_target:.4f} V)")

# Final lock verification — abort if the piezo has drifted since locking.
# This is measured right before the scope is armed, so it reflects the
# true starting condition of the experiment.
ndi_pretest = read_ndi()
print(f"  NDI immediately before ramp: {ndi_pretest:.4f}")
if abs(ndi_pretest) > PRETEST_LOCK_THRESHOLD:
    set_voltage(0.0)
    raise RuntimeError(
        f"Lock lost before ramp: NDI={ndi_pretest:.4f} exceeds "
        f"PRETEST_LOCK_THRESHOLD={PRETEST_LOCK_THRESHOLD}. "
        "Re-run to attempt a fresh lock.")

s.setup(
    input1='in1',
    input2='in2',
    average=True,
    duration=RAMP_DURATION_S,
    trigger_source='immediately',
    trigger_delay=0,
)

SCOPE_SAMPLES = s.data_length
ACTUAL_FS     = SCOPE_SAMPLES / RAMP_DURATION_S
RAMP_INTERVAL = 0.001   # PC-side voltage update rate [s]

ramp_v  = np.linspace(V_qp_actual, V_target,
                       int(RAMP_DURATION_S / RAMP_INTERVAL))
ramp_t  = np.arange(len(ramp_v)) * RAMP_INTERVAL
scope_t = np.arange(SCOPE_SAMPLES) / ACTUAL_FS
scope_v = np.interp(scope_t, ramp_t, ramp_v)   # V at each scope sample

# Arm scope FIRST, then run ramp while it records.
s._start_trace_acquisition()

t_perf = time.perf_counter()
for i, v in enumerate(ramp_v):
    t_target = t_perf + i * RAMP_INTERVAL
    while time.perf_counter() < t_target:
        pass
    set_voltage(v)

# Poll until the scope buffer is full
print("  Waiting for scope buffer...")
t_wait = time.perf_counter()
while not s.curve_ready():
    if time.perf_counter() - t_wait > RAMP_DURATION_S + 10:
        print("  WARNING: scope timed out waiting for curve_ready()")
        break
    time.sleep(0.01)

ch1_raw = np.array(s._data_ch1)
ch2_raw = np.array(s._data_ch2)
n = min(len(ch1_raw), len(ch2_raw), SCOPE_SAMPLES)

print(f"  Captured {n} samples at {ACTUAL_FS:.0f} Sa/s")

# Normalise channels using calibration min/max
in1_lo = cal['in1']['v_min']
in1_hi = cal['in1']['v_max']
in2_lo = cal['in2']['v_min']
in2_hi = cal['in2']['v_max']

ch1_n = (ch1_raw[:n] - in1_lo) / (in1_hi - in1_lo)
ch2_n = (ch2_raw[:n] - in2_lo) / (in2_hi - in2_lo)

# NDI from measured channels
total  = ch1_n + ch2_n
ndi_measured = np.where(np.abs(total) > 1e-3,
                         (ch1_n - ch2_n) / total,
                         0.0)

# ── Step 5: model prediction ──────────────────────────────────────────────────

f_scope   = eval_f(spline_up, scope_v[:n])
delta_f   = f_scope - f_at_qp                     # displacement from QP [nm]
phase_arg = (4 * np.pi / WAVELENGTH) * delta_f    # optical phase [rad]

# The PID locked to NDI=0 but the piezo may drift slightly before the
# scope starts recording. Read the actual NDI at the first scope sample
# and use it to correct the starting phase offset.
ndi_start   = float(ndi_measured[0])
phi_start   = float(np.arcsin(np.clip(ndi_start, -1.0, 1.0)))
ndi_pred    = np.sin(phase_arg + phi_start)

print(f"  NDI at scope start : {ndi_start:.4f}  "
      f"(phase offset phi_start={phi_start:.4f} rad)")

# Goodness of fit
residual     = ndi_measured - ndi_pred
rms_residual = float(np.sqrt(np.mean(residual**2)))
ss_tot       = float(np.sum((ndi_measured - ndi_measured.mean())**2))
ss_res       = float(np.sum(residual**2))
r2           = 1 - ss_res / ss_tot if ss_tot > 0 else None

print(f"\nComparison — measured vs predicted NDI:")
print(f"  RMS residual : {rms_residual:.4f}")
print(f"  R²           : {r2:.5f}" if r2 is not None else "  R²: n/a")
print(f"  Peak residual: {np.max(np.abs(residual)):.4f}")

fringe_count = (phase_arg[-1] - phase_arg[0]) / (2 * np.pi)
print(f"  Phase swept  : {phase_arg[-1] - phase_arg[0]:.3f} rad  "
      f"= {fringe_count:.3f} fringes  (expected 2.000)")

# ── Save results ──────────────────────────────────────────────────────────────

results = {
    'timestamp':              RUN_TIMESTAMP,
    'calibration':            cal_path,
    'wavelength_nm':          WAVELENGTH,
    'displacement_fraction':  DISPLACEMENT_FRACTION,
    'target_displacement_nm': round(target_displacement_nm, 3),
    'expected_ndi_end':       round(float(np.sin(2*np.pi*DISPLACEMENT_FRACTION)), 4),
    'V_qp_estimate':          round(V_qp_estimate, 6),
    'V_qp_actual':            round(float(V_qp_actual), 6),
    'ndi_pretest':            round(float(ndi_pretest), 4),
    'V_target':               round(float(V_target), 6),
    'delta_V':                round(float(delta_V), 6),
    'f_at_qp_nm':             round(float(f_at_qp), 3),
    'f_at_target_nm':         round(float(f_at_tgt), 3),
    'delta_f_nm':             round(float(f_at_tgt - f_at_qp), 3),
    'locked':                 locked,
    'rms_residual':           round(rms_residual, 6),
    'r2':                     round(r2, 6) if r2 is not None else None,
    'fringe_count':           round(fringe_count, 4),
}

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=4)
print(json.dumps(results, indent=4))

# ── Plots ─────────────────────────────────────────────────────────────────────

# Plot 1: PID lock trace
if pid_times:
    fig1, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    fig1.suptitle(f"PID lock trace  |  {RUN_TIMESTAMP}", fontsize=14)
    axes[0].plot(pid_times, pid_ndi, color='purple', lw=0.8)
    axes[0].axhline(0,                color='gray',  ls='--', lw=0.8)
    axes[0].axhline( LOCK_THRESHOLD,  color='green', ls=':',  lw=0.8,
                     label=f'threshold ±{LOCK_THRESHOLD}')
    axes[0].axhline(-LOCK_THRESHOLD,  color='green', ls=':',  lw=0.8)
    axes[0].set_ylabel("NDI", fontsize=13)
    axes[0].set_title("NDI during PID lock", fontsize=13)
    axes[0].legend(fontsize=11);  axes[0].grid(True, alpha=0.3)
    axes[0].tick_params(labelsize=11)
    axes[1].plot(pid_times, pid_voltages, color='steelblue', lw=0.8)
    axes[1].axhline(V_qp_actual, color='red', ls='--', lw=0.8,
                    label=f'V_qp_actual = {V_qp_actual:.4f} V')
    axes[1].set_xlabel("Time (s)", fontsize=13)
    axes[1].set_ylabel("Piezo voltage (V)", fontsize=13)
    axes[1].set_title("Piezo voltage during PID lock", fontsize=13)
    axes[1].legend(fontsize=11);  axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(labelsize=11)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, 'plot_pid_lock.png'), dpi=150)
    print("Saved plot_pid_lock.png")

# Plot 2: measured vs predicted NDI during displacement ramp
fig2, axes = plt.subplots(2, 1, figsize=(13, 8))
fig2.suptitle(
    f"Displacement test ({DISPLACEMENT_FRACTION}λ optical path)  |  {RUN_TIMESTAMP}\n"
    f"V_qp={V_qp_actual:.4f} V → V_target={V_target:.4f} V  "
    f"(ΔV={delta_V:.4f} V, mirror Δf={f_at_tgt-f_at_qp:.1f} nm)  "
    f"expected NDI end = {np.sin(2*np.pi*DISPLACEMENT_FRACTION):.3f}",
    fontsize=12)

axes[0].plot(scope_v[:n], ndi_measured, color='steelblue', lw=1.0,
             alpha=0.7, label='measured NDI')
axes[0].plot(scope_v[:n], ndi_pred, color='darkorange', lw=2.0,
             ls='--', label='model prediction')
axes[0].axhline(0, color='gray', ls=':', lw=0.6)
axes[0].set_ylabel("NDI", fontsize=13)
axes[0].set_title(f"Measured vs predicted  |  R²={r2:.4f}  RMS={rms_residual:.4f}",
                  fontsize=13)
axes[0].legend(fontsize=12);  axes[0].grid(True, alpha=0.3)
axes[0].tick_params(labelsize=12)

axes[1].plot(scope_v[:n], residual, color='red', lw=0.8, alpha=0.8)
axes[1].axhline(0, color='gray', ls='--', lw=0.6)
axes[1].fill_between(scope_v[:n], residual, alpha=0.15, color='red')
axes[1].set_xlabel("Piezo voltage (V)", fontsize=13)
axes[1].set_ylabel("Residual  (measured − predicted)", fontsize=13)
axes[1].set_title(f"Residual  |  peak={np.max(np.abs(residual)):.4f}", fontsize=13)
axes[1].tick_params(labelsize=12)
axes[1].grid(True, alpha=0.3)

fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'plot_displacement_test.png'), dpi=150)
print("Saved plot_displacement_test.png")

plt.show()

# ── Clean up ──────────────────────────────────────────────────────────────────
print("\nRamping down to 0 V...")
v = float(asg.offset)
steps = 200
for i in range(steps):
    asg.offset = float(v * (1 - i / steps))
    time.sleep(0.005)
asg.offset = 0.0
asg.output_direct = 'off'
print("Done.")