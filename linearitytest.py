"""
linearitytest.py
=================
Tests how linear the NDI response is over a small displacement swing
centred on the quadrature point.

Steps
-----
1. Load the most recent calibration (or a specified one).
2. Software PID loop to lock NDI -> 0 at the calibration's recommended
   positive-slope quadrature point (V_qp). The actual locked voltage
   V_qp_actual is recorded — same procedure as piezotest.py.
3. Use the calibration's piezo displacement model f(V) (no NDI/sin model
   involved here) to find V_top such that
       f(V_top) - f(V_qp) = +AMPLITUDE_NM
   Physically move to V_top and measure the actual resulting NDI there
   -- call it NDI_high. Set NDI_low = -NDI_high. Return to V_qp before
   proceeding. This way the ramp's NDI bounds are tied to a real
   measurement at the +10 nm point rather than a pure model prediction,
   while low = -high by construction.
4. Verify NDI is still near 0 immediately before the ramp starts.
   If it has drifted beyond PRETEST_LOCK_THRESHOLD (or the initial lock
   never settled), automatically re-run the PID lock and retry, up to
   MAX_RAMP_SETUP_ATTEMPTS times, before giving up.
5. Drive a CLOSED-LOOP triangle ramp: step the piezo voltage up in small
   increments, reading live NDI after every step, until NDI reaches
   NDI_high -- then reverse and step down until NDI reaches NDI_low --
   repeating for N_CYCLES full up/down cycles. Because each turning
   point is decided from the actual measured NDI rather than a
   pre-computed voltage target, this guarantees the excursion always
   stays within the calibrated NDI bounds (and therefore within
   +/-AMPLITUDE_NM of displacement) regardless of piezo hysteresis or
   small errors in the displacement model -- no ASG waveform or scope
   buffer capture involved, just direct software control of asg.offset
   sampled at BUMP_RATE_HZ.
6. Convert the recorded drive-voltage trace to mirror displacement via
   the piezo model, for plotting and analysis.
7. Compare measured NDI to two predictions, both plotted against
   displacement (nm) rather than drive voltage:
     - the full nonlinear model: NDI = sin(4pi/lambda * delta_f + phi_start)
     - a straight-line (linear) fit of NDI vs displacement
   The gap between these two fits is the linearity metric: if the
   actuator/optics respond linearly over this small swing, the linear
   fit should do almost as well as the full nonlinear model.
8. Plot and save results.
"""

from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
import csv
import json
import os
import sys
import time
import glob
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME         = "rp-f0efe0.local"
CALIBRATION_DIR  = 'calibrations'   # looks for most recent run inside here

# PID lock parameters (identical to piezotest.py)
PID_P            = 0.005  # proportional gain [V/NDI]
PID_I            = 0.005  # integrator gain [V/(NDI·s)]
PID_RATE_HZ      = 200    # software PID loop rate [Hz]
PID_SETPOINT     = 0.0    # target NDI value
LOCK_THRESHOLD   = 0.05   # |NDI| must stay below this to count as locked
LOCK_HOLD_S      = 5.0    # must stay locked for this many seconds
LOCK_TIMEOUT_S   = 30.0   # give up if not locked within this time
V_MIN            = 0.0    # piezo voltage hard limits
V_MAX            = 1.0

PRETEST_LOCK_THRESHOLD = 0.05  # abort if |NDI| exceeds this right before ramp

# Ramp parameters — small closed-loop, NDI-bounded swing centred on the QP
AMPLITUDE_NM     = 10.0   # +/- mirror displacement swing from V_qp [nm]
NDI_MEASURE_SETTLE_S   = 0.3   # settle time after moving to V_top (or back) to measure NDI

# Closed-loop "bump" ramp: step the voltage up/down and flip direction
# based on live measured NDI crossing NDI_high / NDI_low, instead of
# driving a pre-computed open-loop voltage waveform. This keeps the
# excursion within the calibrated NDI (and therefore displacement)
# bounds regardless of piezo hysteresis.
N_CYCLES               = 3      # number of full up/down NDI-bounded cycles
N_STEPS_PER_HALF_CYCLE = 250    # sets voltage step size: |V_top-V_qp| / this
BUMP_RATE_HZ           = 400    # software bump-control loop rate [Hz]
# The up and down directions can have very different sensitivity (real
# hysteresis, or drift since the one-shot NDI_high calibration), so one
# direction may need far more steps than the other to reach its NDI
# bound. Give it plenty of time rather than truncating silently.
BUMP_TIMEOUT_S         = 120.0  # give up on the whole bump ramp after this long

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('linearitytests', RUN_TIMESTAMP)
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
ALPHA      = 4 * np.pi / WAVELENGTH   # optical phase per nm displacement [rad/nm]
print(f"Wavelength: {WAVELENGTH} nm")

def spline_from_cal(direction):
    """Reconstruct a BSpline from the calibration JSON. direction: 'up'/'down'"""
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

# We drive the ramp on the 'up' stroke model, same convention as piezotest.py
try:
    spline_up = spline_from_cal('up')
    print("Loaded spline model for up stroke.")
except KeyError:
    raise KeyError(
        "calibration.json does not contain piezo_model/spline_up. "
        "Make sure calibration.py saves this field.")

# Recommended QP near V_CENTER (from calibration)
rec_qp = cal['piezo_model'].get('recommended_qp', {})
V_qp_estimate = float(rec_qp.get('voltage', 0.5))
print(f"Calibration recommended QP voltage: {V_qp_estimate:.4f} V")

# ── Voltage solver: pure displacement inversion, used only to find V_top ──────

def find_v_for_displacement(spline_info, v_start, target_displacement_nm,
                             v_min=V_MIN, v_max=V_MAX, n_grid=20000):
    """
    Find V such that f(V) - f(v_start) = target_displacement_nm, using
    only the piezo displacement model (no NDI/sin relationship involved).
    Uses a dense grid evaluation then interpolates for sub-grid precision,
    picking the crossing closest to v_start (handles either sign).
    Returns None if no such V exists within [v_min, v_max].
    """
    V_grid  = np.linspace(v_min, v_max, n_grid)
    f_grid  = eval_f(spline_info, V_grid)
    f_start = eval_f(spline_info, np.array([v_start]))[0]
    delta   = f_grid - f_start - target_displacement_nm

    sign_changes = np.where(np.diff(np.sign(delta)))[0]
    if len(sign_changes) == 0:
        return None

    crossings = []
    for idx in sign_changes:
        v_cross = float(np.interp(
            0., [delta[idx], delta[idx + 1]], [V_grid[idx], V_grid[idx + 1]]))
        crossings.append(v_cross)
    crossings = np.array(crossings)
    return float(crossings[np.argmin(np.abs(crossings - v_start))])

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

# ── Step 2: software PID lock to quadrature (identical to piezotest.py) ───────

MAX_RAMP_SETUP_ATTEMPTS = 5   # how many times to auto-relock before giving up

dt = 1.0 / PID_RATE_HZ

# Continuous elapsed-time base shared across the initial lock AND any
# subsequent auto-relocks, so the PID trace plot reads as one timeline.
t_start = time.perf_counter()
pid_times, pid_ndi, pid_voltages = [], [], []

def run_pid_lock(v_start_voltage, label=""):
    """
    Runs the software PID loop starting near v_start_voltage until NDI
    holds within LOCK_THRESHOLD of zero for LOCK_HOLD_S seconds (or
    LOCK_TIMEOUT_S elapses). Live-prints NDI and lock-hold progress to
    the terminal on every iteration. Appends to the module-level
    pid_times/pid_ndi/pid_voltages traces (continuous time base).

    Returns (locked: bool, v_qp_actual: float, v_last: float)
    """
    v_current  = set_voltage(v_start_voltage)
    integral   = 0.0
    lock_since = None
    t_loop0    = time.perf_counter()
    locked_out = False
    v_qp_out   = v_current

    print(f"{label}Locking  (target NDI=0, threshold={LOCK_THRESHOLD}, "
          f"hold={LOCK_HOLD_S}s, timeout={LOCK_TIMEOUT_S}s)  "
          f"starting near V={v_start_voltage:.4f} V")

    try:
        i = 0
        while True:
            t_now       = time.perf_counter()
            elapsed_loc = t_now - t_loop0
            elapsed_tot = t_now - t_start

            if elapsed_loc > LOCK_TIMEOUT_S:
                print(f"\n{label}  Lock timed out after {elapsed_loc:.1f}s")
                break

            ndi   = read_ndi()
            error = PID_SETPOINT - ndi

            integral  += error * dt
            correction = PID_P * error + PID_I * integral
            v_current  = set_voltage(v_current + correction)

            pid_times.append(elapsed_tot)
            pid_ndi.append(ndi)
            pid_voltages.append(v_current)

            if abs(ndi) < LOCK_THRESHOLD:
                if lock_since is None:
                    lock_since = t_now
                hold_time = t_now - lock_since
            else:
                lock_since = None
                hold_time = 0.0

            # Live progress line, overwritten in place each iteration.
            print(f"\r{label}  t={elapsed_loc:6.2f}s  NDI={ndi:+.4f}  "
                  f"V={v_current:.4f}  lock_hold={hold_time:4.1f}/{LOCK_HOLD_S:.1f}s"
                  f"{'  [LOCKED]' if lock_since is not None else '          '}",
                  end='', flush=True)

            if lock_since is not None and hold_time >= LOCK_HOLD_S:
                v_qp_out   = v_current
                locked_out = True
                print(f"\n{label}  Locked!  V_qp_actual={v_qp_out:.4f} V  "
                      f"NDI={ndi:.4f}  (after {elapsed_loc:.1f}s)")
                break

            # Busy-wait for accurate timing
            i += 1
            t_next = t_loop0 + i * dt
            while time.perf_counter() < t_next:
                pass

    except KeyboardInterrupt:
        print(f"\n{label}  PID lock interrupted by user.")

    return locked_out, v_qp_out, v_current


def run_bump_ramp(v_start, ndi_low, ndi_high, n_cycles, v_step, rate_hz,
                   timeout_s, v_min=V_MIN, v_max=V_MAX, label=""):
    """
    Closed-loop, NDI-bounded triangle ramp. Steps the piezo voltage up in
    increments of v_step, reading live NDI after every step, until NDI
    reaches ndi_high -- then reverses and steps down until NDI reaches
    ndi_low -- repeating for n_cycles full up/down cycles.

    Because each turning point is decided from the actual measured NDI
    rather than a pre-computed voltage target, this guarantees the
    excursion always stays within [ndi_low, ndi_high] (and therefore
    within the intended +/-AMPLITUDE_NM of displacement) regardless of
    piezo hysteresis or small errors in the displacement model. No ASG
    waveform or scope buffer capture is involved -- this drives
    asg.offset directly, the same way run_pid_lock() does.

    Live-prints progress to the terminal each step.

    Returns (t_arr, v_arr, ndi_arr, half_cycles_done, target_half_cycles,
    limit_hits)
    as numpy arrays plus completion counters (continuous time base
    starting at 0 for this call).
    """
    v_current = set_voltage(v_start)
    direction = +1   # start by moving up toward ndi_high, matching the
                      # "+AMPLITUDE_NM in the upward direction" convention
    half_cycles_done   = 0
    target_half_cycles = 2 * n_cycles
    limit_hits         = 0   # times we hit V_MIN/V_MAX before reaching the NDI target

    t_list, v_list, ndi_list = [], [], []
    t0 = time.perf_counter()
    i = 0

    print(f"{label}Bump ramp: NDI target=[{ndi_low:+.4f}, {ndi_high:+.4f}]  "
          f"v_step={v_step:.6f} V  rate={rate_hz} Hz  {n_cycles} cycles")

    while half_cycles_done < target_half_cycles:
        t_now   = time.perf_counter()
        elapsed = t_now - t0
        if elapsed > timeout_s:
            print(f"\n{label}  WARNING: bump ramp timed out after {elapsed:.1f}s "
                  f"({half_cycles_done}/{target_half_cycles} half-cycles done) "
                  f"-- NDI target was not reached in time.")
            break

        ndi = read_ndi()
        t_list.append(elapsed)
        v_list.append(v_current)
        ndi_list.append(ndi)

        turned = False
        if direction > 0 and ndi >= ndi_high:
            direction = -1
            half_cycles_done += 1
            turned = True
        elif direction < 0 and ndi <= ndi_low:
            direction = +1
            half_cycles_done += 1
            turned = True

        print(f"\r{label}  t={elapsed:6.2f}s  NDI={ndi:+.4f}  V={v_current:.4f}  "
              f"dir={'up' if direction > 0 else 'dn'}  "
              f"half-cycle {half_cycles_done}/{target_half_cycles}"
              f"{'  [TURN]' if turned else '       '}",
              end='', flush=True)

        v_next = v_current + direction * v_step
        if v_next <= v_min or v_next >= v_max:
            # Hit a hardware voltage limit before NDI reached its target.
            # Force a reversal (like hitting the NDI bound) instead of
            # aborting outright, so a genuinely asymmetric response still
            # produces a usable, clearly-flagged trace instead of a
            # silently truncated one.
            limit_hits += 1
            print(f"\n{label}  WARNING: hit voltage limit ({v_next:.4f} V) "
                  f"before NDI reached its target -- forcing a reversal "
                  f"(hit #{limit_hits}).")
            direction *= -1
            v_next = v_current + direction * v_step
        v_current = set_voltage(v_next)

        i += 1
        t_next = t0 + i / rate_hz
        while time.perf_counter() < t_next:
            pass

    total_t = t_list[-1] if t_list else 0.0
    print(f"\n{label}  Bump ramp finished: {half_cycles_done}/{target_half_cycles} "
          f"half-cycles, {len(t_list)} samples, {total_t:.2f}s, "
          f"{limit_hits} voltage-limit reversal(s)")

    return (np.array(t_list), np.array(v_list), np.array(ndi_list),
            half_cycles_done, target_half_cycles, limit_hits)


locked, V_qp_actual, v_current = run_pid_lock(V_qp_estimate)
if not locked:
    print("WARNING: initial PID lock did not settle within the timeout; "
          "will verify/relock automatically below.")
    V_qp_actual = v_current

# ── Step 3/4: compute V_top and verify lock, auto-relocking on drift ──────────
#
# This loop covers both "is the lock still good" checks from the original
# design (right after locking, and again immediately before arming the
# scope). If NDI has drifted past threshold at either point, it
# automatically re-runs the PID lock (rather than aborting) and retries,
# up to MAX_RAMP_SETUP_ATTEMPTS times.

V_top = V_STEP = None
f_at_qp = f_at_top = None
ndi_pretest = None

for attempt in range(1, MAX_RAMP_SETUP_ATTEMPTS + 1):
    label = f"[attempt {attempt}/{MAX_RAMP_SETUP_ATTEMPTS}] "

    # Brief settling pause — let the piezo and electronics stabilise
    time.sleep(0.5)
    ndi_check = read_ndi()
    print(f"\n{label}NDI at lock point (after settle): {ndi_check:.4f}  "
          f"({'OK' if abs(ndi_check) < LOCK_THRESHOLD else 'DRIFTED'})")

    if abs(ndi_check) >= LOCK_THRESHOLD:
        print(f"{label}Lock drifted before computing ramp range. Relocking...")
        relocked, V_qp_actual, v_current = run_pid_lock(V_qp_actual, label=label)
        if not relocked:
            print(f"{label}Relock did not settle in time; will re-check and retry.")
        continue

    print(f"Computing V_top for +{AMPLITUDE_NM} nm from the piezo "
          f"displacement model (V_qp={V_qp_actual:.4f} V)")

    # V_top comes purely from the piezo displacement model f(V) --
    # no NDI/sin relationship involved in this step.
    V_top = find_v_for_displacement(spline_up, V_qp_actual, +AMPLITUDE_NM)
    if V_top is None:
        raise RuntimeError(
            f"Cannot reach +{AMPLITUDE_NM} nm displacement from "
            f"V_qp={V_qp_actual:.4f} V within [{V_MIN}, {V_MAX}] V. "
            "Check calibration model or reduce AMPLITUDE_NM.")
    if not (V_MIN <= V_top <= V_MAX):
        raise RuntimeError(
            f"Computed V_top={V_top:.4f} V falls outside piezo voltage "
            f"limits [{V_MIN}, {V_MAX}] V.")
    print(f"  V_top = {V_top:.4f} V")

    # Physically move there and measure the actual resulting NDI -- this
    # is the real ground truth for the upper bound, not a model guess.
    print(f"  Moving to V_top to measure the actual NDI there...")
    set_voltage(V_top)
    time.sleep(NDI_MEASURE_SETTLE_S)
    NDI_high = read_ndi()
    NDI_low  = -NDI_high
    print(f"  Measured NDI_high = {NDI_high:+.4f}   ->   NDI_low = -NDI_high = {NDI_low:+.4f}")

    # Return to the lock point. From here on, the ramp's actual voltage
    # bounds are found live by the bump loop (Step 5) -- we don't invert
    # the model for a "V_bot" target voltage at all, since a pre-computed
    # voltage target is exactly what let piezo hysteresis throw off the
    # low end before. |V_top - V_qp| just sets a sensible step size.
    set_voltage(V_qp_actual)
    time.sleep(NDI_MEASURE_SETTLE_S)

    V_STEP = abs(V_top - V_qp_actual) / N_STEPS_PER_HALF_CYCLE

    f_at_qp  = eval_f(spline_up, np.array([V_qp_actual]))[0]
    f_at_top = eval_f(spline_up, np.array([V_top]))[0]

    print(f"  V_top = {V_top:.4f} V   (model displacement={f_at_top - f_at_qp:+.2f} nm)")
    print(f"  V_step = {V_STEP:.6f} V  ({N_STEPS_PER_HALF_CYCLE} steps per half-cycle)")

    # Final lock verification, right before starting the bump ramp.
    ndi_pretest = read_ndi()
    print(f"  NDI immediately before ramp: {ndi_pretest:.4f}")
    if abs(ndi_pretest) <= PRETEST_LOCK_THRESHOLD:
        break  # lock confirmed good — proceed to the ramp

    print(f"{label}Lock lost before arming ramp (NDI={ndi_pretest:.4f} "
          f"exceeds PRETEST_LOCK_THRESHOLD={PRETEST_LOCK_THRESHOLD}). Relocking...")
    relocked, V_qp_actual, v_current = run_pid_lock(V_qp_actual, label=label)
    if not relocked:
        print(f"{label}Relock did not settle in time; will re-check and retry.")

else:
    set_voltage(0.0)
    raise RuntimeError(
        f"Could not maintain a stable lock through ramp setup after "
        f"{MAX_RAMP_SETUP_ATTEMPTS} auto-relock attempts "
        f"(last NDI={ndi_pretest}).")

# ── Step 5: closed-loop, NDI-bounded bump ramp (no ASG waveform / scope buffer) ─

print(f"\nStarting closed-loop bump ramp about V_qp={V_qp_actual:.4f} V")

t, v_trace, ndi_measured, half_cycles_done, target_half_cycles, limit_hits = run_bump_ramp(
    V_qp_actual, NDI_low, NDI_high, N_CYCLES, V_STEP,
    rate_hz=BUMP_RATE_HZ, timeout_s=BUMP_TIMEOUT_S)

n = len(t)
if n == 0:
    raise RuntimeError("Bump ramp produced no samples.")

ndi_measured_max = float(np.max(ndi_measured))
ndi_measured_min = float(np.min(ndi_measured))
print(f"  Measured NDI range this capture: [{ndi_measured_min:+.4f}, {ndi_measured_max:+.4f}]  "
      f"(calibration target was [{NDI_low:+.4f}, {NDI_high:+.4f}])")

v_measured_min = float(np.min(v_trace))
v_measured_max = float(np.max(v_trace))
print(f"  Voltage range actually traversed: [{v_measured_min:.4f}, {v_measured_max:.4f}] V")

# Explicit, hard-to-miss check: did the ramp actually reach both NDI
# bounds at some point, or does the data just fall short of them? A
# small tolerance accounts for landing just shy of the bound on the
# sample right before a turn is detected.
NDI_REACH_TOL = 0.1 * abs(NDI_high - NDI_low)
reached_high = ndi_measured_max >= NDI_high - NDI_REACH_TOL
reached_low  = ndi_measured_min <= NDI_low  + NDI_REACH_TOL
ramp_incomplete = (not reached_high) or (not reached_low) or (half_cycles_done < target_half_cycles)

if not reached_high:
    print(f"  *** WARNING: measured NDI never reached NDI_high={NDI_high:+.4f} "
          f"(max seen was {ndi_measured_max:+.4f}) ***")
if not reached_low:
    print(f"  *** WARNING: measured NDI never reached NDI_low={NDI_low:+.4f} "
          f"(min seen was {ndi_measured_min:+.4f}) ***")
if half_cycles_done < target_half_cycles:
    print(f"  *** WARNING: only completed {half_cycles_done}/{target_half_cycles} "
          f"half-cycles -- this data is a partial/incomplete ramp ***")
if limit_hits > 0:
    print(f"  *** WARNING: hit the voltage limit and was force-reversed "
          f"{limit_hits} time(s) -- at least one NDI bound may be "
          f"physically unreachable within [{V_MIN}, {V_MAX}] V from this "
          f"lock point ***")
if not ramp_incomplete:
    print(f"  Ramp reached both NDI bounds and completed all requested cycles.")

# ── Step 6: model prediction + linearity check ─────────────────────────────────

f_v       = eval_f(spline_up, v_trace)
delta_f   = f_v - f_at_qp                         # displacement from QP [nm]
phase_arg = (4 * np.pi / WAVELENGTH) * delta_f     # optical phase [rad]

# Correct starting phase offset from the actual first measured NDI sample,
# same trick as piezotest.py.
ndi_start = float(ndi_measured[0])
phi_start = float(np.arcsin(np.clip(ndi_start, -1.0, 1.0)))
ndi_model = np.sin(phase_arg + phi_start)

residual_model  = ndi_measured - ndi_model
rms_model       = float(np.sqrt(np.mean(residual_model**2)))
ss_tot          = float(np.sum((ndi_measured - ndi_measured.mean())**2))
r2_model        = 1 - float(np.sum(residual_model**2)) / ss_tot if ss_tot > 0 else None

# Straight-line fit of NDI vs displacement -- the linearity metric.
# If the transfer function is linear over this small swing, this simple
# fit should explain the data almost as well as the full nonlinear model.
lin_coeffs      = np.polyfit(delta_f, ndi_measured, 1)
slope_lin, intercept_lin = float(lin_coeffs[0]), float(lin_coeffs[1])
ndi_linear_fit  = np.polyval(lin_coeffs, delta_f)
residual_linear = ndi_measured - ndi_linear_fit
rms_linear      = float(np.sqrt(np.mean(residual_linear**2)))
r2_linear       = 1 - float(np.sum(residual_linear**2)) / ss_tot if ss_tot > 0 else None

ndi_pp = float(np.max(ndi_measured) - np.min(ndi_measured))
peak_nonlinearity_pct = (
    100.0 * float(np.max(np.abs(residual_linear))) / ndi_pp if ndi_pp > 0 else None
)

# Symmetric plot limits shared by the displacement-domain plots below.
NDI_PLOT_LIM = 1.15 * max(NDI_high, float(np.max(np.abs(ndi_measured))))
DISP_PLOT_LIM = AMPLITUDE_NM

print(f"\nNDI at scope start : {ndi_start:.4f}  (phase offset phi_start={phi_start:.4f} rad)")
print(f"\nNonlinear model fit  vs  linear fit:")
print(f"  Nonlinear model : RMS={rms_model:.5f}  R2={r2_model:.5f}" if r2_model is not None
      else f"  Nonlinear model : RMS={rms_model:.5f}  R2=n/a")
print(f"  Linear fit      : RMS={rms_linear:.5f}  R2={r2_linear:.5f}" if r2_linear is not None
      else f"  Linear fit      : RMS={rms_linear:.5f}  R2=n/a")
print(f"  Linear fit slope={slope_lin:.6f} 1/nm  intercept={intercept_lin:.4f}")
if peak_nonlinearity_pct is not None:
    print(f"  Peak deviation from linear fit: {peak_nonlinearity_pct:.2f}% of NDI peak-to-peak swing")

# ── Save results ──────────────────────────────────────────────────────────────

results = {
    'timestamp':               RUN_TIMESTAMP,
    'calibration':              cal_path,
    'wavelength_nm':             WAVELENGTH,
    'amplitude_nm':               AMPLITUDE_NM,
    'ndi_high_measured':           round(NDI_high, 6),
    'ndi_low_target':              round(NDI_low, 6),
    'ndi_measured_max':            round(ndi_measured_max, 6),
    'ndi_measured_min':            round(ndi_measured_min, 6),
    'V_qp_estimate':              round(V_qp_estimate, 6),
    'V_qp_actual':                round(float(V_qp_actual), 6),
    'ndi_pretest':                round(float(ndi_pretest), 4),
    'V_top':                      round(float(V_top), 6),
    'displacement_at_top_nm':      round(float(f_at_top - f_at_qp), 4),
    'V_step':                     round(float(V_STEP), 8),
    'v_measured_min':             round(v_measured_min, 6),
    'v_measured_max':             round(v_measured_max, 6),
    'displacement_measured_min_nm': round(float(np.min(delta_f)), 4),
    'displacement_measured_max_nm': round(float(np.max(delta_f)), 4),
    'n_cycles_requested':          N_CYCLES,
    'half_cycles_completed':       half_cycles_done,
    'half_cycles_target':          target_half_cycles,
    'voltage_limit_reversals':     limit_hits,
    'reached_ndi_high':            reached_high,
    'reached_ndi_low':             reached_low,
    'ramp_incomplete':             ramp_incomplete,
    'bump_rate_hz':                BUMP_RATE_HZ,
    'locked':                     locked,
    'rms_residual_model':         round(rms_model, 6),
    'r2_model':                   round(r2_model, 6) if r2_model is not None else None,
    'rms_residual_linear':        round(rms_linear, 6),
    'r2_linear':                  round(r2_linear, 6) if r2_linear is not None else None,
    'linear_fit_slope_per_nm':    round(slope_lin, 6),
    'linear_fit_intercept':       round(intercept_lin, 6),
    'ndi_peak_to_peak':           round(ndi_pp, 6),
    'peak_nonlinearity_pct':      round(peak_nonlinearity_pct, 4) if peak_nonlinearity_pct is not None else None,
}

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=4)
print("\n" + json.dumps(results, indent=4))

# ── Save time-series CSV ──────────────────────────────────────────────────────

csv_path = os.path.join(OUTPUT_DIR, 'data.csv')
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['time_s', 'piezo_V', 'displacement_nm',
                      'ndi_measured', 'ndi_model', 'ndi_linear_fit'])
    for i in range(n):
        writer.writerow([
            round(float(t[i]),             8),
            round(float(v_trace[i]),       6),
            round(float(delta_f[i]),       6),
            round(float(ndi_measured[i]),  6),
            round(float(ndi_model[i]),     6),
            round(float(ndi_linear_fit[i]), 6),
        ])
print("Saved data.csv")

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

TITLE_FLAG = "[INCOMPLETE RAMP -- see console warnings]  " if ramp_incomplete else ""

# Plot 2: displacement and NDI vs time
fig2, ax1 = plt.subplots(figsize=(13, 5))
fig2.suptitle(f"{TITLE_FLAG}NDI vs time  |  {RUN_TIMESTAMP}  |  "
              f"NDI target=[{NDI_low:+.4f}, {NDI_high:+.4f}]  "
              f"about V_qp={V_qp_actual:.4f} V", fontsize=12,
              color='red' if ramp_incomplete else 'black')
ax1.plot(t, ndi_measured, color='steelblue', lw=0.9, label='NDI (measured)')
ax1.axhline(0, color='gray', ls=':', lw=0.6)
ax1.axhline(NDI_high, color='darkorange', ls='--', lw=1.0,
            label=f'target NDI_high = {NDI_high:+.4f}')
ax1.axhline(NDI_low,  color='darkorange', ls='--', lw=1.0,
            label=f'target NDI_low = {NDI_low:+.4f}')
ax1.set_xlabel("Time (s)", fontsize=12)
ax1.set_ylabel("NDI", color='steelblue', fontsize=12)
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.grid(True, alpha=0.3)
ax1b = ax1.twinx()
ax1b.plot(t, delta_f, color='green', lw=1.0, ls='--', alpha=0.7,
          label='displacement (model)')
ax1b.set_ylabel("Displacement (nm)", color='green', fontsize=12)
ax1b.tick_params(axis='y', labelcolor='green')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc='upper right')
fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'plot_ndi_vs_time.png'), dpi=150)
print("Saved plot_ndi_vs_time.png")

# Plot 3: NDI vs displacement — measured vs nonlinear model prediction, and residual
fig3, axes = plt.subplots(2, 1, figsize=(13, 8))
fig3.suptitle(
    (f"{TITLE_FLAG}NDI vs displacement — measured vs nonlinear model  |  {RUN_TIMESTAMP}  |  "
     f"R2={r2_model:.4f}  RMS={rms_model:.4f}" if r2_model is not None else
     f"{TITLE_FLAG}NDI vs displacement — measured vs nonlinear model  |  {RUN_TIMESTAMP}"),
    fontsize=12, color='red' if ramp_incomplete else 'black')
axes[0].plot(delta_f, ndi_measured, color='steelblue', lw=1.0, alpha=0.7,
             label='measured NDI')
axes[0].plot(delta_f, ndi_model, color='darkorange', lw=2.0, ls='--',
             label='nonlinear model prediction')
axes[0].axhline(0, color='gray', ls=':', lw=0.6)
axes[0].axhline(NDI_high, color='green', ls=':', lw=1.0, alpha=0.8,
                label=f'target NDI_high = {NDI_high:+.4f}')
axes[0].axhline(NDI_low,  color='green', ls=':', lw=1.0, alpha=0.8,
                label=f'target NDI_low = {NDI_low:+.4f}')
axes[0].set_xlim(-DISP_PLOT_LIM, DISP_PLOT_LIM)
axes[0].set_ylim(-NDI_PLOT_LIM, NDI_PLOT_LIM)
axes[0].set_xlabel("Displacement (nm)", fontsize=12)
axes[0].set_ylabel("NDI", fontsize=12)
axes[0].legend(fontsize=11);  axes[0].grid(True, alpha=0.3)
axes[1].plot(delta_f, residual_model, color='red', lw=0.8, alpha=0.8)
axes[1].axhline(0, color='gray', ls='--', lw=0.6)
axes[1].fill_between(delta_f, residual_model, alpha=0.15, color='red')
axes[1].set_xlim(-DISP_PLOT_LIM, DISP_PLOT_LIM)
axes[1].set_xlabel("Displacement (nm)", fontsize=12)
axes[1].set_ylabel("Residual (measured − model)", fontsize=12)
axes[1].set_title(f"Peak residual={np.max(np.abs(residual_model)):.4f}", fontsize=11)
axes[1].grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'plot_model_comparison.png'), dpi=150)
print("Saved plot_model_comparison.png")

# Plot 4: linearity check — NDI vs displacement, measured vs straight-line fit
fig4, axes = plt.subplots(2, 1, figsize=(13, 8))
fig4.suptitle(
    f"{TITLE_FLAG}Linearity check — NDI vs displacement  |  {RUN_TIMESTAMP}  |  "
    f"linear fit R2={r2_linear:.4f}  RMS={rms_linear:.4f}"
    + (f"  |  peak nonlinearity={peak_nonlinearity_pct:.2f}% of p-p swing"
       if peak_nonlinearity_pct is not None else ""), fontsize=12,
    color='red' if ramp_incomplete else 'black')
axes[0].plot(delta_f, ndi_measured, color='steelblue', lw=1.0, alpha=0.7,
             label='measured NDI')
axes[0].plot(delta_f, ndi_linear_fit, color='black', lw=2.0, ls='--',
             label=f'linear fit (slope={slope_lin:.6f} /nm)')
axes[0].axhline(NDI_high, color='green', ls=':', lw=1.0, alpha=0.8,
                label=f'target NDI_high = {NDI_high:+.4f}')
axes[0].axhline(NDI_low,  color='green', ls=':', lw=1.0, alpha=0.8,
                label=f'target NDI_low = {NDI_low:+.4f}')
axes[0].set_xlim(-DISP_PLOT_LIM, DISP_PLOT_LIM)
axes[0].set_ylim(-NDI_PLOT_LIM, NDI_PLOT_LIM)
axes[0].set_xlabel("Displacement (nm)", fontsize=12)
axes[0].set_ylabel("NDI", fontsize=12)
axes[0].legend(fontsize=11);  axes[0].grid(True, alpha=0.3)
axes[1].plot(delta_f, residual_linear, color='purple', lw=0.8, alpha=0.8)
axes[1].axhline(0, color='gray', ls='--', lw=0.6)
axes[1].fill_between(delta_f, residual_linear, alpha=0.15, color='purple')
axes[1].set_xlim(-DISP_PLOT_LIM, DISP_PLOT_LIM)
axes[1].set_xlabel("Displacement (nm)", fontsize=12)
axes[1].set_ylabel("Residual (measured − linear fit)", fontsize=12)
axes[1].set_title(f"Peak residual={np.max(np.abs(residual_linear)):.4f}", fontsize=11)
axes[1].grid(True, alpha=0.3)
fig4.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, 'plot_linearity.png'), dpi=150)
print("Saved plot_linearity.png")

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