import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

from pyrpl import Pyrpl
import time
import numpy as np
import matplotlib.pyplot as plt
import logging
import json

HOSTNAME = "rp-f0efe0.local"

# --- Safety constants ---
V_MIN  = 0.0
V_MAX  = 1.0
V_BIAS = 0.1     # starting bias point in the linear (quadrature) region

# --- PID constants (locking onto quadrature, same as main.py) ---
KI           = 0.005
PID_INTERVAL = 0.1

# --- Lock point polarity ---
# The control law is v_pid = V_BIAS + KI*integral(error). For this to be a
# STABLE negative-feedback loop, the sign of error must be chosen so that
# d(error)/dv < 0 at the lock point. Since E alternates slope sign every
# half-fringe, this choice determines WHICH quadrature crossing gets locked:
#   LOCK_POSITIVE_SLOPE = False -> error = in1-in2  -> locks where dE/dv < 0
#   LOCK_POSITIVE_SLOPE = True  -> error = in2-in1  -> locks where dE/dv > 0
#                                   (increasing voltage increases the signal)
LOCK_POSITIVE_SLOPE = True

# --- Lock detection ---
LOCK_THRESHOLD = 0.1
LOCK_HOLD      = 5

# --- Sampling ---
SAMPLE_INTERVAL = 0.001   # 1kHz
N_SAMPLES       = int(PID_INTERVAL / SAMPLE_INTERVAL)

# --- Test phase durations ---
RAMP_DURATION         = 3.0   # initial ramp to bias, and final ramp down
BASELINE_DURATION     = 5.0   # held AT quadrature, PID still active, to get a clean reference reading
STEP_RAMP_DURATION    = 2.0   # smooth S-curve transition for the calibration-test step itself
POSTSTEP_HOLD_DURATION = 5.0  # held at locked_offset + voltage_step, PID OFF (open-loop test)

# --- Piezo / interferometer constants (must match calibration.py) ---
WAVELENGTH_NM = 1550.0

# Manual override for the piezo response (nm/V), referred to the actual
# DAC/sweep voltage -- i.e. this is what voltage_step = WAVELENGTH_NM /
# response_nm_per_V uses directly, NOT the raw piezo-terminal response
# unless your amplifier gain is exactly 1. Set to None to use the
# calibrated value from calibration.json's frequency_fit instead.
CUSTOM_RESPONSE_NM_PER_V = None #333.0

# --- Load calibration ---
with open('calibration.json', 'r') as f:
    cal = json.load(f)

print(f"Loaded calibration from {cal['timestamp']}")

if CUSTOM_RESPONSE_NM_PER_V is None and cal.get('frequency_fit') is None:
    raise ValueError(
        "calibration.json has no 'frequency_fit' block -- re-run the current "
        "calibration.py (per-sweep FFT analysis) before using this script, "
        "or set CUSTOM_RESPONSE_NM_PER_V above."
    )

if CUSTOM_RESPONSE_NM_PER_V is not None:
    response_nm_per_V = CUSTOM_RESPONSE_NM_PER_V
    calibrated_response_nm_per_V = (cal.get('frequency_fit') or {}).get('mean_response_nm_per_V')
    print(f"Using CUSTOM response override: {response_nm_per_V:.2f} nm/V "
          f"(calibration.json reports {calibrated_response_nm_per_V})")
else:
    response_nm_per_V = cal['frequency_fit']['mean_response_nm_per_V']
    response_std_pct  = cal['frequency_fit']['std_response_pct']
    print(f"Using calibrated response: {response_nm_per_V:.2f} nm/V "
          f"(sweep-to-sweep spread: {response_std_pct:.3f}%)")

# This is the actual test: step the offset by exactly the voltage that SHOULD
# move the mirror by one full wavelength (1550nm) of physical displacement.
# Since one interference fringe corresponds to lambda/2 of mirror motion
# (Michelson double-pass), one full wavelength of motion is exactly TWO full
# fringes (4*pi of optical phase) -- so if the calibration is correct, the
# interferometer should return to exactly the same point on the fringe it
# started from. Any mismatch directly reflects a calibration error.
voltage_step = WAVELENGTH_NM / response_nm_per_V

print(f"Voltage step for one full wavelength ({WAVELENGTH_NM} nm) of displacement: "
      f"{voltage_step:.9f} V")

if V_BIAS + voltage_step > V_MAX:
    raise ValueError(
        f"V_BIAS + voltage_step = {V_BIAS + voltage_step:.4f} V exceeds V_MAX={V_MAX} V. "
        f"Lower V_BIAS or check the calibration response value."
    )


def make_normaliser(stats):
    x_min = stats['min_mean']
    x_max = stats['max_mean']
    a = 1.0 / (x_max - x_min)
    b = -x_min / (x_max - x_min)
    return a, b

def normalise(value, a, b):
    return float(np.clip(a * value + b, 0.0, 1.0))

def sum_normalise(in1_n, in2_n):
    total = in1_n + in2_n
    if total < 0.01:
        return 0.5, 0.5
    return in1_n / total, in2_n / total

a1, b1 = make_normaliser(cal['in1'])
a2, b2 = make_normaliser(cal['in2'])

print(f"IN1 normaliser: a={a1:.4f}, b={b1:.4f}")
print(f"IN2 normaliser: a={a2:.4f}, b={b2:.4f}")


def safe_set_voltage(asg, v):
    if v < V_MIN:
        print(f"WARNING: output hit floor ({V_MIN}V) — clamping.")
    if v > V_MAX:
        print(f"WARNING: output hit ceiling ({V_MAX}V) — clamping.")
    v = max(V_MIN, min(V_MAX, v))
    asg.offset = v
    return v

def scurve_ramp(asg, v_start, v_end, duration):
    """Blocking, unmonitored ramp -- only used for the safety ramps at the
    very start (0 -> V_BIAS) and very end (-> 0V), where we don't care about
    recording data. NOT used for the calibration-test step itself anymore --
    see the inline ramp loop below, which samples every step along the way."""
    steps = int(duration / SAMPLE_INTERVAL)
    for i in range(steps):
        t = i / steps
        v = v_start + (v_end - v_start) * 0.5 * (1 - np.cos(np.pi * t))
        safe_set_voltage(asg, v)
        time.sleep(SAMPLE_INTERVAL)
    safe_set_voltage(asg, v_end)


# --- Connect ---
p = Pyrpl(config='', hostname=HOSTNAME, gui=False)
s = p.rp.scope
asg = p.rp.asg0

asg.setup(
    waveform='dc',
    amplitude=0.0,
    offset=0.0,
    output_direct='out1',
    trigger_source='immediately',
)

s.input1 = 'in1'
s.input2 = 'in2'

v_current  = 0.0
integral   = 0.0
locked     = False
lock_count = 0

# data buffers -- one continuous timeline across all phases, with a "phase"
# label per sample so the plot/analysis can split them out cleanly
times_buf  = []
in1_buf    = []
in2_buf    = []
D_buf      = []
v_buf      = []
phase_buf  = []   # 'locking' / 'baseline' / 'step' / 'poststep'

def sample_and_record(t_start, phase, v_now):
    """Read both inputs, sum-normalise, compute D, append to the continuous
    buffers. Used identically whether we're locking, holding, or mid-ramp."""
    ts = time.time() - t_start
    in1_n = normalise(s.voltage_in1, a1, b1)
    in2_n = normalise(s.voltage_in2, a2, b2)
    in1_c, in2_c = sum_normalise(in1_n, in2_n)
    D = in1_c - in2_c
    times_buf.append(ts)
    in1_buf.append(in1_c)
    in2_buf.append(in2_c)
    D_buf.append(D)
    v_buf.append(v_now)
    phase_buf.append(phase)
    return in1_c, in2_c, D

t_baseline_start = None
t_step_start     = None
t_poststep_start = None
v_locked         = None

try:
    print(f"S-curve ramping to bias {V_BIAS}V over {RAMP_DURATION}s...")
    scurve_ramp(asg, 0.0, V_BIAS, RAMP_DURATION)
    print("At bias point, starting PID lock loop...")

    t_start   = time.time()
    v_current = V_BIAS
    phase     = 'locking'

    while True:
        t_now = time.time() - t_start

        # --- collect N_SAMPLES at 1kHz ---
        in1_batch = []
        in2_batch = []

        for _ in range(N_SAMPLES):
            in1_c, in2_c, D = sample_and_record(t_start, phase, v_current)
            in1_batch.append(in1_c)
            in2_batch.append(in2_c)
            time.sleep(SAMPLE_INTERVAL)

        # --- check phase transitions (based on elapsed time within phase) ---
        if phase == 'baseline' and (time.time() - t_baseline_start) >= BASELINE_DURATION:
            v_locked = v_current
            v_target = v_locked + voltage_step
            print(f"Baseline complete. Locked offset = {v_locked:.6f}V. "
                  f"Stepping (open-loop, PID off, fully monitored) to {v_target:.6f}V "
                  f"over {STEP_RAMP_DURATION}s...")
            phase = 'step'
            t_step_start = time.time()

            # --- inline ramp: LINEAR voltage profile (not S-curve), sampling
            #     and recording every single step so there's NO blind spot
            #     during the transition ---
            ramp_steps = int(STEP_RAMP_DURATION / SAMPLE_INTERVAL)
            for i in range(ramp_steps):
                frac = i / ramp_steps
                v_ramp = v_locked + (v_target - v_locked) * frac
                v_current = safe_set_voltage(asg, v_ramp)
                sample_and_record(t_start, phase, v_current)
                time.sleep(SAMPLE_INTERVAL)
            v_current = safe_set_voltage(asg, v_target)
            sample_and_record(t_start, phase, v_current)

            phase = 'poststep'
            t_poststep_start = time.time()
            print(f"At post-step offset {v_current:.6f}V — holding {POSTSTEP_HOLD_DURATION}s (open-loop)...")
            continue

        if phase == 'poststep' and (time.time() - t_poststep_start) >= POSTSTEP_HOLD_DURATION:
            print("Post-step hold complete.")
            break

        # --- PID update (only while locking or baseline -- frozen during step/poststep) ---
        if phase in ('locking', 'baseline'):
            in1_mean = float(np.mean(in1_batch))
            in2_mean = float(np.mean(in2_batch))
            error    = (in2_mean - in1_mean) if LOCK_POSITIVE_SLOPE else (in1_mean - in2_mean)

            integral += error * PID_INTERVAL
            v_pid     = V_BIAS + KI * integral

            if v_pid >= V_MAX:
                integral = (V_MAX - V_BIAS) / KI
                v_pid    = V_MAX
            if v_pid <= V_MIN:
                integral = (V_MIN - V_BIAS) / KI
                v_pid    = V_MIN

            if phase == 'locking':
                if abs(error) < LOCK_THRESHOLD:
                    lock_count += 1
                    if lock_count >= LOCK_HOLD:
                        locked = True
                        lock_count = 0
                        print(f"*** LOCKED at t={t_now:.1f}s — holding {BASELINE_DURATION}s baseline ***")
                        phase = 'baseline'
                        t_baseline_start = time.time()
                else:
                    lock_count = 0

            v_current = safe_set_voltage(asg, v_pid)

            status = f"baseline (locked)" if phase == 'baseline' else f"locking ({lock_count}/{LOCK_HOLD})"
            print(f"t={t_now:.1f}s  [{status}]  IN1_c={in1_mean:.3f}  IN2_c={in2_mean:.3f}  "
                  f"error={error:.3f}  OUT1_dc={v_current:.3f}V")

except KeyboardInterrupt:
    print("Ctrl+C received.")

finally:
    print("Ramping down to 0V...")
    asg.setup(
        waveform='dc',
        amplitude=0.0,
        offset=v_current,
        output_direct='out1',
        trigger_source='immediately',
    )
    scurve_ramp(asg, v_current, 0.0, RAMP_DURATION)
    asg.output_direct = 'off'
    logging.root.handlers.clear()
    print("Output off.")

# --- Analysis ---
if len(times_buf) == 0:
    print("No data collected — exiting.")
else:
    t     = np.array(times_buf)
    A     = np.array(in1_buf)
    B     = np.array(in2_buf)
    D     = np.array(D_buf)
    v_arr = np.array(v_buf)
    phase_arr = np.array(phase_buf)

    baseline_mask = phase_arr == 'baseline'
    poststep_mask = phase_arr == 'poststep'

    if not np.any(baseline_mask) or not np.any(poststep_mask):
        print("Incomplete run (no baseline and/or post-step data) — skipping calibration comparison.")
        D_baseline_mean = D_poststep_mean = None
    else:
        D_baseline_mean = float(np.mean(D[baseline_mask]))
        D_poststep_mean = float(np.mean(D[poststep_mask]))
        D_baseline_std  = float(np.std(D[baseline_mask]))
        D_poststep_std  = float(np.std(D[poststep_mask]))
        delta_D = D_poststep_mean - D_baseline_mean

        # Local linearization near quadrature (derived from D = V*cos(phi),
        # dD/dx|lock = -4*pi*V/lambda, with visibility V taken as ~1 since
        # sum-normalised channels should individually span close to [0,1]):
        # displacement_error_nm ~= -(lambda/4pi) * delta_D
        implied_displacement_error_nm = -(WAVELENGTH_NM / (4 * np.pi)) * delta_D

        print(f"\n--- Calibration test result ---")
        print(f"  Baseline D (IN1_c - IN2_c): mean={D_baseline_mean:.5f}  std={D_baseline_std:.5f}")
        print(f"  Post-step D:                mean={D_poststep_mean:.5f}  std={D_poststep_std:.5f}")
        print(f"  Delta D (poststep - baseline): {delta_D:+.5f}")
        print(f"  Implied displacement error (local linearisation near quadrature): "
              f"{implied_displacement_error_nm:+.2f} nm")
        print(f"  (Step commanded: {voltage_step:.9f} V, intended to move the mirror by "
              f"exactly {WAVELENGTH_NM} nm = 2 full fringes. If D returns to ~baseline, "
              f"the calibration is validated to within the implied error above.)")

    print(f"\nSignal summary over {t[-1]:.1f}s:")
    print(f"  IN1_c  mean={A.mean():.4f}  std={A.std():.4f}")
    print(f"  IN2_c  mean={B.mean():.4f}  std={B.std():.4f}")
    print(f"  D=IN1_c-IN2_c  mean={D.mean():.4f}  std={D.std():.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    phase_colors = {'locking': 'gray', 'baseline': 'steelblue', 'step': 'orange', 'poststep': 'seagreen'}

    for ph, color in phase_colors.items():
        mask = phase_arr == ph
        if np.any(mask):
            axes[0].scatter(t[mask], D[mask], color=color, s=2, label=ph)
    axes[0].axhline(0, color='gray', linestyle='--', linewidth=0.6)
    if D_baseline_mean is not None:
        axes[0].axhline(D_baseline_mean, color='steelblue', linestyle=':', linewidth=1.2,
                         label=f'baseline mean={D_baseline_mean:.4f}')
        axes[0].axhline(D_poststep_mean, color='seagreen', linestyle=':', linewidth=1.2,
                         label=f'poststep mean={D_poststep_mean:.4f}')
    axes[0].set_ylabel("D = IN1_c - IN2_c")
    axes[0].set_title("Normalised differential intensity signal -- continuous, no blind spot during the ramp")
    axes[0].legend(loc='upper right', fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    for ph, color in phase_colors.items():
        mask = phase_arr == ph
        if np.any(mask):
            axes[1].scatter(t[mask], v_arr[mask], color=color, s=2)
    axes[1].set_ylabel("OUT1 DC offset (V)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title(f"Drive voltage  (step = {voltage_step:.6f} V = {WAVELENGTH_NM} nm displacement, linear ramp)")
    axes[1].grid(True, alpha=0.3)

    title = f"Piezo calibration test — response={response_nm_per_V:.1f} nm/V"
    if D_baseline_mean is not None:
        title += f"  |  implied displacement error: {implied_displacement_error_nm:+.1f} nm"
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()