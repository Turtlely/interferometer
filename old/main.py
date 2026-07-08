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
V_BIAS = 0.1

# --- PID constants ---
KI           = 0.005
PID_INTERVAL = 0.1

# --- Dither constants ---
DITHER_AMP  = 0.005
DITHER_FREQ = 1.0       # Hz

# --- Lock detection ---
LOCK_THRESHOLD = 0.1
LOCK_HOLD      = 5

# --- Sampling ---
SAMPLE_INTERVAL = 0.001   # 1kHz
N_SAMPLES       = int(PID_INTERVAL / SAMPLE_INTERVAL)

# --- Measurement ---
MEASURE_DURATION = 20.0

# --- Ramp constants ---
RAMP_DURATION = 3.0

# --- Load calibration ---
with open('calibration.json', 'r') as f:
    cal = json.load(f)

print(f"Loaded calibration from {cal['timestamp']}")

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

def safe_set_offset(asg, v):
    """Set only the DC offset — ASG handles sine on top in hardware."""
    if v < V_MIN:
        print(f"WARNING: offset hit floor ({V_MIN}V) — clamping.")
    if v > V_MAX:
        print(f"WARNING: offset hit ceiling ({V_MAX}V) — clamping.")
    v = max(V_MIN, min(V_MAX, v))
    asg.offset = v
    return v

def safe_set_voltage(asg, v):
    """Set DC output with no sine — used during ramp only."""
    if v < V_MIN:
        print(f"WARNING: output hit floor ({V_MIN}V) — clamping.")
    if v > V_MAX:
        print(f"WARNING: output hit ceiling ({V_MAX}V) — clamping.")
    v = max(V_MIN, min(V_MAX, v))
    asg.offset = v
    return v

def scurve_ramp(asg, v_start, v_end, duration):
    """Ramp DC offset smoothly — sine is off during ramp."""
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

# start with DC only, no sine yet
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

# --- Ramp to bias ---
print(f"S-curve ramping to bias {V_BIAS}V over {RAMP_DURATION}s...")
scurve_ramp(asg, 0.0, V_BIAS, RAMP_DURATION)
print("At bias point, starting PID lock loop...")

t_start      = time.time()
v_current    = V_BIAS
times_buf    = []
in1_buf      = []
in2_buf      = []
v_buf        = []
measuring    = False
t_lock       = None
t_meas_start = None

try:
    while True:
        t_now = time.time() - t_start

        # --- collect N_SAMPLES at 1kHz ---
        in1_batch = []
        in2_batch = []

        for _ in range(N_SAMPLES):
            ts      = time.time() - t_start
            in1_raw = s.voltage_in1
            in2_raw = s.voltage_in2

            in1_n = normalise(in1_raw, a1, b1)
            in2_n = normalise(in2_raw, a2, b2)
            in1_c, in2_c = sum_normalise(in1_n, in2_n)

            in1_batch.append(in1_c)
            in2_batch.append(in2_c)

            if measuring:
                times_buf.append(ts - t_meas_start)
                in1_buf.append(in1_c)
                in2_buf.append(in2_c)
                v_buf.append(v_current)

            time.sleep(SAMPLE_INTERVAL)

        # stop after MEASURE_DURATION
        if measuring and (time.time() - t_meas_start) >= MEASURE_DURATION:
            print(f"Measurement complete — {len(times_buf)} samples collected.")
            break

        # --- PID update ---
        in1_mean = float(np.mean(in1_batch))
        in2_mean = float(np.mean(in2_batch))
        error    = in1_mean - in2_mean

        integral += error * PID_INTERVAL
        v_pid     = V_BIAS + KI * integral

        if v_pid >= V_MAX:
            integral = (V_MAX - V_BIAS) / KI
            v_pid    = V_MAX
        if v_pid <= V_MIN:
            integral = (V_MIN - V_BIAS) / KI
            v_pid    = V_MIN

        # --- lock detection ---
        if not locked:
            if abs(error) < LOCK_THRESHOLD:
                lock_count += 1
                if lock_count >= LOCK_HOLD:
                    locked = True
                    lock_count = 0
                    t_lock = time.time() - t_start
                    print(f"*** LOCKED at t={t_lock:.1f}s ***")
                    print(f"*** Enabling hardware sine dither and starting measurement ***")

                    # switch ASG to sine — hardware generates perfect analogue sine
                    # offset is updated by PID each iteration
                    asg.setup(
                        waveform='sin',
                        frequency=DITHER_FREQ,
                        amplitude=DITHER_AMP,
                        offset=v_pid,
                        output_direct='out1',
                        trigger_source='immediately',
                    )

                    measuring    = True
                    t_meas_start = time.time()
            else:
                lock_count = 0

        # --- update DC offset (sine runs in hardware on top) ---
        if locked:
            v_current = safe_set_offset(asg, v_pid)
        else:
            v_current = safe_set_voltage(asg, v_pid)

        status = "LOCKED+DITHER" if locked else f"locking ({lock_count}/{LOCK_HOLD})"
        print(f"t={t_now:.1f}s  [{status}]  IN1_c={in1_mean:.3f}  IN2_c={in2_mean:.3f}  "
              f"error={error:.3f}  OUT1_dc={v_current:.3f}V")

except KeyboardInterrupt:
    print("Ctrl+C received.")

finally:
    print("Ramping down to 0V...")
    # switch back to DC before ramping down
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

# --- Compute signals ---
if len(times_buf) == 0:
    print("No data collected — exiting.")
else:
    t     = np.array(times_buf)
    A     = np.array(in1_buf)
    B     = np.array(in2_buf)
    C     = A + B
    D     = A - B
    denom = np.where(C > 0.01, C, 0.01)
    E     = (A - B) / denom * 0.5

    print(f"\nSignal summary over {t[-1]:.1f}s:")
    print(f"  IN1_c  mean={A.mean():.4f}  std={A.std():.4f}")
    print(f"  IN2_c  mean={B.mean():.4f}  std={B.std():.4f}")
    print(f"  C=A+B  mean={C.mean():.4f}  std={C.std():.4f}")
    print(f"  D=A-B  mean={D.mean():.4f}  std={D.std():.4f}")
    print(f"  E      mean={E.mean():.4f}  std={E.std():.4f}")

    fig, axes = plt.subplots(5, 1, figsize=(13, 14), sharex=True)

    axes[0].plot(t, A, color='steelblue', linewidth=0.6, label='IN1_c')
    axes[0].plot(t, B, color='tomato',    linewidth=0.6, label='IN2_c')
    axes[0].set_ylabel("a.u.")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Normalised IN1_c and IN2_c")
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, C, color='purple', linewidth=0.6)
    axes[1].set_ylabel("a.u.")
    axes[1].set_title("IN1_c + IN2_c")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, D, color='orange', linewidth=0.6)
    axes[2].axhline(0, color='gray', linestyle='--', linewidth=0.6)
    axes[2].set_ylabel("a.u.")
    axes[2].set_title("IN1_c - IN2_c")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, np.array(v_buf), color='green', linewidth=0.6)
    axes[3].set_ylabel("V")
    axes[3].set_ylim(0, 1)
    axes[3].set_title("OUT1 DC offset (PID)")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(t, E, color='darkred', linewidth=0.6)
    axes[4].axhline(0, color='gray', linestyle='--', linewidth=0.6)
    axes[4].set_ylabel("a.u.")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_title("(IN1_c - IN2_c) / (IN1_c + IN2_c) × 0.5")
    axes[4].grid(True, alpha=0.3)

    plt.suptitle(f"Interferometer measurement — locked at t={t_lock:.1f}s, "
                 f"hardware sine dither {DITHER_AMP}V @ {DITHER_FREQ}Hz")
    plt.tight_layout()
    plt.show()