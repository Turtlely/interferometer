import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

from pyrpl import Pyrpl
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import logging
import json

HOSTNAME = "rp-f0efe0.local"

# --- Safety constants ---
V_MIN    = 0.0
V_MAX    = 1.0
V_TARGET = 0.2

# --- Measurement constants ---
SAMPLE_INTERVAL = 0.001  # 1kHz — must match calibration
LOWPASS_CUTOFF  = 20     # Hz
RAMP_DURATION   = 6.0    # seconds

# --- Load calibration ---
with open('calibration.json', 'r') as f:
    cal = json.load(f)

print(f"Loaded calibration from {cal['timestamp']}")

# --- Validate sample rate matches calibration ---
cal_sample_rate = cal['settings']['sample_rate_hz']
if cal_sample_rate != int(1.0 / SAMPLE_INTERVAL):
    raise ValueError(f"Sample rate mismatch: calibration was {cal_sample_rate} Hz "
                     f"but this script uses {int(1.0/SAMPLE_INTERVAL)} Hz. "
                     f"Re-run calibration at the correct sample rate.")

def make_normaliser(stats):
    x_min = stats['min_mean']
    x_max = stats['max_mean']
    a = 1.0 / (x_max - x_min)
    b = -x_min / (x_max - x_min)
    return a, b

def normalise(signal, a, b):
    return np.clip(a * np.array(signal) + b, 0.0, 1.0)

a1, b1 = make_normaliser(cal['in1'])
a2, b2 = make_normaliser(cal['in2'])

print(f"IN1 normaliser: a={a1:.4f}, b={b1:.4f}")
print(f"IN2 normaliser: a={a2:.4f}, b={b2:.4f}")

def safe_set_voltage(asg, v):
    v = max(V_MIN, min(V_MAX, v))
    asg.offset = v
    return v

def scurve_ramp(asg, v_start, v_end, duration):
    steps = int(duration / SAMPLE_INTERVAL)
    for i in range(steps):
        t = i / steps
        v = v_start + (v_end - v_start) * 0.5 * (1 - np.cos(np.pi * t))
        safe_set_voltage(asg, v)
        time.sleep(SAMPLE_INTERVAL)
    safe_set_voltage(asg, v_end)

def lowpass(signal, cutoff_hz, fs, order=4):
    nyq = fs / 2
    b, a = butter(order, cutoff_hz / nyq, btype='low')
    return filtfilt(b, a, np.array(signal))

# --- Connect ---
p = Pyrpl(config='', hostname=HOSTNAME, gui=False)
s = p.rp.scope
asg = p.rp.asg0

asg.output_direct = 'out1'
asg.waveform = 'dc'
asg.amplitude = 0.0
asg.offset = 0.0

s.input1 = 'in1'
s.input2 = 'in2'

times    = []
voltages = []
in1_data = []
in2_data = []

print(f"S-curve ramping 0.0 → {V_TARGET}V over {RAMP_DURATION}s, measuring...")

v_current = 0.0
try:
    steps = int(RAMP_DURATION / SAMPLE_INTERVAL)
    t_start = time.time()
    for i in range(steps):
        t = i / steps
        v = V_TARGET * 0.5 * (1 - np.cos(np.pi * t))
        v_current = safe_set_voltage(asg, v)

        times.append(time.time() - t_start)
        voltages.append(v_current)
        in1_data.append(s.voltage_in1)
        in2_data.append(s.voltage_in2)

        time.sleep(SAMPLE_INTERVAL)

    safe_set_voltage(asg, V_TARGET)
    print(f"Reached {V_TARGET}V — stopping measurement.")

finally:
    print("Ramping down to 0V...")
    scurve_ramp(asg, v_current, 0.0, RAMP_DURATION)
    asg.output_direct = 'off'
    print("Output off.")

# --- Filter ---
sample_rate  = 1.0 / SAMPLE_INTERVAL
in1_filtered = lowpass(np.array(in1_data), LOWPASS_CUTOFF, sample_rate)
in2_filtered = lowpass(np.array(in2_data), LOWPASS_CUTOFF, sample_rate)

# --- Normalise ---
in1_norm = normalise(in1_filtered, a1, b1)
in2_norm = normalise(in2_filtered, a2, b2)

# --- Real-time sum normalisation ---
# IN1_c = IN1' / (IN1' + IN2'),  IN2_c = IN2' / (IN1' + IN2')
# sum is always 1.0 by construction, no phase correction needed
in1_norm_arr = np.array(in1_norm)
in2_norm_arr = np.array(in2_norm)
sum_norm     = in1_norm_arr + in2_norm_arr
# guard against divide by zero
sum_norm_safe  = np.where(sum_norm > 0.01, sum_norm, 1.0)
in1_corrected  = in1_norm_arr / sum_norm_safe
in2_corrected  = in2_norm_arr / sum_norm_safe
diff_corrected = in1_corrected - in2_corrected

# --- Raw sum and difference ---
in1_arr  = np.array(in1_filtered)
in2_arr  = np.array(in2_filtered)
sum_sig  = in1_arr + in2_arr
diff_sig = in1_arr - in2_arr

# --- Report quality ---
sum_mean = float(np.mean(in1_corrected + in2_corrected))
diff_var = float(np.var(diff_corrected))
print(f"Corrected sum  — mean: {sum_mean:.4f} (ideal 1.0)")
print(f"Corrected diff — variance: {diff_var:.6f}")

logging.root.handlers.clear()

# --- Plot ---
times = np.array(times)

fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

# --- Raw ---
ax1.plot(times, voltages,     color='green',     linewidth=0.8, label='OUT1 (drive)')
ax1.plot(times, in1_filtered, color='steelblue', linewidth=0.8, label='IN1')
ax1.plot(times, in2_filtered, color='tomato',    linewidth=0.8, label='IN2')
ax1.set_ylabel("Voltage (V)")
ax1.set_ylim(0, 1)
ax1.set_title("Raw inputs")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Normalised ---
ax2.plot(times, in1_norm, color='steelblue', linewidth=0.8, label="IN1'")
ax2.plot(times, in2_norm, color='tomato',    linewidth=0.8, label="IN2'")
ax2.set_ylabel("Normalised (a.u.)")
ax2.set_ylim(0, 1)
ax2.set_title("Normalised inputs")
ax2.legend()
ax2.grid(True, alpha=0.3)

# --- Raw sum and difference ---
ax3.plot(times, sum_sig,  color='purple', linewidth=0.8, label='IN1 + IN2')
ax3.plot(times, diff_sig, color='orange', linewidth=0.8, label='IN1 - IN2')
ax3.axhline(0, color='gray', linestyle='--', linewidth=0.6)
ax3.set_ylabel("Voltage (V)")
ax3.set_title("Raw sum and difference")
ax3.legend()
ax3.grid(True, alpha=0.3)

# --- Sum-corrected signals and error ---
ax4.plot(times, in1_corrected,  color='steelblue', linewidth=0.8, label="IN1_c")
ax4.plot(times, in2_corrected,  color='tomato',    linewidth=0.8, label="IN2_c")
ax4.plot(times, diff_corrected, color='orange',    linewidth=0.8, label="IN1_c - IN2_c (error)")
ax4.axhline(0,   color='gray', linestyle='--', linewidth=0.6)
ax4.axhline(0.5, color='gray', linestyle='--', linewidth=0.6)
ax4.axhline(1.0, color='gray', linestyle='--', linewidth=0.6)
ax4.set_ylabel("Corrected (a.u.)")
ax4.set_xlabel("Time (s)")
ax4.set_title("Sum-normalised signals and error signal")
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.suptitle(f"Ramp 0 → {V_TARGET}V over {RAMP_DURATION}s — sum normalisation applied")
plt.tight_layout()
plt.show()