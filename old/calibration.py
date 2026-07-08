import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

from pyrpl import Pyrpl
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import logging
import json
from datetime import datetime

HOSTNAME = "rp-f0efe0.local"

# --- Safety constants ---
V_MIN    = 0.0
V_MAX    = 1.0
V_START  = 0.0
V_END    = 0.5
SWEEP_DURATION  = 2.0
RESET_DURATION  = 1.0
TOTAL_DURATION  = 60.0

# --- Measurement constants ---
SAMPLE_INTERVAL = 0.001  # 1kHz
LOWPASS_CUTOFF  = 40     # Hz
V_TOLERANCE     = 0.01   # V — peaks within this of V_END are sawtooth artifacts

# --- Piezo / interferometer constants ---
WAVELENGTH_NM     = 1550.0
# Michelson: light double-passes the arm, so a mirror displacement dx changes the
# optical path by 2*dx. One full fringe (2*pi phase) <-> dx = WAVELENGTH_NM / ROUND_TRIP_FACTOR.
# Set to 1 instead of 2 if you want "x" to mean round-trip path length rather than
# physical mirror/piezo displacement.
ROUND_TRIP_FACTOR = 2

# --- Per-sweep FFT frequency analysis constants ---
MIN_SAMPLES_PER_SWEEP = 20
ZERO_PAD_FACTOR = 8       # zero-padding before parabolic interpolation, removes ~0.5% systematic bias
PURITY_MIN = 0.4          # below this, a sweep's spectrum doesn't have one clear dominant frequency
MAD_Z_THRESH = 3.5        # modified z-score threshold for statistical outlier rejection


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

def make_normaliser(stats):
    x_min = stats['min_mean']
    x_max = stats['max_mean']
    a = 1.0 / (x_max - x_min)
    b = -x_min / (x_max - x_min)
    return a, b

def normalise(signal, a, b):
    return np.clip(a * np.array(signal) + b, 0.0, 1.0)

def normalised_diff(in1_norm, in2_norm):
    """(I1-I2)/(I1+I2), safely handling near-zero denominators."""
    total = in1_norm + in2_norm
    denom = np.where(np.abs(total) > 1e-3, total, 1e-3)
    return (in1_norm - in2_norm) / denom

def calc_stats(signal, times, voltages_arr):
    peaks,   _ = find_peaks(signal,  prominence=0.05)
    troughs, _ = find_peaks(-signal, prominence=0.05)

    # remove peaks/troughs that coincide with the sawtooth top (drive at V_END)
    peaks   = np.array([p for p in peaks   if abs(voltages_arr[p] - V_END) > V_TOLERANCE], dtype=int)
    troughs = np.array([t for t in troughs if abs(voltages_arr[t] - V_END) > V_TOLERANCE], dtype=int)

    peak_vals   = signal[peaks]
    trough_vals = signal[troughs]

    print(f"  Found {len(peak_vals)} peaks, {len(trough_vals)} troughs after filtering")

    max_mean    = float(np.mean(peak_vals))
    max_var     = float(np.var(peak_vals))
    min_mean    = float(np.mean(trough_vals))
    min_var     = float(np.var(trough_vals))
    center_mean = (max_mean + min_mean) / 2
    center_var  = (max_var + min_var) / 4
    amplitude   = (max_mean - min_mean) / 2

    if len(peaks) >= 2:
        peak_times    = times[peaks]
        periods       = np.diff(peak_times)
        fringe_period = float(np.mean(periods))
    else:
        fringe_period = None
        print("  WARNING: not enough peaks to estimate fringe period")

    return {
        "max_mean":        round(max_mean,    6),
        "max_variance":    round(max_var,     6),
        "min_mean":        round(min_mean,    6),
        "min_variance":    round(min_var,     6),
        "center_mean":     round(center_mean, 6),
        "center_variance": round(center_var,  6),
        "amplitude":       round(amplitude,   6),
        "fringe_period_s": round(fringe_period, 6) if fringe_period else None,
    }, peaks, troughs

def find_optimal_phase(in1_norm, in2_norm, fringe_period, sample_interval):
    """Find phase shift of IN2 that minimises variance of IN1' + IN2' around 1.0."""
    max_shift = int(round(fringe_period / sample_interval))
    best_shift = 0
    best_var   = np.inf

    for shift in range(-max_shift, max_shift + 1):
        if shift > 0:
            in2_shifted = np.concatenate([in2_norm[shift:],
                                          np.full(shift, in2_norm[-1])])
        elif shift < 0:
            in2_shifted = np.concatenate([np.full(-shift, in2_norm[0]),
                                          in2_norm[:shift]])
        else:
            in2_shifted = in2_norm

        var = np.var(in1_norm + in2_shifted)
        if var < best_var:
            best_var   = var
            best_shift = shift

    phase_rad = best_shift * sample_interval / fringe_period * 2 * np.pi
    print(f"  Optimal shift: {best_shift} samples → {phase_rad:.4f} rad  "
          f"(sum variance: {best_var:.6f})")
    return round(phase_rad, 6), best_shift

def detect_sweep_id(voltages_arr):
    """Recover which sweep/trial each sample belongs to. Within a sweep the
    recorded voltage rises monotonically (sawtooth); a drop marks the start
    of the next sweep (the S-curve reset itself isn't in the recorded data)."""
    sweep_id = np.zeros(len(voltages_arr), dtype=int)
    sweep_id[1:] = np.cumsum(np.diff(voltages_arr) < 0)
    return sweep_id

def fft_dominant_frequency(v_sorted, e_sorted):
    """Pure spectral analysis for ONE sweep: find the dominant frequency
    component of E vs voltage via FFT. No curve fitting.

    Returns (f_peak, purity):
      f_peak  -- dominant frequency in cycles/V, refined via parabolic
                 interpolation on a zero-padded spectrum for sub-bin precision
      purity  -- fraction of (non-DC) spectral power concentrated in that one
                 peak bin, computed from the UN-padded spectrum (zero-padding
                 changes the bin count and would distort this ratio if used
                 directly) -- used as a fit-quality stand-in for rejection
    """
    dv = np.mean(np.diff(v_sorted))
    e_detrend = e_sorted - np.mean(e_sorted)
    n = len(e_detrend)
    window = np.hanning(n)
    e_windowed = e_detrend * window

    spec0 = np.fft.rfft(e_windowed)
    power0 = np.abs(spec0) ** 2
    power0[0] = 0.0
    total_power = np.sum(power0)
    peak_idx0 = int(np.argmax(power0))
    purity = float(power0[peak_idx0] / total_power) if total_power > 0 else 0.0

    n_fft = n * ZERO_PAD_FACTOR
    spec = np.fft.rfft(e_windowed, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=dv)
    power = np.abs(spec) ** 2
    power[0] = 0.0
    peak_idx = int(np.argmax(power))
    if 0 < peak_idx < len(power) - 1:
        a, b, g = power[peak_idx - 1], power[peak_idx], power[peak_idx + 1]
        denom = (a - 2 * b + g)
        delta = 0.5 * (a - g) / denom if denom != 0 else 0.0
    else:
        delta = 0.0
    bin_width = freqs[1] - freqs[0]
    f_peak = freqs[peak_idx] + delta * bin_width

    return float(f_peak), purity

def per_sweep_frequency_analysis(voltages_arr, e_signal, sweep_id, wavelength_nm, round_trip_factor):
    """For each sweep independently, find the dominant FFT frequency (no
    curve fitting). Per-sweep, not pooled: pooling all sweeps assumes the
    whole dataset traces ONE coherent sine curve in voltage, which breaks
    down if sweeps carry different phase/frequency due to piezo hysteresis
    (the pooled scatter becomes a "fan", not one curve). Per-sweep FFT only
    needs coherence WITHIN one continuous monotonic sweep."""
    n_sweeps = int(sweep_id[-1] + 1) if len(sweep_id) else 0
    per_sweep = []

    for sid in range(n_sweeps):
        mask = sweep_id == sid
        if np.sum(mask) < MIN_SAMPLES_PER_SWEEP:
            continue
        v_s, e_s = voltages_arr[mask], e_signal[mask]
        order = np.argsort(v_s)
        v_s, e_s = v_s[order], e_s[order]

        f_peak, purity = fft_dominant_frequency(v_s, e_s)
        response_nm_per_V = (wavelength_nm / round_trip_factor) * f_peak
        per_sweep.append({
            "sweep_id": sid,
            "n_samples": int(np.sum(mask)),
            "f_cycles_per_V": f_peak,
            "purity": purity,
            "response_nm_per_V": response_nm_per_V,
        })

    if not per_sweep:
        raise RuntimeError("No sweep produced a valid result -- check sweep detection / data quality.")

    return per_sweep, n_sweeps

def reject_outliers(per_sweep, purity_min=PURITY_MIN, mad_z_thresh=MAD_Z_THRESH):
    """Two-stage rejection: (1) drop sweeps with low spectral purity -- no
    single frequency clearly dominates that sweep's data; (2) among the
    rest, drop sweeps whose frequency is a robust statistical outlier
    (modified z-score) -- catches sweeps with a clean-looking spectrum
    that's just at the wrong frequency."""
    kept, rejected = [], []
    for s in per_sweep:
        s = dict(s)
        if s["purity"] < purity_min:
            s["rejected_reason"] = f"low spectral purity ({s['purity']:.3f} < {purity_min})"
            rejected.append(s)
        else:
            kept.append(s)

    if len(kept) >= 5:
        resp = np.array([s["response_nm_per_V"] for s in kept])
        median = float(np.median(resp))
        mad = float(np.median(np.abs(resp - median)))
        if mad > 0:
            still_kept = []
            for s in kept:
                z = 0.6745 * (s["response_nm_per_V"] - median) / mad
                if abs(z) > mad_z_thresh:
                    s = dict(s)
                    s["rejected_reason"] = f"statistical outlier (modified z={z:.2f})"
                    rejected.append(s)
                else:
                    still_kept.append(s)
            kept = still_kept

    return kept, rejected

def summarize_frequency_fit(kept, n_sweeps_detected, n_sweeps_fit):
    responses = np.array([s["response_nm_per_V"] for s in kept])
    mean_response = float(np.mean(responses))
    std_response = float(np.std(responses))
    median_response = float(np.median(responses))
    mad_response = float(np.median(np.abs(responses - median_response)) * 1.4826)

    return {
        "n_sweeps_detected": n_sweeps_detected,
        "n_sweeps_fit": n_sweeps_fit,
        "n_sweeps_kept": len(kept),
        "n_sweeps_rejected": n_sweeps_fit - len(kept),
        "mean_response_nm_per_V": round(mean_response, 2),
        "std_response_nm_per_V": round(std_response, 2),
        "std_response_pct": round(100 * std_response / mean_response, 3),
        "median_response_nm_per_V": round(median_response, 2),
        "mad_response_nm_per_V": round(mad_response, 2),
        "purity_min_threshold": PURITY_MIN,
        "mad_z_threshold": MAD_Z_THRESH,
        "note": (
            "Pure FFT dominant-frequency analysis per sweep, no curve fitting. "
            "mean/std computed from sweeps that passed both rejection stages "
            "(spectral purity and statistical outlier checks) -- see "
            "n_sweeps_kept vs n_sweeps_fit and rejected_sweeps for details. "
            "std_response_pct is the sweep-to-sweep spread as a percent of "
            "the mean -- the practical hysteresis/repeatability metric."
        ),
    }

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

# disable PWM to prevent interference on ADC inputs
p.rp.pwm0.input = 'off'
p.rp.pwm1.input = 'off'

times    = []
voltages = []
in1_data = []
in2_data = []

sweep_steps = int(SWEEP_DURATION / SAMPLE_INTERVAL)
sweep_ramp  = np.linspace(V_START, V_END, sweep_steps)

print(f"Sample rate: {1/SAMPLE_INTERVAL:.0f} Hz  |  "
      f"Sweep: {V_START}→{V_END}V in {SWEEP_DURATION}s  |  "
      f"Reset: {RESET_DURATION}s S-curve  |  "
      f"Total: {TOTAL_DURATION}s")

print(f"S-curve ramping to start {V_START}V...")
scurve_ramp(asg, 0.0, V_START, 1.0)
print("Starting sawtooth sweeps...")

v_current  = V_START
t_measured = 0.0
sweep_num  = 0

try:
    while t_measured < TOTAL_DURATION:
        sweep_num += 1
        print(f"Sweep {sweep_num}  (measured so far: {t_measured:.1f}s)")

        t_sweep_start = time.time()
        for v in sweep_ramp:
            t_now = t_measured + (time.time() - t_sweep_start)
            v_current = safe_set_voltage(asg, v)
            times.append(t_now)
            voltages.append(v_current)
            in1_data.append(s.voltage_in1)
            in2_data.append(s.voltage_in2)
            time.sleep(SAMPLE_INTERVAL)

        t_measured += time.time() - t_sweep_start

        if t_measured >= TOTAL_DURATION:
            break

        scurve_ramp(asg, V_END, V_START, RESET_DURATION)
        v_current = V_START

finally:
    print("Ramping down to 0V...")
    scurve_ramp(asg, v_current, 0.0, 1.0)
    asg.output_direct = 'off'
    print("Output off.")

# --- Filter ---
sample_rate   = 1.0 / SAMPLE_INTERVAL
in1_filtered  = lowpass(np.array(in1_data), LOWPASS_CUTOFF, sample_rate)
in2_filtered  = lowpass(np.array(in2_data), LOWPASS_CUTOFF, sample_rate)
times_arr     = np.array(times)
voltages_arr  = np.array(voltages)

# --- Calibration stats ---
print("IN1 stats:")
in1_stats, peaks1, troughs1 = calc_stats(in1_filtered, times_arr, voltages_arr)
print("IN2 stats:")
in2_stats, peaks2, troughs2 = calc_stats(in2_filtered, times_arr, voltages_arr)

# --- Normalise for phase optimisation ---
a1, b1 = make_normaliser(in1_stats)
a2, b2 = make_normaliser(in2_stats)
in1_norm = normalise(in1_filtered, a1, b1)
in2_norm = normalise(in2_filtered, a2, b2)

# --- Find optimal phase offset ---
fringe_period = in1_stats['fringe_period_s'] or in2_stats['fringe_period_s']
if fringe_period:
    print("Finding optimal phase offset...")
    phase_rad, best_shift = find_optimal_phase(in1_norm, in2_norm,
                                               fringe_period, SAMPLE_INTERVAL)
else:
    phase_rad  = None
    best_shift = 0
    print("WARNING: could not compute phase offset — insufficient peaks")

# --- Normalised intensity difference signal ---
if np.isnan(in1_stats['min_mean']) or np.isnan(in1_stats['max_mean']) or \
   np.isnan(in2_stats['min_mean']) or np.isnan(in2_stats['max_mean']):
    raise RuntimeError(
        "Calibration sweep did not cover at least one full fringe period on both "
        "channels (a peak or trough was missing on IN1 and/or IN2 — see counts above). "
        "Increase V_END (or reduce the expected piezo response range) so the "
        f"{V_START}-{V_END}V sweep spans more than one fringe period, then rerun."
    )

E = normalised_diff(in1_norm, in2_norm)

# --- Per-sweep FFT dominant-frequency analysis (no curve fitting) ---
print("Computing dominant frequency per sweep (FFT, no curve fitting)...")
sweep_id = detect_sweep_id(voltages_arr)
frequency_fit = None
per_sweep_results = None
rejected_sweeps = None
try:
    per_sweep_results, n_sweeps_detected = per_sweep_frequency_analysis(
        voltages_arr, E, sweep_id, WAVELENGTH_NM, ROUND_TRIP_FACTOR
    )
    n_sweeps_fit = len(per_sweep_results)

    kept, rejected_sweeps = reject_outliers(per_sweep_results)
    if not kept:
        raise RuntimeError("All sweeps were rejected -- check PURITY_MIN/MAD_Z_THRESH or data quality.")

    frequency_fit = summarize_frequency_fit(kept, n_sweeps_detected, n_sweeps_fit)

    print(f"  Analyzed {n_sweeps_fit}/{n_sweeps_detected} sweeps, "
          f"kept {frequency_fit['n_sweeps_kept']} after rejecting {frequency_fit['n_sweeps_rejected']}")
    for rs in rejected_sweeps:
        print(f"    REJECTED sweep {rs['sweep_id']}: {rs['rejected_reason']}")
    print(f"  Mean response:   {frequency_fit['mean_response_nm_per_V']:.2f} nm/V")
    print(f"  Std (sweeps):    {frequency_fit['std_response_nm_per_V']:.2f} nm/V "
          f"({frequency_fit['std_response_pct']:.3f}%)")
    print(f"  Median response: {frequency_fit['median_response_nm_per_V']:.2f} nm/V")
    print(f"  MAD (robust):    {frequency_fit['mad_response_nm_per_V']:.2f} nm/V")

except RuntimeError as e:
    print(f"  WARNING: per-sweep frequency analysis failed: {e}")

calibration = {
    "timestamp": datetime.now().isoformat(timespec='seconds'),
    "settings": {
        "sample_rate_hz":    int(1.0 / SAMPLE_INTERVAL),
        "lowpass_cutoff_hz": LOWPASS_CUTOFF,
        "total_duration_s":  TOTAL_DURATION,
        "sweep_duration_s":  SWEEP_DURATION,
        "reset_duration_s":  RESET_DURATION,
        "v_start":           V_START,
        "v_end":             V_END,
    },
    "in1": in1_stats,
    "in2": in2_stats,
    "phase_offset_rad": phase_rad,
    "fringe_period_s":  fringe_period,
    "frequency_fit": frequency_fit,
    "per_sweep_results": per_sweep_results,
    "rejected_sweeps": rejected_sweeps,
    "raw_data": {
        "note": "all arrays share a common index, one entry per sample",
        "times_s":          [round(float(t), 6) for t in times_arr],
        "voltages_V":       [round(float(v), 6) for v in voltages_arr],
        "in1_raw_V":        [round(float(v), 6) for v in in1_data],
        "in2_raw_V":        [round(float(v), 6) for v in in2_data],
        "in1_filtered_V":   [round(float(v), 6) for v in in1_filtered],
        "in2_filtered_V":   [round(float(v), 6) for v in in2_filtered],
        "in1_normalised":   [round(float(v), 6) for v in in1_norm],
        "in2_normalised":   [round(float(v), 6) for v in in2_norm],
        "normalised_diff":  [round(float(v), 6) for v in E],
    },
}

with open('calibration.json', 'w') as f:
    json.dump(calibration, f, indent=4)

print("Calibration saved to calibration.json")
# print everything except the bulky raw_data/per_sweep blocks to keep the console readable
summary = {k: v for k, v in calibration.items()
           if k not in ("raw_data", "per_sweep_results", "rejected_sweeps")}
print(json.dumps(summary, indent=4))

logging.root.handlers.clear()

# --- Plots: three separate figures (each gets full room) ---

# Figure 1: raw sweep vs time, with detected peaks/troughs marked
fig1, ax_raw = plt.subplots(figsize=(13, 5))
ax_raw.plot(times_arr, voltages,     color='green',     linewidth=0.6, label='OUT1 (drive)')
ax_raw.plot(times_arr, in1_filtered, color='steelblue', linewidth=0.5, label='IN1')
ax_raw.plot(times_arr, in2_filtered, color='tomato',    linewidth=0.5, label='IN2')
for sig, color, peaks, troughs in [
    (in1_filtered, 'steelblue', peaks1, troughs1),
    (in2_filtered, 'tomato',    peaks2, troughs2),
]:
    ax_raw.plot(times_arr[peaks],   sig[peaks],   'v', color=color, markersize=3)
    ax_raw.plot(times_arr[troughs], sig[troughs], '^', color=color, markersize=3)
ax_raw.set_xlabel("Time (s)")
ax_raw.set_ylabel("Voltage (V)")
ax_raw.set_ylim(0, 1)
ax_raw.set_title("Raw calibration sweep (vs time)")
ax_raw.legend(loc='upper right', fontsize=9)
ax_raw.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig('calibration_raw.png', dpi=150)
print("Saved plot to calibration_raw.png")

if per_sweep_results is not None:
    rejected_ids = {rs["sweep_id"] for rs in rejected_sweeps}
    kept_list = [s for s in per_sweep_results if s["sweep_id"] not in rejected_ids]

    # Figure 2: per-sweep response estimate vs sweep index -- the key diagnostic
    fig2, ax_freq = plt.subplots(figsize=(12, 5))
    ax_freq.scatter([s["sweep_id"] for s in kept_list],
                     [s["response_nm_per_V"] for s in kept_list],
                     color='steelblue', s=30, zorder=3, label='kept')
    if rejected_sweeps:
        ax_freq.scatter([rs["sweep_id"] for rs in rejected_sweeps],
                         [rs["response_nm_per_V"] for rs in rejected_sweeps],
                         color='crimson', marker='x', s=60, zorder=4, label='rejected')
    ax_freq.axhline(frequency_fit["mean_response_nm_per_V"], color='black', linewidth=1.5,
                     label=f"mean = {frequency_fit['mean_response_nm_per_V']:.1f} nm/V")
    ax_freq.axhspan(
        frequency_fit["mean_response_nm_per_V"] - frequency_fit["std_response_nm_per_V"],
        frequency_fit["mean_response_nm_per_V"] + frequency_fit["std_response_nm_per_V"],
        color='gray', alpha=0.2, label='±1 std (kept sweeps)',
    )
    ax_freq.set_xlabel("Sweep / trial index (chronological)")
    ax_freq.set_ylabel("Dominant-frequency piezo response (nm/V)")
    ax_freq.set_title(
        f"Per-sweep FFT frequency: {frequency_fit['mean_response_nm_per_V']:.1f} "
        f"± {frequency_fit['std_response_nm_per_V']:.1f} nm/V "
        f"({frequency_fit['std_response_pct']:.2f}% spread, "
        f"{frequency_fit['n_sweeps_kept']}/{frequency_fit['n_sweeps_fit']} kept)"
    )
    ax_freq.legend(loc='best', fontsize=9)
    ax_freq.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig('frequency_per_sweep.png', dpi=150)
    print("Saved plot to frequency_per_sweep.png")

    # Figure 3: pooled E vs V scatter, for visual reference, colored by sweep
    fig3, ax_pool = plt.subplots(figsize=(13, 7))
    sort_idx = np.argsort(voltages_arr)
    sc = ax_pool.scatter(voltages_arr[sort_idx], E[sort_idx], c=sweep_id[sort_idx],
                          cmap='viridis', s=3, alpha=0.4, linewidths=0)
    cbar = fig3.colorbar(sc, ax=ax_pool, pad=0.01)
    cbar.set_label('Sweep / trial index (chronological)')
    ax_pool.axhline(0, color='gray', linestyle=':', linewidth=0.6)
    ax_pool.set_xlim(V_START, V_END)
    ax_pool.set_xlabel("Drive voltage (V)")
    ax_pool.set_ylabel("a.u.")
    ax_pool.set_title("Normalised intensity difference vs voltage (all sweeps pooled, for reference)")
    ax_pool.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig('calibration_pooled_scatter.png', dpi=150)
    print("Saved plot to calibration_pooled_scatter.png")
else:
    print("Skipping frequency plots since the per-sweep analysis failed.")

plt.show()