"""
piezotest.py — Precision displacement test using the calibrated piezo model.

Applies a target displacement of exactly 1 wavelength (1550 nm) to the piezo
using the polynomial model f(V) from calibration.json, then compares the
measured NDI signal to the model prediction throughout the ramp.

Key metrics:
  • |NDI_end - NDI_start|        — should be ~0 (1λ = one full fringe cycle)
  • RMS(NDI_measured - NDI_model) — residual of model vs reality during ramp
  • Estimated actual displacement  — inferred from fringe count during ramp

Physics:
  NDI = A · sin(4π/λ · f(V) + φ)
  f(V) = ∫₀ᵛ f'(v) dv   [nm]        (displacement function)
  f'(V) = Σ aₖ·Vᵏ        [nm/V]     (transfer function polynomial)

  Target: Δf = f(V_target) - f(V_lock) = WAVELENGTH_NM = 1550 nm
  V_target is found by numerically inverting f(V) on a fine grid.
"""
import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

from pyrpl import Pyrpl
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import logging
import json
import os
from datetime import datetime

HOSTNAME = "rp-f0efe0.local"

# --- Safety ---
V_MIN = 0.0
V_MAX = 1.5
V_BIAS = 0.1      # initial approach voltage

# --- Target displacement ---
TARGET_NM = 1550.0    # 1 wavelength

# --- PID lock ---
KI                    = 0.0005
PID_INTERVAL          = 0.1       # s
LOCK_THRESHOLD        = 0.1
LOCK_HOLD             = 5         # consecutive PID cycles within threshold → locked
LOCK_POSITIVE_SLOPE   = True      # lock where dNDI/dV > 0 (increasing V increases NDI)

# --- Phase durations ---
APPROACH_DURATION     = 3.0       # s — initial ramp 0→V_BIAS
BASELINE_DURATION     = 5.0       # s — PID-active hold before step
RAMP_DURATION         = 5.0       # s — the test displacement ramp (monitored)
POSTSTEP_DURATION     = 5.0       # s — open-loop hold after ramp

# --- Sampling ---
SAMPLE_INTERVAL       = 0.001     # 1 kHz

# --- Load calibration ---
with open('calibration.json', 'r') as fh:
    cal = json.load(fh)
print(f"Loaded calibration: {cal['timestamp']}")

WAVELENGTH_NM = cal['wavelength_nm']
ALPHA         = cal['alpha_per_nm']

# ── Load recommended QP from calibration ─────────────────────────────────────
pm = cal.get('piezo_model')
if pm is None:
    raise RuntimeError(
        "calibration.json has no 'piezo_model' block — re-run calibration.py first."
    )
a_coeffs  = pm['transfer_function_polynomial']['a_coeffs']
A_model   = pm['ndi_model']['amplitude']
phi_model = pm['ndi_model']['phi_rad']

# Recommended QP: selected by calibration for positive slope, low hysteresis,
# low nonlinearity, and TF close to the mean.
REC_QP_VOLTAGE    = pm.get('recommended_qp_voltage',    0.15)
REC_QP_SLOPE_SIGN = pm.get('recommended_qp_slope_sign', +1)

# LOCK_POSITIVE_SLOPE must match the recommended QP's slope sign.
LOCK_POSITIVE_SLOPE = (REC_QP_SLOPE_SIGN == +1)

# Approach to slightly below the recommended QP so the PID can walk up to it
# from a known direction (avoids ambiguity about which side we're on).
V_APPROACH = max(0.0, REC_QP_VOLTAGE - 0.03)

print(f"\nRecommended QP: V={REC_QP_VOLTAGE:.4f} V  "
      f"slope_sign={REC_QP_SLOPE_SIGN:+d}  "
      f"LOCK_POSITIVE_SLOPE={LOCK_POSITIVE_SLOPE}")
print(f"Approach target: {V_APPROACH:.4f} V")
def eval_fp(a_coeffs, V):
    """f'(V) = Σ aₖ·Vᵏ  [nm/V]"""
    a = np.asarray(a_coeffs)
    V = np.asarray(V)
    return sum(a[k] * V**k for k in range(len(a)))

def eval_f(a_coeffs, V, v_ref=0.0):
    """f(V) = ∫_{v_ref}^{V} f'(v) dv = Σ aₖ·(V^{k+1} - v_ref^{k+1})/(k+1) [nm]"""
    a = np.asarray(a_coeffs)
    V = np.asarray(V)
    return sum(a[k] * (V**(k+1) - v_ref**(k+1)) / (k+1) for k in range(len(a)))

def ndi_model_func(a_coeffs, A, phi, V):
    """NDI = A · sin(α · f(V) + φ)"""
    return A * np.sin(ALPHA * eval_f(a_coeffs, V) + phi)

print(f"\nPiezo model:")
print(f"  f'(V) degree {pm['transfer_function_polynomial']['degree']}  "
      f"R²_ndi={pm['transfer_function_polynomial'].get('r2_ndi') or 'n/a'}  "
      f"R²_qp={pm['transfer_function_polynomial'].get('r2_qp') or 'n/a'}")
print(f"  NDI = {A_model:.4f} · sin(α · f(V) + {phi_model:.4f})")

# --- Normaliser ---
def make_normaliser(stats):
    a = 1.0 / (stats['v_max'] - stats['v_min'])
    b = -stats['v_min'] / (stats['v_max'] - stats['v_min'])
    return a, b

a1, b1 = make_normaliser(cal['in1'])
a2, b2 = make_normaliser(cal['in2'])

def read_ndi(scope, a1, b1, a2, b2, best_shift):
    in1_n = float(np.clip(a1 * scope.voltage_in1 + b1, 0.0, 1.1))
    in2_n = float(np.clip(a2 * scope.voltage_in2 + b2, 0.0, 1.1))
    # phase shift on in2 is effectively constant per sample; for real-time use
    # we just use the unshifted in2 (shift only matters for the model overlay)
    total = in1_n + in2_n
    denom = total if total > 0.01 else 0.01
    return (in1_n - in2_n) / denom

best_shift = cal.get('phase_offset_samples', 0)

# --- Find V_target: f(V_target) = f(V_lock) + TARGET_NM ---
# We can't know V_lock until we lock, so we precompute the f(V) curve and
# will interpolate at runtime.
V_FINE    = np.linspace(0.0, V_MAX, 10000)
F_FINE    = eval_f(a_coeffs, V_FINE)          # [nm] — fine displacement curve
FP_FINE   = eval_fp(a_coeffs, V_FINE)         # [nm/V] — fine TF curve
print(f"\nDisplacement range: f(0)={F_FINE[0]:.0f} nm  f({V_MAX}V)={F_FINE[-1]:.0f} nm")
print(f"Transfer function range: {FP_FINE.min():.0f} – {FP_FINE.max():.0f} nm/V")

def find_v_target(v_lock):
    """Find V such that f(V) - f(v_lock) = TARGET_NM."""
    f_lock   = float(eval_f(a_coeffs, v_lock))
    f_target = f_lock + TARGET_NM
    if f_target > F_FINE[-1]:
        raise ValueError(
            f"Target displacement {f_target:.0f} nm > f({V_MAX}V) = {F_FINE[-1]:.0f} nm. "
            f"Lock at a lower voltage or reduce TARGET_NM."
        )
    v_target = float(np.interp(f_target, F_FINE, V_FINE))
    return v_target, f_lock, f_target


# ── hardware ──────────────────────────────────────────────────────────────────

def safe_set(asg, v):
    v = max(V_MIN, min(V_MAX, v))
    asg.offset = v
    return v

p   = Pyrpl(config='', hostname=HOSTNAME, gui=False)
s   = p.rp.scope;   asg = p.rp.asg0
asg.setup(waveform='dc', amplitude=0.0, offset=0.0,
          output_direct='out1', trigger_source='immediately')
s.input1 = 'in1';  s.input2 = 'in2'

v_current = 0.0
integral  = 0.0
lock_count = 0

# Data buffers — continuous timeline, no gaps
times_buf  = [];  ndi_buf    = [];  v_buf     = []
phase_buf  = []   # 'approach' / 'locking' / 'baseline' / 'step' / 'poststep'

t_baseline_start = None;  t_poststep_start = None
v_locked  = None;          v_target  = None
f_locked  = None;          f_target  = None

N_SAMPLES = int(PID_INTERVAL / SAMPLE_INTERVAL)

def sample_record(t0, phase, v_now):
    ts   = time.time() - t0
    ndi  = read_ndi(s, a1, b1, a2, b2, best_shift)
    times_buf.append(ts);  ndi_buf.append(ndi);  v_buf.append(v_now)
    phase_buf.append(phase)
    return ndi

try:
    # ── approach ──────────────────────────────────────────────────────────────
    print(f"\nApproach: ramping 0 → {V_APPROACH:.4f}V over {APPROACH_DURATION}s "
          f"(recommended QP is at {REC_QP_VOLTAGE:.4f}V)...")
    steps = int(APPROACH_DURATION / SAMPLE_INTERVAL)
    for i in range(steps):
        frac = i / steps
        v_current = safe_set(asg, V_APPROACH * frac)
        time.sleep(SAMPLE_INTERVAL)
    v_current = safe_set(asg, V_APPROACH)

    # PID integrator reference: the recommended QP voltage.
    # The integrator will drive from V_APPROACH to REC_QP_VOLTAGE naturally.
    V_BIAS_PID = REC_QP_VOLTAGE

    print("Locking to quadrature (positive slope)...")
    t_start   = time.time()
    v_current = V_APPROACH
    integral  = 0.0
    phase     = 'locking'

    while True:
        t_now = time.time() - t_start

        # Collect N_SAMPLES at 1 kHz
        ndi_batch = []
        for _ in range(N_SAMPLES):
            ndi_val = sample_record(t_start, phase, v_current)
            ndi_batch.append(ndi_val)
            time.sleep(SAMPLE_INTERVAL)

        if phase == 'baseline' and (time.time() - t_baseline_start) >= BASELINE_DURATION:
            # ── frozen PID; compute V_target from model ──────────────────────
            v_locked = v_current
            try:
                v_target, f_locked, f_target = find_v_target(v_locked)
            except ValueError as e:
                print(f"ERROR: {e}")
                break

            print(f"\nBaseline complete.")
            print(f"  V_lock   = {v_locked:.6f} V   f(V_lock) = {f_locked:.1f} nm")
            print(f"  V_target = {v_target:.6f} V   f(V_target) = {f_target:.1f} nm")
            print(f"  Δf = {f_target - f_locked:.1f} nm  (target: {TARGET_NM} nm = 1 wavelength)")

            phase = 'step'

            # ── monitored linear ramp ────────────────────────────────────────
            ramp_steps = int(RAMP_DURATION / SAMPLE_INTERVAL)
            print(f"Ramping from {v_locked:.4f}V to {v_target:.4f}V over {RAMP_DURATION}s...")
            for i in range(ramp_steps):
                frac = i / ramp_steps
                v_ramp = v_locked + (v_target - v_locked) * frac
                v_current = safe_set(asg, v_ramp)
                sample_record(t_start, 'step', v_current)
                time.sleep(SAMPLE_INTERVAL)
            v_current = safe_set(asg, v_target)
            sample_record(t_start, 'step', v_current)

            phase = 'poststep'
            t_poststep_start = time.time()
            print(f"Post-step hold {POSTSTEP_DURATION}s (open-loop)...")
            continue

        if phase == 'poststep' and (time.time() - t_poststep_start) >= POSTSTEP_DURATION:
            print("Post-step complete.")
            break

        # PID update (locking + baseline only)
        if phase in ('locking', 'baseline'):
            e_mean = float(np.mean(ndi_batch))
            error  = (e_mean) if LOCK_POSITIVE_SLOPE else (-e_mean)
            # stable lock where dNDI/dV has the right sign; see comments in monitor_signal.py
            # error = in2-in1 (positive slope) or in1-in2 (negative slope)
            # Here we use NDI = (in1-in2)/(in1+in2), so:
            error = (-e_mean) if LOCK_POSITIVE_SLOPE else (e_mean)

            integral += error * PID_INTERVAL
            v_pid     = V_BIAS_PID + KI * integral
            v_pid     = max(V_MIN, min(V_MAX, v_pid))
            integral  = (v_pid - V_BIAS) / KI   # clamp anti-windup

            if phase == 'locking':
                if abs(error) < LOCK_THRESHOLD:
                    lock_count += 1
                    if lock_count >= LOCK_HOLD:
                        print(f"*** LOCKED at t={t_now:.1f}s  V={v_pid:.4f}V  NDI={e_mean:.4f} ***")
                        phase = 'baseline';  t_baseline_start = time.time();  lock_count = 0
                else:
                    lock_count = 0

            v_current = safe_set(asg, v_pid)
            status    = "baseline" if phase == 'baseline' else f"locking ({lock_count}/{LOCK_HOLD})"
            print(f"t={t_now:.1f}s  [{status}]  NDI={e_mean:.4f}  V={v_current:.4f}V")

except KeyboardInterrupt:
    print("Ctrl+C")

finally:
    print("Ramping to 0V...")
    steps = int(3.0 / SAMPLE_INTERVAL)
    for i in range(steps):
        safe_set(asg, v_current * (1 - i/steps))
        time.sleep(SAMPLE_INTERVAL)
    asg.output_direct = 'off'
    logging.root.handlers.clear()
    print("Output off.")


# ── analysis ──────────────────────────────────────────────────────────────────

t_arr     = np.array(times_buf)
ndi_arr   = np.array(ndi_buf)
v_arr     = np.array(v_buf)
phase_arr = np.array(phase_buf)

baseline_mask  = phase_arr == 'baseline'
step_mask      = phase_arr == 'step'
poststep_mask  = phase_arr == 'poststep'

print("\n─── Results ───────────────────────────────────────────────────")

if v_locked is not None and v_target is not None:
    print(f"  Target displacement:   {TARGET_NM:.0f} nm (= 1 wavelength)")
    print(f"  Voltage step applied:  {v_target - v_locked:.6f} V  "
          f"({v_locked:.4f} → {v_target:.4f} V)")
    print(f"  f(V_lock):   {f_locked:.2f} nm")
    print(f"  f(V_target): {f_target:.2f} nm")
    print(f"  Δf (model):  {f_target - f_locked:.2f} nm  (target {TARGET_NM} nm)")

if np.any(baseline_mask) and np.any(poststep_mask):
    ndi_base = float(np.mean(ndi_arr[baseline_mask]))
    ndi_post = float(np.mean(ndi_arr[poststep_mask]))
    delta_ndi = abs(ndi_post - ndi_base)
    print(f"\n  NDI baseline mean:     {ndi_base:+.5f}")
    print(f"  NDI post-step mean:    {ndi_post:+.5f}")
    print(f"  |ΔNDI|:                {delta_ndi:.5f}  "
          f"(should be ~0 for a perfect 1λ displacement; "
          f"1λ = full fringe cycle → NDI returns to start)")
    # More precise: |(λ/4π) * Δ(NDI)| is NOT right since we're far from QP.
    # Instead, count fringe cycles during the ramp.

# Count fringe cycles during the step ramp to infer actual displacement
if np.any(step_mask):
    ndi_step = ndi_arr[step_mask]
    v_step   = v_arr[step_mask]
    # Zero crossings of NDI during step ≈ number of half-fringes
    sign_changes = int(np.sum(np.diff(np.sign(ndi_step)) != 0))
    half_fringes = sign_changes
    # Displacement per half-fringe = λ/2 (one half-fringe = λ/2 mirror displacement)
    inferred_displacement_nm = half_fringes * (WAVELENGTH_NM / 2)
    print(f"\n  NDI sign changes during ramp: {sign_changes}  "
          f"(≈ {half_fringes} half-fringes = {inferred_displacement_nm:.0f} nm inferred displacement)")
    print(f"  Displacement error estimate: "
          f"{abs(inferred_displacement_nm - TARGET_NM):.0f} nm  "
          f"({100*abs(inferred_displacement_nm - TARGET_NM)/TARGET_NM:.1f}%)")

# Model comparison during ramp
if np.any(step_mask) and v_locked is not None:
    ndi_meas  = ndi_arr[step_mask]
    v_s       = v_arr[step_mask]
    ndi_pred  = ndi_model_func(a_coeffs, A_model, phi_model, v_s)
    rms_resid = float(np.sqrt(np.mean((ndi_meas - ndi_pred)**2)))
    r2_step   = 1 - np.sum((ndi_meas-ndi_pred)**2) / (np.sum((ndi_meas-ndi_meas.mean())**2)+1e-12)
    print(f"\n  NDI model vs measured (during ramp):")
    print(f"    RMS residual = {rms_resid:.4f}  R² = {r2_step:.4f}")
else:
    rms_resid = None

print("─────────────────────────────────────────────────────────────")


# ── plots ─────────────────────────────────────────────────────────────────────

phase_colors = {
    'approach':  'lightgray',
    'locking':   'gray',
    'baseline':  'steelblue',
    'step':      'darkorange',
    'poststep':  'seagreen',
}

fig = plt.figure(figsize=(14, 12))
gs  = gridspec.GridSpec(3, 2, figure=fig)

# ── Panel 1 (top left): full NDI timeline ────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
for ph, col in phase_colors.items():
    mask = phase_arr == ph
    if np.any(mask):
        ax1.plot(t_arr[mask], ndi_arr[mask], '.', color=col, ms=2, label=ph)
if np.any(baseline_mask):
    ax1.axhline(float(np.mean(ndi_arr[baseline_mask])), color='steelblue',
                 ls=':', lw=1.2, label=f'baseline mean={np.mean(ndi_arr[baseline_mask]):.4f}')
if np.any(poststep_mask):
    ax1.axhline(float(np.mean(ndi_arr[poststep_mask])), color='seagreen',
                 ls=':', lw=1.2, label=f'post-step mean={np.mean(ndi_arr[poststep_mask]):.4f}')
ax1.axhline(0, color='gray', ls='--', lw=0.6)
ax1.set_ylabel("NDI");  ax1.set_xlabel("Time (s)")
ax1.set_title("Normalised differential intensity — continuous, no blind spot during ramp")
ax1.legend(fontsize=8, ncol=4);  ax1.grid(True, alpha=0.3)

# ── Panel 2 (mid left): voltage timeline ─────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
for ph, col in phase_colors.items():
    mask = phase_arr == ph
    if np.any(mask):
        ax2.plot(t_arr[mask], v_arr[mask], '.', color=col, ms=2)
if v_locked is not None:
    ax2.axhline(v_locked,  color='steelblue',  ls=':', lw=1.0, label=f'V_lock={v_locked:.4f}V')
    ax2.axhline(v_target,  color='darkorange', ls=':', lw=1.0, label=f'V_target={v_target:.4f}V')
    ax2.legend(fontsize=8)
ax2.set_ylabel("OUT1 DC offset (V)");  ax2.set_xlabel("Time (s)")
ax2.set_title(f"Drive voltage  (step = {v_target-v_locked:.5f} V = {TARGET_NM:.0f} nm)" 
               if v_locked else "Drive voltage")
ax2.grid(True, alpha=0.3)

# ── Panel 3 (mid right): NDI vs voltage during ramp + model ──────────────────
ax3 = fig.add_subplot(gs[1, 1])
if np.any(step_mask):
    v_s   = v_arr[step_mask]
    ndi_s = ndi_arr[step_mask]
    ax3.plot(v_s, ndi_s, color='darkorange', lw=1.0, label='Measured NDI (ramp)')
    v_pred  = np.linspace(v_s.min(), v_s.max(), 500)
    ndi_pr  = ndi_model_func(a_coeffs, A_model, phi_model, v_pred)
    ax3.plot(v_pred, ndi_pr, color='black', lw=1.5, ls='--', alpha=0.8,
              label=f'Model NDI  (RMS={rms_resid:.4f})')
    ax3.axhline(0, color='gray', ls='--', lw=0.5)
    ax3.set_xlabel("Drive voltage (V)");  ax3.set_ylabel("NDI")
    ax3.set_title("Measured vs model NDI during ramp")
    ax3.legend(fontsize=8);  ax3.grid(True, alpha=0.3)

# ── Panel 4 (bottom left): residuals during ramp ─────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
if np.any(step_mask) and v_locked is not None:
    v_s      = v_arr[step_mask];  ndi_s = ndi_arr[step_mask]
    ndi_pred = ndi_model_func(a_coeffs, A_model, phi_model, v_s)
    ax4.plot(v_s, ndi_s - ndi_pred, color='darkred', lw=0.8)
    ax4.axhline(0, color='black', lw=0.8)
    ax4.fill_between(v_s, ndi_s - ndi_pred, alpha=0.3, color='red')
    ax4.set_xlabel("Drive voltage (V)");  ax4.set_ylabel("NDI residual")
    ax4.set_title(f"Residual: measured − model  (RMS={rms_resid:.4f})")
    ax4.grid(True, alpha=0.3)

# ── Panel 5 (bottom right): f(V) model + operating points ────────────────────
ax5 = fig.add_subplot(gs[2, 1])
ax5.plot(V_FINE, F_FINE, color='darkred', lw=1.8, label='f(V) [nm]')
if v_locked is not None:
    ax5.scatter([v_locked], [float(eval_f(a_coeffs, v_locked))],
                 color='steelblue', s=80, zorder=5, label=f'V_lock={v_locked:.4f}V')
    ax5.scatter([v_target], [float(eval_f(a_coeffs, v_target))],
                 color='darkorange', s=80, zorder=5, label=f'V_target={v_target:.4f}V')
    ax5.annotate(f'Δf={TARGET_NM:.0f} nm',
                  xy=((v_locked+v_target)/2, (f_locked+f_target)/2),
                  xytext=(10, -20), textcoords='offset points', fontsize=9,
                  arrowprops=dict(arrowstyle='->', color='black'))
ax5.set_xlabel("Drive voltage (V)");  ax5.set_ylabel("Displacement f(V) (nm)")
ax5.set_title("Displacement curve f(V) with lock/target points")
ax5.legend(fontsize=8);  ax5.grid(True, alpha=0.3)

fig.suptitle(
    f"Piezotest — {TARGET_NM:.0f} nm (1λ) displacement test\n"
    f"|ΔNDI| = {abs(ndi_post - ndi_base):.4f}  "
    f"Inferred Δx ≈ {inferred_displacement_nm:.0f} nm  "
    f"Error ≈ {abs(inferred_displacement_nm - TARGET_NM):.0f} nm"
    if (np.any(baseline_mask) and np.any(poststep_mask) and np.any(step_mask))
    else f"Piezotest — {TARGET_NM:.0f} nm (1λ) displacement test",
    fontsize=11
)
fig.tight_layout()

out_path = f"piezotest_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
fig.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
plt.show()