"""
Piezo calibration — triangle wave sweep (hysteresis characterisation)
=====================================================================
Drive the piezo with a triangle wave (0 → V_END → 0, repeating).
Monitor both photodiodes and compute:

  • Normalisation constants (min/max) per channel
  • Phase offset between channels
  • NDI = (V1' - V2') / (V1' + V2')
  • Transfer function f'(V) [nm/V] at each quadrature point,
    split by sweep direction (up / down) to quantify hysteresis
  • Displacement function f(V) [nm] = integral of f'(V), f(0)=0
  • Full sinusoidal model: NDI = A · sin(4π/λ · f(V) + φ)

Piezo model
-----------
  f'(V)  — transfer function [nm/V]: displacement per volt
  f(V)   — cumulative displacement [nm] from V=0 (integral of f')
  NDI    = A · sin(4π/λ · f(V) + φ)

f'(V) is measured at each NDI=0 quadrature point via a local linear
fit of dNDI/dV.  A polynomial is fitted to those slope measurements;
integrating it (with f(0)=0) gives f(V).  A and φ are then fitted
by linear least squares to the NDI data.

The combined fit uses both:
  1. Dense NDI(V) data — phase-unwrapped per sweep  (~thousands of pts)
  2. Sparse QP slope data — direct f'(V) measurements (~tens of pts)
"""

import os
import sys
import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

from pyrpl import Pyrpl
import time
import numpy as np

# ── Windows timer resolution fix ─────────────────────────────────────────────
# Windows default timer resolution is ~15 ms.  timeBeginPeriod(1) requests
# 1 ms resolution system-wide for the lifetime of this process.
# This improves time.sleep() accuracy but busy-waiting below is still used
# for the inner loop to guarantee sub-millisecond step timing.
if sys.platform == 'win32':
    import ctypes
    ctypes.windll.winmm.timeBeginPeriod(1)
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks, medfilt
import logging
import json
from datetime import datetime


# ── Configuration ─────────────────────────────────────────────────────────────

HOSTNAME = "rp-f0efe0.local"

# Voltage sweep
V_MIN            = 0.0
V_MAX            = 1.0
V_START          = 0.0   # triangle wave starts and ends here
V_END            = 1.0   # triangle wave peak
SWEEP_DURATION   = 2.0   # seconds per half-cycle (up OR down)
TOTAL_DURATION   = 60.0  # total acquisition time [s]

# Samples within V_FIT_MARGIN of either sweep boundary are excluded from
# fitting.  The piezo hasn't fully settled at the very start of each
# half-sweep, and the turnaround creates transient artefacts.
V_FIT_MARGIN = 0.05      # V

# Acquisition
SAMPLE_INTERVAL  = 0.001  # s  (1 kHz)
LOWPASS_CUTOFF   = 40     # Hz

# Interferometer
WAVELENGTH_NM        = 1550.0
ALPHA                = 4 * np.pi / WAVELENGTH_NM   # rad/nm
DISPLACEMENT_FACTOR  = -WAVELENGTH_NM / (4 * np.pi)  # nm/NDI (near-QP linear est.)

# Transfer-function polynomial fit
TF_POLY_MAX_DEGREE = 5
TF_WINDOW_PTS      = 20   # samples each side of a zero-crossing for slope estimate

# Relative weights in the combined polynomial fit
WEIGHT_NDI = 10.0
WEIGHT_QP  =  1.0

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('calibrations', RUN_TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")


# ════════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════════

def set_dc(asg, v):
    v = float(np.clip(v, V_MIN, V_MAX))
    asg.offset = v
    return v


def linear_ramp(asg, v_start, v_end, duration):
    steps = max(2, int(duration / SAMPLE_INTERVAL))
    for i in range(steps):
        set_dc(asg, v_start + (v_end - v_start) * i / steps)
        time.sleep(SAMPLE_INTERVAL)
    set_dc(asg, v_end)


def lowpass(sig, cutoff, fs, order=4):
    b, a = butter(order, cutoff / (fs / 2), btype='low')
    return filtfilt(b, a, np.asarray(sig, dtype=float))


def make_normaliser(v_min, v_max):
    """Return (a, b) such that a*v + b maps [v_min, v_max] -> [0, 1]."""
    span = v_max - v_min
    return 1.0 / span, -v_min / span


def normalise(sig, a, b):
    return a * np.asarray(sig, dtype=float) + b


def ndi_signal(v1n, v2n):
    total = v1n + v2n
    return (v1n - v2n) / np.where(np.abs(total) > 1e-3, total, 1e-3)


def x_tilde(ndi):
    """Linear near-quadrature displacement estimate [nm]."""
    return DISPLACEMENT_FACTOR * np.asarray(ndi, dtype=float)


# ── Sweep direction detection ─────────────────────────────────────────────────

def detect_sweep_segments(voltages):
    """
    Split the voltage trace into monotone half-sweeps (up or down).

    Returns
    -------
    seg_id  : int array, segment index for each sample (0, 1, 2, ...)
    seg_dir : int array, +1 = ascending half-sweep, -1 = descending
    """
    seg_id  = np.zeros(len(voltages), dtype=int)
    seg_dir = np.zeros(len(voltages), dtype=int)

    dv = np.diff(voltages)
    nonzero = np.where(dv != 0)[0]
    curr_dir = int(np.sign(dv[nonzero[0]])) if len(nonzero) else 1

    seg_dir[0] = curr_dir
    curr_seg   = 0

    for i in range(1, len(voltages)):
        if i < len(dv) and dv[i] != 0:
            new_dir = int(np.sign(dv[i]))
            if new_dir != curr_dir:
                curr_seg += 1
                curr_dir  = new_dir
        seg_id[i]  = curr_seg
        seg_dir[i] = curr_dir

    return seg_id, seg_dir


# ── Signal statistics ─────────────────────────────────────────────────────────

def calc_stats(signal, times_arr):
    """Return v_min, v_max, fringe_period_s from peak/trough detection."""
    peaks,   _ = find_peaks( signal, prominence=0.05)
    troughs, _ = find_peaks(-signal, prominence=0.05)

    pv, tv = signal[peaks], signal[troughs]
    print(f"  Found {len(pv)} peaks, {len(tv)} troughs")
    if not len(pv) or not len(tv):
        raise RuntimeError(
            "No peaks/troughs found.  Increase V_END to span >= 1 full fringe.")

    fp = float(np.mean(np.diff(times_arr[peaks]))) if len(peaks) >= 2 else None
    return {
        "v_min":           round(float(np.mean(tv)), 6),
        "v_max":           round(float(np.mean(pv)), 6),
        "fringe_period_s": round(fp, 6) if fp else None,
    }, peaks, troughs


# ── Phase-offset optimisation ─────────────────────────────────────────────────

def find_optimal_phase(in1n, in2n, fringe_period, dt):
    """
    Find the integer sample shift that minimises Var(V1' + V2').
    Search window is clamped to half the array length to prevent
    out-of-bounds broadcasting.
    """
    max_shift = min(int(round(fringe_period / dt)), len(in1n) // 2)
    best_shift, best_var = 0, np.inf

    for s in range(-max_shift, max_shift + 1):
        if s > 0:
            in2s = np.concatenate([in2n[s:], np.full(s, in2n[-1])])
        elif s < 0:
            in2s = np.concatenate([np.full(-s, in2n[0]), in2n[:s]])
        else:
            in2s = in2n
        var = np.var(in1n + in2s)
        if var < best_var:
            best_var, best_shift = var, s

    phase_rad = best_shift * dt / fringe_period * 2 * np.pi
    print(f"  Optimal shift: {best_shift} samples -> {phase_rad:.4f} rad"
          f"  (sum var: {best_var:.6f})")
    return round(phase_rad, 6), best_shift


def apply_shift(arr, shift):
    """Shift array by `shift` samples, padding with edge values."""
    if shift > 0:
        return np.concatenate([arr[shift:], np.full(shift, arr[-1])])
    elif shift < 0:
        return np.concatenate([np.full(-shift, arr[0]), arr[:shift]])
    return arr.copy()


# ── Phase unwrapping (per half-sweep) ────────────────────────────────────────

def unwrap_phase_per_sweep(v_s, ndi_s, smooth_frac=0.03):
    """
    Recover optical phase f_rad(V) from NDI = sin(f_rad) for one monotone
    half-sweep.  Returns f_rad aligned to 0 at the first sample.
    """
    ndi_clipped = np.clip(ndi_s, -1.0, 1.0)
    raw_asin    = np.arcsin(ndi_clipped)
    kernel      = max(3, int(len(ndi_s) * smooth_frac) | 1)
    sign_cos    = np.sign(medfilt(np.gradient(ndi_s), kernel_size=kernel))
    f_piece     = np.where(sign_cos >= 0, raw_asin, np.pi - raw_asin)
    f_rad       = np.unwrap(f_piece, discont=np.pi * 0.9)
    f_rad      -= f_rad[0]
    return f_rad


# ── Transfer-function polynomial helpers ──────────────────────────────────────

def eval_fp(a_coeffs, V):
    """f'(V) = sum a[k] * V^k"""
    V = np.asarray(V, dtype=float)
    return sum(a_coeffs[k] * V**k for k in range(len(a_coeffs)))


def eval_f(a_coeffs, V, v_ref=0.0):
    """f(V) = integral_{v_ref}^{V} f'(v) dv"""
    V   = np.asarray(V, dtype=float)
    out = np.zeros_like(V)
    for k, a in enumerate(a_coeffs):
        out += a * (V**(k + 1) - v_ref**(k + 1)) / (k + 1)
    return out


# ── Transfer-function estimation at quadrature points ────────────────────────

def estimate_transfer_function_per_crossing(voltages, ndi_arr, seg_id_arr, seg_dir_arr):
    """
    At each NDI=0 zero-crossing in each half-sweep, estimate f'(V_q) [nm/V]
    and tag it with the sweep direction (+1 up / -1 down).

    Returns per_qp list with combined and direction-split statistics,
    including hysteresis = tf_up_mean - tf_down_mean at each crossing voltage.
    """
    n_segs   = int(seg_id_arr.max()) + 1
    all_segs = []

    for sid in range(n_segs):
        mask     = seg_id_arr == sid
        vs, ns   = voltages[mask], ndi_arr[mask]
        this_dir = int(np.sign(np.mean(seg_dir_arr[mask])))
        order    = np.argsort(vs)
        vs, ns   = vs[order], ns[order]

        crossings = []
        for idx in np.where(np.diff(np.sign(ns)))[0]:
            lo = max(0, idx - TF_WINDOW_PTS)
            hi = min(len(vs), idx + TF_WINDOW_PTS + 1)
            if hi - lo < 3:
                continue
            slope_dNDI_dV = np.polyfit(vs[lo:hi], ns[lo:hi], 1)[0]
            fp_q          = abs(DISPLACEMENT_FACTOR) * abs(slope_dNDI_dV)
            sign_c        = int(np.sign(slope_dNDI_dV))
            v_cross       = float(np.interp(
                0.,
                [ns[idx], ns[min(idx + 1, len(ns) - 1)]],
                [vs[idx], vs[min(idx + 1, len(vs) - 1)]],
            ))
            crossings.append((v_cross, fp_q, sign_c, this_dir))
        all_segs.append(crossings)

    max_k = max((len(c) for c in all_segs), default=0)
    if not max_k:
        print("  WARNING: no zero crossings found")
        return []

    per_qp = []
    for k in range(max_k):
        up_v, up_tf = [], []
        dn_v, dn_tf = [], []
        slist, ps   = [], []

        for sc in all_segs:
            if k < len(sc):
                v_c, tf_c, sign_c, d = sc[k]
                slist.append(sign_c)
                ps.append([round(v_c, 6), round(tf_c, 4), d])
                if d >= 0:
                    up_v.append(v_c);  up_tf.append(tf_c)
                else:
                    dn_v.append(v_c);  dn_tf.append(tf_c)

        all_v  = up_v  + dn_v
        all_tf = up_tf + dn_tf
        if len(all_tf) < 2:
            continue

        hysteresis_nm_per_V = None
        if up_tf and dn_tf:
            hysteresis_nm_per_V = round(float(np.mean(up_tf) - np.mean(dn_tf)), 2)

        per_qp.append({
            "crossing_idx":          k,
            "v_mean":                round(float(np.mean(all_v)),  6),
            "v_std":                 round(float(np.std(all_v)),   6),
            "tf_mean_nm_per_V":      round(float(np.mean(all_tf)), 4),
            "tf_std_nm_per_V":       round(float(np.std(all_tf)),  4),
            "v_up_mean":             round(float(np.mean(up_v)),   6) if up_v  else None,
            "v_down_mean":           round(float(np.mean(dn_v)),   6) if dn_v  else None,
            "tf_up_mean_nm_per_V":   round(float(np.mean(up_tf)),  4) if up_tf else None,
            "tf_down_mean_nm_per_V": round(float(np.mean(dn_tf)),  4) if dn_tf else None,
            "tf_up_std_nm_per_V":    round(float(np.std(up_tf)),   4) if up_tf else None,
            "tf_down_std_nm_per_V":  round(float(np.std(dn_tf)),   4) if dn_tf else None,
            "hysteresis_nm_per_V":   hysteresis_nm_per_V,
            "slope_sign":            int(np.sign(np.mean(slist))),
            "n_half_sweeps":         len(all_tf),
            "per_sweep":             ps,  # [v_cross, tf, direction]
        })

    # Trim QPs too close to the sweep boundaries
    v_lo, v_hi = V_FIT_MARGIN, V_END - V_FIT_MARGIN
    per_qp_fit = [qp for qp in per_qp if v_lo <= qp["v_mean"] <= v_hi]
    n_trimmed  = len(per_qp) - len(per_qp_fit)
    if n_trimmed:
        print(f"  Trimmed {n_trimmed} boundary QPs "
              f"(V outside [{v_lo:.2f}, {v_hi:.2f}] V).  "
              f"{len(per_qp_fit)} QPs remain.")
    per_qp = per_qp_fit

    print(f"  {len(per_qp)} quadrature points (after boundary trim):")
    for qp in per_qp:
        hyst = (f"  hyst={qp['hysteresis_nm_per_V']:+.1f} nm/V"
                if qp["hysteresis_nm_per_V"] is not None else "")
        print(f"    QP{qp['crossing_idx']:>2}  "
              f"V={qp['v_mean']:.4f}+/-{qp['v_std']:.4f} V  "
              f"f'={qp['tf_mean_nm_per_V']:.0f}+/-{qp['tf_std_nm_per_V']:.0f} nm/V"
              f"{hyst}  slope={qp['slope_sign']:+d}  "
              f"(n={qp['n_half_sweeps']})")
    return per_qp


# ── Best QP selection ─────────────────────────────────────────────────────────

def select_best_qp(per_qp, fpp_qp):
    """
    Select the best quadrature point to lock onto.

    Hard filter: positive-slope QPs only (slope_sign == +1).
    Falls back to all QPs if none qualify.

    Score (lower = better):
      1. tf_std / tf_mean          — sweep-to-sweep repeatability
      2. |f''(V)| / mean(|f''|)   — local nonlinearity of the TF
      3. |hysteresis| / mean_tf   — hysteresis magnitude
    """
    overall_tf   = np.array([qp["tf_mean_nm_per_V"] for qp in per_qp])
    overall_mean = float(np.mean(overall_tf)) or 1.0
    fpp_arr      = np.abs(fpp_qp)
    fpp_mean     = float(np.mean(fpp_arr)) or 1.0

    candidates = [i for i, qp in enumerate(per_qp) if qp.get("slope_sign", 0) > 0]
    if not candidates:
        print("  WARNING: no positive-slope QPs — using all QPs")
        candidates = list(range(len(per_qp)))

    best_idx, best_score = candidates[0], np.inf
    rows = []
    for i in candidates:
        qp    = per_qp[i]
        cv    = qp["tf_std_nm_per_V"] / max(qp["tf_mean_nm_per_V"], 1.0)
        nl    = fpp_arr[i] / fpp_mean
        hyst  = (abs(qp["hysteresis_nm_per_V"]) / overall_mean
                 if qp["hysteresis_nm_per_V"] is not None else 0.0)
        score = cv + nl + hyst
        rows.append((i, qp["v_mean"], score, cv, nl, hyst))
        if score < best_score:
            best_score, best_idx = score, i

    print(f"\n  QP selection ({len(candidates)} positive-slope candidates):")
    print(f"  {'QP':>4}  {'V (V)':>7}  {'score':>7}  "
          f"{'repeat':>8}  {'nonlin':>8}  {'hyst':>8}")
    for i, v, sc, cv, nl, hyst in sorted(rows, key=lambda x: x[2]):
        mk = "  <-- best" if i == best_idx else ""
        print(f"  {per_qp[i]['crossing_idx']:>4}  {v:>7.4f}  {sc:>7.3f}  "
              f"{cv:>8.4f}  {nl:>8.4f}  {hyst:>8.4f}{mk}")
    return best_idx


# ── Combined polynomial fit ───────────────────────────────────────────────────

def fit_combined_polynomial(voltages_arr, ndi_arr, seg_id_arr, per_qp,
                             max_degree=TF_POLY_MAX_DEGREE,
                             weight_ndi=WEIGHT_NDI, weight_qp=WEIGHT_QP):
    """
    Fit polynomial f(V) [nm] combining:
      1. Dense NDI(V) data — phase-unwrap each half-sweep -> f(V_i) [nm]
      2. Sparse QP slope data — direct f'(V_q) measurements

    Polynomial has no constant term so f(0)=0 by construction:
        f(V)  = sum_{k=1}^{n} b_k * V^k
        f'(V) = sum_{k=1}^{n} k * b_k * V^{k-1}

    AIC selects best degree.
    """
    n_segs_total = int(seg_id_arr.max()) + 1
    conv         = WAVELENGTH_NM / (4 * np.pi)   # rad -> nm

    # Phase-unwrap each half-sweep
    v_all_ndi, f_all_ndi = [], []
    n_ok = 0
    for sid in range(n_segs_total):
        mask  = seg_id_arr == sid
        v_s   = voltages_arr[mask]
        ndi_s = ndi_arr[mask]
        order = np.argsort(v_s)
        v_s, ndi_s = v_s[order], ndi_s[order]
        if len(v_s) < 20:
            continue
        try:
            f_rad = unwrap_phase_per_sweep(v_s, ndi_s)
            v_all_ndi.append(v_s)
            f_all_ndi.append(conv * f_rad)
            n_ok += 1
        except Exception as e:
            print(f"  Segment {sid}: unwrapping failed ({e}), skipping")

    if not v_all_ndi:
        print("  WARNING: all segments failed to unwrap — QP-only fallback")
        return fit_qp_only_polynomial(per_qp, max_degree=max_degree)

    v_ndi = np.concatenate(v_all_ndi)
    f_ndi = np.concatenate(f_all_ndi)

    # Trim to fitting range
    v_lo, v_hi    = V_FIT_MARGIN, V_END - V_FIT_MARGIN
    fit_mask       = (v_ndi >= v_lo) & (v_ndi <= v_hi)
    v_ndi, f_ndi   = v_ndi[fit_mask], f_ndi[fit_mask]
    N_ndi          = len(v_ndi)
    print(f"  Unwrapped {n_ok}/{n_segs_total} half-sweeps -> {N_ndi} NDI pts "
          f"(trimmed to [{v_lo:.2f}, {v_hi:.2f}] V)")

    # QP slope data
    v_q    = np.array([qp["v_mean"]           for qp in per_qp])
    fp_q   = np.array([qp["tf_mean_nm_per_V"] for qp in per_qp])
    fp_std = np.maximum(
        [qp["tf_std_nm_per_V"] for qp in per_qp],
        np.array([qp["tf_mean_nm_per_V"] for qp in per_qp]) * 0.01,
    )
    N_qp = len(v_q)

    # Normalise scales
    f_scale  = float(np.std(f_ndi)) or 1.0
    fp_scale = float(np.std(fp_q))  or 1.0
    inv_std  = 1.0 / fp_std
    inv_std /= inv_std.mean()
    w_ndi_pp = np.sqrt(weight_ndi / N_ndi) / f_scale
    w_qp_pp  = np.sqrt(weight_qp  / N_qp)  / fp_scale * inv_std

    print(f"  Weights: NDI={weight_ndi}  QP={weight_qp}  "
          f"(f_scale={f_scale:.0f} nm  fp_scale={fp_scale:.0f} nm/V)")

    v_fine = np.linspace(0.0, max(v_ndi.max(), v_q.max()) * 1.05, 500)

    all_models = []
    for deg in range(1, max_degree + 1):
        A_ndi = np.column_stack([v_ndi**(k+1) for k in range(deg)]) * w_ndi_pp
        b_ndi = f_ndi * w_ndi_pp
        A_qp  = np.column_stack([(k+1)*v_q**k for k in range(deg)]) * w_qp_pp[:, None]
        b_qp  = fp_q * w_qp_pp

        A_stack = np.vstack([A_ndi, A_qp])
        b_stack = np.concatenate([b_ndi, b_qp])

        b_coeffs, _, _, _ = np.linalg.lstsq(A_stack, b_stack, rcond=None)
        a_coeffs = np.array([(k+1) * b_coeffs[k] for k in range(deg)])

        f_pred_ndi  = np.column_stack([v_ndi**(k+1)    for k in range(deg)]) @ b_coeffs
        fp_pred_qp  = np.column_stack([(k+1)*v_q**k    for k in range(deg)]) @ b_coeffs
        f_fine_arr  = np.column_stack([v_fine**(k+1)   for k in range(deg)]) @ b_coeffs
        fp_fine_arr = np.column_stack([(k+1)*v_fine**k for k in range(deg)]) @ b_coeffs

        ssr_ndi = float(np.sum((f_ndi - f_pred_ndi)**2))
        ss_ndi  = float(np.sum((f_ndi - f_ndi.mean())**2))
        r2_ndi  = round(1 - ssr_ndi / ss_ndi, 6) if ss_ndi > 0 else None

        ssr_qp  = float(np.sum((fp_q - fp_pred_qp)**2))
        ss_qp   = float(np.sum((fp_q - fp_q.mean())**2))
        r2_qp   = round(1 - ssr_qp / ss_qp, 5) if ss_qp > 0 else None
        rms_qp  = float(np.sqrt(ssr_qp / N_qp))

        loss = float(np.sum((b_stack - A_stack @ b_coeffs)**2))
        aic  = (N_ndi + N_qp) * np.log(max(loss / (N_ndi + N_qp), 1e-30)) + 2 * deg

        fpp_qp = (
            [float(sum((k+1)*k * b_coeffs[k] * v**(k-1) for k in range(1, deg)))
             for v in v_q]
            if deg >= 2 else [0.0] * N_qp
        )

        all_models.append({
            "degree":          deg,
            "a_coeffs":        a_coeffs.tolist(),
            "aic":             round(aic, 2),
            "r2_ndi":          r2_ndi,
            "r2_qp":           r2_qp,
            "rms_qp_nm_per_V": round(rms_qp, 2),
            "weight_ndi":      weight_ndi,
            "weight_qp":       weight_qp,
            "fp_pred_qp":      [round(float(v), 2) for v in fp_pred_qp],
            "fp_residual_qp":  [round(float(v), 2) for v in fp_q - fp_pred_qp],
            "fpp_qp":          [round(v, 4)         for v in fpp_qp],
            "_v_fine":   v_fine,
            "_fp_fine":  fp_fine_arr,
            "_f_fine":   f_fine_arr,
            "_v_ndi":    v_ndi,
            "_f_ndi":    f_ndi,
            "_v_q":      v_q,
            "_fp_q":     fp_q,
        })

    if not all_models:
        return None, []

    best = min(all_models, key=lambda m: m["aic"])

    print(f"\n  Combined fit results:")
    print(f"  {'deg':>3}  {'AIC':>12}  {'R2_ndi':>10}  {'R2_qp':>8}  {'RMS_qp':>10}")
    for m in all_models:
        mk = "  <-- best" if m["degree"] == best["degree"] else ""
        print(f"  {m['degree']:>3}  {m['aic']:>12.1f}  "
              f"{m['r2_ndi'] or 0:>10.6f}  "
              f"{m['r2_qp']  or 0:>8.4f}  "
              f"{m['rms_qp_nm_per_V']:>10.1f}{mk}")

    a     = np.array(best["a_coeffs"])
    terms = "  +  ".join(
        f"{c:.3f}*V^{k}" if k else f"{c:.3f}" for k, c in enumerate(a))
    print(f"\n  Best f'(V) = {terms}  [nm/V]")

    best_qp_idx = select_best_qp(per_qp, np.array(best["fpp_qp"]))
    best["recommended_qp_crossing_idx"] = per_qp[best_qp_idx]["crossing_idx"]
    best["recommended_qp_voltage"]      = per_qp[best_qp_idx]["v_mean"]
    best["recommended_qp_slope_sign"]   = per_qp[best_qp_idx].get("slope_sign", +1)
    return best, all_models


def fit_qp_only_polynomial(per_qp, max_degree=TF_POLY_MAX_DEGREE):
    """Fallback: fit f'(V) polynomial to QP slopes only."""
    if len(per_qp) < 3:
        print("  Too few QPs for polynomial fit.")
        return None, []

    v_q    = np.array([qp["v_mean"]           for qp in per_qp])
    fp_q   = np.array([qp["tf_mean_nm_per_V"] for qp in per_qp])
    fp_std = np.maximum([qp["tf_std_nm_per_V"] for qp in per_qp], fp_q * 0.01)
    weights  = 1.0 / fp_std**2
    weights /= weights.sum()

    v_fine     = np.linspace(0, v_q.max() * 1.05, 500)
    all_models = []

    for deg in range(0, max_degree + 1):
        V_mat = np.column_stack([v_q**k for k in range(deg + 1)])
        W     = np.diag(weights)
        try:
            a = np.linalg.solve(V_mat.T @ W @ V_mat, V_mat.T @ (weights * fp_q))
        except np.linalg.LinAlgError:
            continue

        fp_pred = eval_fp(a, v_q)
        ssr     = float(np.sum((fp_q - fp_pred)**2))
        ss_tot  = float(np.sum((fp_q - fp_q.mean())**2))
        n, k_p  = len(v_q), deg + 1
        aic     = n * np.log(max(ssr / n, 1e-30)) + 2 * k_p
        r2      = 1 - ssr / ss_tot if ss_tot > 0 else None

        fpp_qp = (
            [float(eval_fp(np.array([k*a[k] for k in range(1, deg+1)]), v))
             for v in v_q]
            if deg >= 1 else [0.0] * len(v_q)
        )

        all_models.append({
            "degree":          deg,
            "a_coeffs":        a.tolist(),
            "aic":             round(aic, 2),
            "r2_ndi":          None,
            "r2_qp":           round(r2, 5) if r2 is not None else None,
            "rms_qp_nm_per_V": round(float(np.sqrt(ssr / n)), 2),
            "weight_ndi":      0.0,
            "weight_qp":       1.0,
            "fp_pred_qp":      [round(float(v), 2) for v in fp_pred],
            "fp_residual_qp":  [round(float(v), 2) for v in fp_q - fp_pred],
            "fpp_qp":          [round(v, 4)         for v in fpp_qp],
            "_v_fine":  v_fine,  "_fp_fine": eval_fp(a, v_fine),
            "_f_fine":  eval_f(a, v_fine),
            "_v_ndi":   v_q,     "_f_ndi":   fp_q,
            "_v_q":     v_q,     "_fp_q":    fp_q,
        })

    if not all_models:
        return None, []

    best        = min(all_models, key=lambda m: m["aic"])
    best_qp_idx = select_best_qp(per_qp, np.array(best["fpp_qp"]))
    best["recommended_qp_crossing_idx"] = per_qp[best_qp_idx]["crossing_idx"]
    best["recommended_qp_voltage"]      = per_qp[best_qp_idx]["v_mean"]
    best["recommended_qp_slope_sign"]   = per_qp[best_qp_idx].get("slope_sign", +1)
    return best, all_models


# ════════════════════════════════════════════════════════════════════════════════
# Hardware — triangle-wave sweep
# ════════════════════════════════════════════════════════════════════════════════

p   = Pyrpl(config='', hostname=HOSTNAME, gui=False)
s   = p.rp.scope
asg = p.rp.asg0

asg.output_direct = 'out1'
asg.waveform      = 'dc'
asg.amplitude     = 0.0
asg.offset        = 0.0
s.input1          = 'in1'
s.input2          = 'in2'
p.rp.pwm0.input   = 'off'
p.rp.pwm1.input   = 'off'

# Triangle wave: up ramp then down ramp, repeated
up_ramp   = np.linspace(V_START, V_END,   int(SWEEP_DURATION / SAMPLE_INTERVAL))
down_ramp = np.linspace(V_END,   V_START, int(SWEEP_DURATION / SAMPLE_INTERVAL))
triangle  = np.concatenate([up_ramp, down_ramp])
cycle_duration = 2 * SWEEP_DURATION

times, voltages, in1_data, in2_data = [], [], [], []
cycle_end_times = []

print(f"Sample rate : {1/SAMPLE_INTERVAL:.0f} Hz")
print(f"Triangle    : {V_START} -> {V_END} -> {V_START} V  "
      f"({SWEEP_DURATION}s up + {SWEEP_DURATION}s down = {cycle_duration}s/cycle)")
print(f"Total       : {TOTAL_DURATION}s  "
      f"(~{TOTAL_DURATION/cycle_duration:.1f} full cycles)")
set_dc(asg, V_START)
print("Starting triangle sweeps...")

v_current  = V_START
t_measured = 0.0
cycle_num  = 0

try:
    while t_measured < TOTAL_DURATION:
        cycle_num += 1
        print(f"Cycle {cycle_num}  (t={t_measured:.1f}s)")
        t_wall = time.time()
        t_perf = time.perf_counter()   # high-resolution reference for this cycle

        for i, v in enumerate(triangle):
            # Busy-wait until it is time for this sample.
            # perf_counter has ~100 ns resolution on Windows - no sleep granularity issue.
            t_target = t_perf + i * SAMPLE_INTERVAL
            while time.perf_counter() < t_target:
                pass

            t_now     = t_measured + (time.perf_counter() - t_perf)
            v_current = set_dc(asg, v)
            times.append(t_now)
            voltages.append(v_current)
            in1_data.append(s.voltage_in1)
            in2_data.append(s.voltage_in2)

        elapsed = time.time() - t_wall
        cycle_end_times.append(t_measured + elapsed)
        t_measured += elapsed

finally:
    print("Ramping down to 0 V...")
    linear_ramp(asg, v_current, 0.0, 1.0)
    asg.output_direct = 'off'
    print("Output off.")


# ════════════════════════════════════════════════════════════════════════════════
# Post-processing
# ════════════════════════════════════════════════════════════════════════════════

fs           = 1.0 / SAMPLE_INTERVAL
in1_f        = lowpass(in1_data, LOWPASS_CUTOFF, fs)
in2_f        = lowpass(in2_data, LOWPASS_CUTOFF, fs)
times_arr    = np.array(times)
voltages_arr = np.array(voltages)

# ── Save raw data immediately (survives a later crash) ────────────────────────
fig_r, ax_r = plt.subplots(figsize=(13, 5))
ax_r.plot(times_arr, voltages_arr, color='green',   lw=0.6, label='OUT1 (drive)')
ax_r.plot(times_arr, in1_f,        color='steelblue', lw=0.5, label='IN1')
ax_r.plot(times_arr, in2_f,        color='darkred',   lw=0.5, label='IN2')
ax_r.set_xlabel("Time (s)");  ax_r.set_ylabel("V")
ax_r.set_title("Raw sweep — all cycles, no processing")
ax_r.legend(fontsize=9);  ax_r.grid(True, alpha=0.3)
fig_r.tight_layout()
fig_r.savefig(os.path.join(OUTPUT_DIR, 'raw_sweep_unprocessed.png'), dpi=150)
plt.close(fig_r)
print("Saved raw sweep plot")

with open(os.path.join(OUTPUT_DIR, 'raw_data.json'), 'w') as fh:
    json.dump({
        "timestamp":         RUN_TIMESTAMP,
        "cycle_end_times_s": cycle_end_times,
        "times_s":           times_arr.tolist(),
        "voltages_V":        voltages_arr.tolist(),
        "in1_raw_V":         [float(v) for v in in1_data],
        "in2_raw_V":         [float(v) for v in in2_data],
        "in1_filtered_V":    in1_f.tolist(),
        "in2_filtered_V":    in2_f.tolist(),
    }, fh, indent=2)
print("Saved raw data")

# ── Drop the first half-sweep (piezo settling) ────────────────────────────────
seg_id_all, seg_dir_all = detect_sweep_segments(voltages_arr)
first_seg_end = np.where(seg_id_all > 0)[0]
if len(first_seg_end):
    drop_at      = first_seg_end[0]
    keep         = np.arange(len(times_arr)) >= drop_at
    times_arr    = times_arr[keep]
    voltages_arr = voltages_arr[keep]
    in1_f        = in1_f[keep]
    in2_f        = in2_f[keep]
    seg_id_all   = seg_id_all[keep]
    seg_dir_all  = seg_dir_all[keep]
    seg_id_all  -= seg_id_all.min()   # re-index from 0
    print(f"Dropped first half-sweep.  {keep.sum()} samples remain, "
          f"{seg_id_all.max()+1} half-sweeps.")
else:
    print("Could not identify first half-sweep end — keeping all data.")

# ── Channel statistics ────────────────────────────────────────────────────────
print("IN1 stats:")
s1, pk1, tr1 = calc_stats(in1_f, times_arr)
print("IN2 stats:")
s2, pk2, tr2 = calc_stats(in2_f, times_arr)

a1, b1   = make_normaliser(s1['v_min'], s1['v_max'])
a2, b2   = make_normaliser(s2['v_min'], s2['v_max'])
in1_norm = normalise(in1_f, a1, b1)
in2_norm = normalise(in2_f, a2, b2)
in2_norm_unshifted = in2_norm.copy()

# ── Phase offset ──────────────────────────────────────────────────────────────
fringe_period = s1['fringe_period_s'] or s2['fringe_period_s']
if fringe_period:
    print("Finding phase offset...")
    phase_rad, best_shift = find_optimal_phase(
        in1_norm, in2_norm, fringe_period, SAMPLE_INTERVAL)
    in2_norm = apply_shift(in2_norm, best_shift)
    print(f"  Applied {best_shift} sample shift to IN2.")
else:
    phase_rad, best_shift = None, 0
    print("  WARNING: could not determine fringe period — skipping phase correction.")

# ── NDI ───────────────────────────────────────────────────────────────────────
NDI     = ndi_signal(in1_norm, in2_norm)
X_tilde = x_tilde(NDI)

# Re-detect segments on the trimmed array (seg_id_all is already trimmed,
# but recompute cleanly so seg_id and seg_dir are perfectly aligned)
seg_id, seg_dir = detect_sweep_segments(voltages_arr)

# ── Transfer function at each quadrature point ────────────────────────────────
print("\nEstimating f'(V) at each quadrature point...")
per_qp = estimate_transfer_function_per_crossing(
    voltages_arr, NDI, seg_id, seg_dir)

# ── Polynomial fit ────────────────────────────────────────────────────────────
print("\nFitting polynomial model (combined NDI + QP slope data)...")
best_model, all_models = fit_combined_polynomial(
    voltages_arr, NDI, seg_id, per_qp)

# ── Fit A and phi: NDI = A * sin(alpha * f(V) + phi) ─────────────────────────
A_fit = 1.0;  phi_fit = 0.0;  ndi_model_r2 = None
if best_model is not None:
    a_coeffs  = np.array(best_model["a_coeffs"])
    f_at_data = eval_f(a_coeffs, voltages_arr)
    phase_arg = ALPHA * f_at_data
    M         = np.column_stack([np.sin(phase_arg), np.cos(phase_arg)])
    (u, w), *_ = np.linalg.lstsq(M, NDI, rcond=None)
    A_fit     = float(np.sqrt(u**2 + w**2))
    phi_fit   = float(np.arctan2(w, u))
    ndi_pred  = A_fit * np.sin(phase_arg + phi_fit)
    ndi_ssr   = float(np.sum((NDI - ndi_pred)**2))
    ndi_ss    = float(np.sum((NDI - float(np.mean(NDI)))**2))
    ndi_model_r2 = round(1 - ndi_ssr / ndi_ss, 6) if ndi_ss > 0 else None
    best_model["amplitude"]    = round(A_fit,    5)
    best_model["phi_rad"]      = round(phi_fit,  6)
    best_model["ndi_model_r2"] = ndi_model_r2
    print(f"\n  NDI model: A={A_fit:.4f}  phi={phi_fit:.4f} rad  R2={ndi_model_r2:.5f}")
    print(f"  NDI = {A_fit:.4f} * sin(4*pi/lambda * f(V) + {phi_fit:.4f})")

# ── Hysteresis summary ────────────────────────────────────────────────────────
hyst_values = [qp["hysteresis_nm_per_V"] for qp in per_qp
               if qp["hysteresis_nm_per_V"] is not None]
mean_hyst   = round(float(np.mean(hyst_values)), 2) if hyst_values else None
print(f"\n  Hysteresis (up - down) [nm/V]:  mean={mean_hyst}  per QP={hyst_values}")

# ── Calibration JSON ──────────────────────────────────────────────────────────
calibration = {
    "timestamp": datetime.now().isoformat(timespec='seconds'),
    "settings": {
        "sample_rate_hz":    int(1 / SAMPLE_INTERVAL),
        "lowpass_cutoff_hz": LOWPASS_CUTOFF,
        "total_duration_s":  TOTAL_DURATION,
        "sweep_duration_s":  SWEEP_DURATION,
        "v_start":           V_START,
        "v_end":             V_END,
        "waveform":          "triangle",
    },
    "in1": s1,
    "in2": s2,
    "phase_offset_rad":       phase_rad,
    "phase_offset_samples":   best_shift,
    "wavelength_nm":          WAVELENGTH_NM,
    "alpha_per_nm":           round(ALPHA, 8),
    "displacement_factor_nm": round(DISPLACEMENT_FACTOR, 6),
    "hysteresis": {
        "mean_nm_per_V": mean_hyst,
        "per_qp":        hyst_values,
        "note":          "up_mean - down_mean at each QP;  positive = higher gain on upward sweep",
    },
    "per_quadrature_point": per_qp,
    "piezo_model": ({
        "transfer_function_polynomial": {
            "note":            "f'(V) [nm/V] = sum a[k]*V^k",
            "degree":          best_model["degree"],
            "a_coeffs":        best_model["a_coeffs"],
            "aic":             best_model["aic"],
            "r2_ndi":          best_model["r2_ndi"],
            "r2_qp":           best_model["r2_qp"],
            "rms_qp_nm_per_V": best_model["rms_qp_nm_per_V"],
            "weight_ndi":      best_model["weight_ndi"],
            "weight_qp":       best_model["weight_qp"],
            "fp_pred_qp":      best_model["fp_pred_qp"],
            "fp_residual_qp":  best_model["fp_residual_qp"],
        },
        "displacement_polynomial": {
            "note":     "f(V) [nm] = sum a[k]*V^(k+1)/(k+1)  with f(0)=0",
            "a_coeffs": best_model["a_coeffs"],
        },
        "ndi_model": {
            "expression": "NDI = amplitude * sin(alpha_per_nm * f(V) + phi_rad)",
            "amplitude":  best_model["amplitude"],
            "phi_rad":    best_model["phi_rad"],
            "ndi_r2":     best_model["ndi_model_r2"],
        },
        "recommended_qp_crossing_idx": best_model["recommended_qp_crossing_idx"],
        "recommended_qp_voltage":      best_model["recommended_qp_voltage"],
        "recommended_qp_slope_sign":   best_model.get("recommended_qp_slope_sign", +1),
    } if best_model else None),
    "raw_data": {
        "note":           "First half-sweep excluded.  in2_normalised has phase shift applied.",
        "times_s":        [round(float(v), 6) for v in times_arr],
        "voltages_V":     [round(float(v), 6) for v in voltages_arr],
        "in1_filtered_V": [round(float(v), 6) for v in in1_f],
        "in2_filtered_V": [round(float(v), 6) for v in in2_f],
        "in1_normalised": [round(float(v), 6) for v in in1_norm],
        "in2_normalised": [round(float(v), 6) for v in in2_norm],
        "ndi":            [round(float(v), 6) for v in NDI],
        "x_tilde_nm":     [round(float(v), 6) for v in X_tilde],
        "seg_id":         seg_id.tolist(),
        "seg_dir":        seg_dir.tolist(),
    },
}

cal_path = os.path.join(OUTPUT_DIR, 'calibration.json')
for path in [cal_path, 'calibration.json']:
    with open(path, 'w') as fh:
        json.dump(calibration, fh, indent=4)
print(f"\nCalibration saved -> {cal_path}  (and ./calibration.json)")
summary = {k: v for k, v in calibration.items() if k != 'raw_data'}
print(json.dumps(summary, indent=4))
logging.root.handlers.clear()


# ════════════════════════════════════════════════════════════════════════════════
# Plots
# ════════════════════════════════════════════════════════════════════════════════

UP_COL   = 'steelblue'
DOWN_COL = 'tomato'

up_mask   = seg_dir == +1
down_mask = seg_dir == -1

# ── Fig 1: raw signals vs time ────────────────────────────────────────────────
fig1, ax = plt.subplots(figsize=(13, 5))
ax.plot(times_arr, voltages_arr, color='green',   lw=0.6, label='OUT1 (drive)')
ax.plot(times_arr, in1_f,        color=UP_COL,   lw=0.5, label='IN1')
ax.plot(times_arr, in2_f,        color=DOWN_COL, lw=0.5, label='IN2')
for sig, col, pk, tr in [(in1_f, UP_COL, pk1, tr1), (in2_f, DOWN_COL, pk2, tr2)]:
    ax.plot(times_arr[pk], sig[pk], 'v', color=col, ms=3)
    ax.plot(times_arr[tr], sig[tr], '^', color=col, ms=3)
ax.set_xlabel("Time (s)");  ax.set_ylabel("Voltage (V)")
ax.set_title("Raw calibration data — triangle wave (first half-sweep excluded)")
ax.legend(fontsize=9);  ax.grid(True, alpha=0.3);  fig1.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'calibration_raw.png'), dpi=150)
print("Saved calibration_raw.png")

# ── Fig 2: phase-shift diagnostic ────────────────────────────────────────────
fig2, ax2s = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, sig, title, col in [
    (ax2s[0], in1_norm + in2_norm_unshifted, "BEFORE phase shift", 'gray'),
    (ax2s[1], in1_norm + in2_norm,
     f"AFTER phase shift ({best_shift} samples)", UP_COL),
]:
    ax.plot(times_arr, sig, color=col, lw=0.5)
    ax.axhline(np.mean(sig), color='red', ls='--', lw=0.8,
               label=f'mean={np.mean(sig):.3f}  std={np.std(sig):.3f}')
    ax.set_ylabel("V1' + V2'");  ax.set_title(title)
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)
ax2s[1].set_xlabel("Time (s)")
fig2.suptitle("Phase shift calibration: flatter sum = better quadrature correction")
fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'calibration_phase_shift.png'), dpi=150)
print("Saved calibration_phase_shift.png")

# ── Fig 3: NDI vs voltage, up/down coloured ──────────────────────────────────
fig3, ax3s = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

for mask, col, lbl in [(up_mask, UP_COL, "up"), (down_mask, DOWN_COL, "down")]:
    sidx = np.argsort(voltages_arr[mask])
    ax3s[0].plot(voltages_arr[mask][sidx], in1_norm[mask][sidx],
                 '.', color=col, ms=2, alpha=0.3, label=f"V1' {lbl}")
ax3s[0].axhline(0.5, color='gray', ls='--', lw=0.6)
ax3s[0].set_ylabel("Normalised intensity")
ax3s[0].legend(fontsize=8, ncol=2);  ax3s[0].grid(True, alpha=0.3)

for mask, col, lbl in [(up_mask, UP_COL, "up"), (down_mask, DOWN_COL, "down")]:
    sidx = np.argsort(voltages_arr[mask])
    ax3s[1].plot(voltages_arr[mask][sidx], NDI[mask][sidx],
                 '.', color=col, ms=2, alpha=0.2, label=lbl)
ax3s[1].axhline(0, color='gray', ls='--', lw=0.6)
for qp in per_qp:
    ax3s[1].axvline(qp["v_mean"], color='orange', alpha=0.5, lw=0.8)
ax3s[1].set_xlabel("Drive voltage (V)")
ax3s[1].set_ylabel("NDI")
ax3s[1].set_xlim(V_START, V_END)
ax3s[1].set_title("NDI vs voltage  "
                   "(orange = quadrature points | blue = up | red = down)")
ax3s[1].legend(fontsize=8);  ax3s[1].grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'calibration_ndi.png'), dpi=150)
print("Saved calibration_ndi.png")

# ── Fig 4: transfer function, residuals, hysteresis ──────────────────────────
if best_model is not None:
    fig4, ax4s = plt.subplots(3, 1, figsize=(13, 11),
                               gridspec_kw={'height_ratios': [3, 1, 1]})

    # All polynomial degrees
    for m in all_models:
        is_best = m["degree"] == best_model["degree"]
        ax4s[0].plot(m["_v_fine"], m["_fp_fine"],
                     lw=2.0 if is_best else 0.8,
                     ls='-'  if is_best else '--',
                     alpha=1.0 if is_best else 0.4,
                     label=(f"deg {m['degree']}  AIC={m['aic']:.0f}  "
                            f"R2_ndi={m.get('r2_ndi') or 0:.4f}  "
                            f"R2_qp={m.get('r2_qp') or 0:.4f}"))

    # Per-sweep scatter coloured by direction
    for qp in per_qp:
        for v_c, tf_c, d in qp["per_sweep"]:
            ax4s[0].scatter(v_c, tf_c,
                            color=UP_COL if d >= 0 else DOWN_COL,
                            s=12, alpha=0.4, zorder=2)

    # Direction means with error bars
    for qp in per_qp:
        if qp["v_up_mean"] is not None:
            ax4s[0].errorbar(qp["v_up_mean"], qp["tf_up_mean_nm_per_V"],
                             yerr=qp["tf_up_std_nm_per_V"],
                             fmt='^', color=UP_COL, ms=7, capsize=3, zorder=4)
        if qp["v_down_mean"] is not None:
            ax4s[0].errorbar(qp["v_down_mean"], qp["tf_down_mean_nm_per_V"],
                             yerr=qp["tf_down_std_nm_per_V"],
                             fmt='v', color=DOWN_COL, ms=7, capsize=3, zorder=4)

    # Combined mean
    v_q   = [qp["v_mean"]           for qp in per_qp]
    fp_mn = [qp["tf_mean_nm_per_V"] for qp in per_qp]
    fp_sd = [qp["tf_std_nm_per_V"]  for qp in per_qp]
    ax4s[0].errorbar(v_q, fp_mn, yerr=fp_sd, fmt='o', color='black',
                     capsize=4, lw=1.5, ms=5, zorder=3,
                     label="combined mean +/- std  (^ = up  v = down)")
    rec_v = best_model["recommended_qp_voltage"]
    ax4s[0].axvline(rec_v, color='limegreen', ls=':', lw=2.0,
                    label=f"Recommended QP  V={rec_v:.3f} V")
    ax4s[0].set_ylabel("f'(V)  [nm/V]")
    ax4s[0].set_title(
        f"Transfer function f'(V) — best degree {best_model['degree']}  "
        f"R2_ndi={best_model['r2_ndi'] or 'n/a'}  "
        f"R2_qp={best_model['r2_qp'] or 'n/a'}")
    ax4s[0].legend(fontsize=7);  ax4s[0].grid(True, alpha=0.3)
    ax4s[0].set_xlim(0, voltages_arr.max() * 1.05)

    # Residuals
    fp_res = best_model["fp_residual_qp"]
    ax4s[1].bar(v_q, fp_res, width=0.012,
                color=['tomato' if r < 0 else 'steelblue' for r in fp_res])
    ax4s[1].axhline(0, color='black', lw=0.8)
    ax4s[1].set_ylabel("Residual (nm/V)")
    ax4s[1].set_title("Fit residual: measured f'(V_q) - model f'(V_q)")
    ax4s[1].grid(True, alpha=0.3)
    ax4s[1].set_xlim(0, voltages_arr.max() * 1.05)

    # Hysteresis per QP
    hyst_bars = [qp["hysteresis_nm_per_V"] or 0 for qp in per_qp]
    ax4s[2].bar(v_q, hyst_bars, width=0.012,
                color=['tomato' if h < 0 else 'steelblue' for h in hyst_bars])
    ax4s[2].axhline(0, color='black', lw=0.8)
    if mean_hyst is not None:
        ax4s[2].axhline(mean_hyst, color='purple', ls='--', lw=1.0,
                        label=f"mean = {mean_hyst:.1f} nm/V")
        ax4s[2].legend(fontsize=8)
    ax4s[2].set_xlabel("Quadrature point voltage (V)")
    ax4s[2].set_ylabel("Hysteresis (nm/V)")
    ax4s[2].set_title("Hysteresis = f'_up - f'_down at each QP")
    ax4s[2].grid(True, alpha=0.3)
    ax4s[2].set_xlim(0, voltages_arr.max() * 1.05)

    fig4.tight_layout()
    fig4.savefig(os.path.join(OUTPUT_DIR, 'calibration_transfer_function.png'), dpi=150)
    print("Saved calibration_transfer_function.png")

# ── Fig 5: NDI model + f(V) displacement ─────────────────────────────────────
if best_model is not None:
    v_f   = best_model["_v_fine"]
    f_f   = best_model["_f_fine"]
    ndi_m = A_fit * np.sin(ALPHA * f_f + phi_fit)

    fig5, ax5s = plt.subplots(2, 1, figsize=(13, 9), sharex=True)

    for mask, col, lbl in [(up_mask, UP_COL, "up"), (down_mask, DOWN_COL, "down")]:
        sidx = np.argsort(voltages_arr[mask])
        ax5s[0].plot(voltages_arr[mask][sidx], NDI[mask][sidx],
                     '.', color=col, ms=2, alpha=0.15, label=lbl)
    ax5s[0].plot(v_f, ndi_m, color='darkorange', lw=2.0,
                 label=(f"A*sin(4pi/lambda*f(V)+phi)  "
                        f"A={A_fit:.3f}  phi={phi_fit:.4f} rad  R2={ndi_model_r2:.4f}"))
    ax5s[0].axhline(0, color='gray', ls='--', lw=0.6)
    ax5s[0].set_ylabel("NDI")
    ax5s[0].set_title("NDI model vs data")
    ax5s[0].legend(fontsize=8);  ax5s[0].grid(True, alpha=0.3)

    ax5s[1].plot(v_f, f_f, color='darkred', lw=2.0, label='f(V) [nm]')
    ax5s[1].set_xlabel("Drive voltage (V)")
    ax5s[1].set_ylabel("Displacement f(V)  (nm)")
    ax5s[1].set_title("Piezo displacement f(V) = integral f'(v) dv  (f(0)=0)")
    ax5s[1].legend(fontsize=8);  ax5s[1].grid(True, alpha=0.3)
    ax5s[1].set_xlim(V_START, voltages_arr.max() * 1.02)

    fig5.suptitle(
        f"Piezo model — f'(V) deg {best_model['degree']} polynomial  |  "
        f"NDI = {A_fit:.3f}*sin(4pi/lambda*f(V) + {phi_fit:.4f})",
        fontsize=10)
    fig5.tight_layout()
    fig5.savefig(os.path.join(OUTPUT_DIR, 'calibration_phase_model.png'), dpi=150)
    print("Saved calibration_phase_model.png")

plt.show()