from pyrpl import Pyrpl
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
import csv
import json
import os
import sys
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

HOSTNAME       = "rp-f0efe0.local"
CYCLE_DURATION = 4       # seconds per triangle cycle
V_START        = 0.0
V_END          = 1.0
SCOPE_DURATION = 10       # seconds of scope recording
SCOPE_TIMEOUT  = 15      # seconds before giving up
FINE_WINDOW    = 5.0     # seconds shown in the raw plot
WAVELENGTH     = 1553.5  # laser wavelength [nm]
SPLINE_DEGREE  = 3       # cubic spline (standard choice)
SPLINE_KNOTS   = 8       # number of interior knots for f(V)
V_CENTER       = 0.5     # center voltage for the region of interest
V_HALF_WIDTH   = 0.3    # only fit/use data within [V_CENTER-W, V_CENTER+W]
PIEZO_RATED_V       = 75.0      # datasheet full drive range [V]
PIEZO_RATED_RANGE_NM = 25_000.0 # datasheet full displacement range [nm] (25 um)
PIEZO_RATED_NM_PER_V = PIEZO_RATED_RANGE_NM / PIEZO_RATED_V  # ~333.3 nm/V

# ── Output directory ──────────────────────────────────────────────────────────

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR    = os.path.join('calibrations', RUN_TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)


class Tee:
    """Mirrors everything written to it into multiple file-like streams."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


sys.__stdout__.reconfigure(encoding='utf-8')
_log_path = os.path.join(OUTPUT_DIR, 'calibration_output.txt')
_log_file = open(_log_path, 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, _log_file)

print(f"Output directory: {OUTPUT_DIR}")
print(f"Logging all output to: {_log_path}")

# ── Hardware ──────────────────────────────────────────────────────────────────

p   = Pyrpl(config='', hostname=HOSTNAME, gui=False)
r   = p.rp
s   = r.scope
asg = r.asg1

asg.output_direct = 'out1'
asg.setup(
    waveform='ramp',
    frequency=1.0 / CYCLE_DURATION,
    amplitude=(V_END - V_START) / 2,
    offset=(V_END + V_START) / 2,
    trigger_source='immediately',
)

s.setup(
    input1='in1',
    input2='in2',
    average=True,
    duration=SCOPE_DURATION,
    trigger_source='asg1',
    trigger_delay=0,
)

ch1, ch2 = s.single(timeout=SCOPE_TIMEOUT)
t = s.times

# ── ASG reconstruction ────────────────────────────────────────────────────────

def reconstruct_asg(times, frequency, amplitude, offset, n_points=16384):
    """
    Reconstruct the ASG ramp (triangle) waveform from pyrpl's waveform table.
    pyrpl's ramp: linspace(-1, 3) with second half negated → triangle.
    Scaled by amplitude and shifted by offset to produce volts.
    """
    y = np.linspace(-1.0, 3.0, n_points, endpoint=False)
    y[n_points // 2:] = -1 * y[:n_points // 2]
    phase   = (times * frequency) % 1.0
    indices = (phase * n_points).astype(int) % n_points
    return offset + amplitude * y[indices]

actual_freq  = asg.frequency
amp          = (V_END - V_START) / 2
offset_asg   = (V_END + V_START) / 2
asg_waveform = reconstruct_asg(t, actual_freq, amp, offset_asg)

print(f"Requested freq : {1.0/CYCLE_DURATION:.6f} Hz")
print(f"Actual freq    : {actual_freq:.6f} Hz")
print(f"Samples        : {len(t)}")
print(f"Duration       : {t[-1]:.3f} s")

# ── Normalise ─────────────────────────────────────────────────────────────────

ch1_norm = (ch1 - ch1.min()) / (ch1.max() - ch1.min())
ch2_norm = (ch2 - ch2.min()) / (ch2.max() - ch2.min())

# ── Split into up / down by ASG slope ────────────────────────────────────────

asg_diff  = np.diff(asg_waveform, append=asg_waveform[-1])
up_mask   = asg_diff >= 0
down_mask = asg_diff <  0

t_up,   t_dn   = t[up_mask],            t[down_mask]
ch1_up, ch1_dn = ch1_norm[up_mask],     ch1_norm[down_mask]
ch2_up, ch2_dn = ch2_norm[up_mask],     ch2_norm[down_mask]
asg_up, asg_dn = asg_waveform[up_mask], asg_waveform[down_mask]

# ── Phase alignment — minimise Var(NTI) per direction ────────────────────────

def align_phase(ch1_seg, ch2_seg, label=''):
    """
    Integer sample shift that minimises Var(ch1 + ch2_shifted).
    Minimum variance = flattest NTI = best quadrature alignment.
    """
    max_shift = len(ch1_seg) // 2
    best_shift, best_var = 0, np.inf
    for s in range(-max_shift, max_shift + 1):
        if s > 0:
            ch2s = np.concatenate([ch2_seg[s:], np.full(s, ch2_seg[-1])])
        elif s < 0:
            ch2s = np.concatenate([np.full(-s, ch2_seg[0]), ch2_seg[:s]])
        else:
            ch2s = ch2_seg
        var = np.var(ch1_seg + ch2s)
        if var < best_var:
            best_var, best_shift = var, s
    if best_shift > 0:
        out = np.concatenate([ch2_seg[best_shift:], np.full(best_shift, ch2_seg[-1])])
    elif best_shift < 0:
        out = np.concatenate([np.full(-best_shift, ch2_seg[0]), ch2_seg[:best_shift]])
    else:
        out = ch2_seg.copy()
    print(f"  [{label}] shift={best_shift} samples  NTI var={best_var:.6f}")
    return out, best_shift

print("Phase alignment:")
ch2_up_aligned, shift_up = align_phase(ch1_up, ch2_up, label='up')
ch2_dn_aligned, shift_dn = align_phase(ch1_dn, ch2_dn, label='down')

ndi_up = ch1_up - ch2_up_aligned
nti_up = ch1_up + ch2_up_aligned
ndi_dn = ch1_dn - ch2_dn_aligned
nti_dn = ch1_dn + ch2_dn_aligned

# ── Region of interest around V_CENTER ────────────────────────────────────────
# The fit below uses ALL of the data (full V_START-V_END sweep). v_lo/v_hi
# mark the region we'll actually look at afterwards -- for selecting the
# recommended quadrature point and for highlighting on the displacement plot
# -- not for restricting what gets fit.

v_lo, v_hi = V_CENTER - V_HALF_WIDTH, V_CENTER + V_HALF_WIDTH

# ── Piezo model fit ───────────────────────────────────────────────────────────
#
# Model:  NDI(V) = sin( (4π/λ) · f(V) + φ )
#
# f(V) is represented as a clamped cubic B-spline with units of nm.
# It represents the cumulative displacement of the piezo at voltage V.
#
# φ is a constant phase offset accounting for the initial optical path
# difference at V=0.
#
# Each direction (up / down) is fit completely independently. The
# quadrature points used in each fit's slope constraint are this
# direction's OWN NDI model's zero crossings -- i.e. each direction's
# fit is self-consistent: the QP voltages used to constrain f'(V) are
# wherever THIS direction's measured NDI actually crosses zero, not
# shared with or averaged against the other direction.
#
# The hysteresis plot is f(V) for the up stroke vs f(V) for the down
# stroke.  Any area enclosed between the two curves is irreversible
# mechanical work (hysteresis loss).

def find_measured_qp_slopes(V, ndi, window=25, min_separation_frac=0.02):
    """
    Find zero crossings directly in the *measured* NDI data and fit a
    local linear slope at each one using `window` points on either side.

    Measurement noise near a true crossing can flip the sign of NDI
    several times right around that crossing, producing many spurious
    "extra" crossings clustered in a tiny voltage window instead of one
    real one. To guard against this, raw crossings within
    `min_separation_frac` * (voltage range) of each other are merged
    into a single cluster and treated as one quadrature point, using
    the middle crossing of the cluster as the representative location.

    Returns
    -------
    qp_voltages : voltages at each (clustered) zero crossing
    qp_slopes   : local dNDI/dV at each crossing
    """
    order = np.argsort(V)
    V_s, ndi_s = V[order], ndi[order]

    raw_crossings = np.where(np.diff(np.sign(ndi_s)))[0]
    if len(raw_crossings) == 0:
        return np.array([]), np.array([])

    v_range = V_s[-1] - V_s[0]
    min_sep = min_separation_frac * v_range

    clusters = [[raw_crossings[0]]]
    for idx in raw_crossings[1:]:
        if V_s[idx] - V_s[clusters[-1][-1]] < min_sep:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    qp_voltages, qp_slopes = [], []
    for cluster in clusters:
        idx = cluster[len(cluster) // 2]   # representative crossing
        lo = max(0, idx - window)
        hi = min(len(V_s), idx + window + 1)
        if hi - lo < 3:
            continue
        slope   = np.polyfit(V_s[lo:hi], ndi_s[lo:hi], 1)[0]
        v_cross = float(np.interp(
            0., [ndi_s[idx], ndi_s[min(idx + 1, len(ndi_s) - 1)]],
                [V_s[idx],   V_s[min(idx + 1, len(V_s) - 1)]]))
        qp_voltages.append(v_cross)
        qp_slopes.append(slope)
    return np.array(qp_voltages), np.array(qp_slopes)


def build_spline_knots(V, degree=SPLINE_DEGREE, n_interior_knots=SPLINE_KNOTS):
    """
    Clamped B-spline knot vector: `degree+1`-fold repeated knots at each
    end (standard clamping) with `n_interior_knots` evenly spaced interior
    knots. Number of basis functions = len(knots) - degree - 1.
    """
    v_min, v_max = V.min(), V.max()
    return np.r_[
        [v_min] * (degree + 1),
        np.linspace(v_min, v_max, n_interior_knots + 2)[1:-1],
        [v_max] * (degree + 1),
    ]


def spline_derivative_design_matrix(x, knots, degree):
    """
    Design matrix of the DERIVATIVES of each B-spline basis function,
    evaluated at points `x`. Built via the identity-coefficient trick:
    each basis function's derivative is itself a B-spline (one degree
    lower), obtained from BSpline(knots, e_i, degree).derivative().

    Column i = derivative of basis function i evaluated at every x.
    This matrix satisfies  f'(x) = design_matrix(x) @ coeffs  exactly,
    matching BSpline(knots, coeffs, degree).derivative()(x).
    """
    n_basis = len(knots) - degree - 1
    basis_deriv = np.zeros((len(x), n_basis))
    for i in range(n_basis):
        e_i = np.zeros(n_basis)
        e_i[i] = 1.0
        basis_deriv[:, i] = BSpline(knots, e_i, degree).derivative()(x)
    return basis_deriv


def unwrap_phase(V_s, ndi_s, smooth_window_frac=0.05):
    """
    Recover optical phase f_rad(V) from NDI = sin(f_rad) for one monotone
    sweep (V_s must already be sorted ascending).

    Piecewise arcsin:
      dNDI/dV > 0  ->  f_piece = arcsin(NDI)        in [-pi/2,  pi/2]
      dNDI/dV < 0  ->  f_piece = pi - arcsin(NDI)    in [ pi/2, 3pi/2]

    np.unwrap(discont=0.9*pi) corrects the -2pi jumps at troughs.

    The sign of dNDI/dV is the critical, noise-sensitive step: near a
    peak or trough the true gradient approaches zero, so a tiny amount
    of measurement noise can flip its sign and corrupt the unwrap for
    every subsequent sample. To guard against this, NDI is first
    smoothed with a Savitzky-Golay filter (preserves the peak/trough
    shape far better than a moving average) before taking the gradient
    used for the sign decision -- only the sign is taken from the
    smoothed curve, the raw NDI values are still used for arcsin.

    Returns f_rad aligned to 0 at the first sample.
    """
    from scipy.signal import savgol_filter

    ndi_clipped = np.clip(ndi_s, -1.0, 1.0)
    raw_asin    = np.arcsin(ndi_clipped)

    win = max(5, int(len(ndi_s) * smooth_window_frac) | 1)
    ndi_smooth = savgol_filter(ndi_s, win, 3)
    sign_cos   = np.sign(np.gradient(ndi_smooth))
    # Carry forward the previous sign through any exact-zero (flat) points
    for i in range(1, len(sign_cos)):
        if sign_cos[i] == 0:
            sign_cos[i] = sign_cos[i - 1]

    f_piece = np.where(sign_cos >= 0, raw_asin, np.pi - raw_asin)
    f_rad   = np.unwrap(f_piece, discont=np.pi * 0.9)
    f_rad  -= f_rad[0]
    return f_rad


def fit_piezo_model(V, ndi, degree=SPLINE_DEGREE, n_interior_knots=SPLINE_KNOTS,
                     wavelength=WAVELENGTH, weight_ndi=10.0, weight_qp=1.0):
    """
    Fit f(V) [nm] -- represented as a clamped cubic B-spline rather than a
    global polynomial -- by combining:

      1. Dense NDI(V) data -- phase-unwrap the whole sweep to get f(V_i) [nm]
         directly.
      2. Sparse QP slope data -- direct f'(V_q) [nm/V] measurements from
         find_measured_qp_slopes() run on THIS direction's own data, so the
         quadrature points are exactly where this direction's measured NDI
         crosses zero -- self-consistent, never shared with the other
         direction's fit.

    Why a spline instead of a polynomial: a single global polynomial of
    high order must satisfy every constraint everywhere at once, and a
    local feature near one edge of the voltage range can distort the
    curve across the WHOLE range (Runge's phenomenon). A B-spline is
    piecewise -- each basis function has local support over only a few
    knot intervals -- so a local feature only affects the fit nearby,
    without corrupting the rest of the curve. f(0)=0 is enforced by
    evaluating the fitted spline at V=0 and subtracting that offset.

    Both pieces are LINEAR in the spline coefficients (same as for a
    polynomial: f(V) = basis(V) @ c, f'(V) = basis_deriv(V) @ c), so this
    is solved with a single linear least-squares problem -- no nonlinear
    optimizer, no local minima.

    After f(V) is found, phi is fit by *linear* least squares too, using
    the identity:
        sin(alpha*f(V) + phi) = sin(alpha*f(V))*cos(phi) + cos(alpha*f(V))*sin(phi)
                               = u*sin(alpha*f(V)) + w*cos(alpha*f(V))
    which is linear in (u, w); phi = atan2(w, u). Amplitude is fixed at 1
    since NDI is already normalised by construction.

    Returns
    -------
    f_fit, ndi_fit  : f(V) [nm] and model NDI evaluated at V (sorted ascending)
    V_sorted        : V values matching f_fit/ndi_fit order
    spline_info     : (knots, coeffs, degree, f0) -- enough to rebuild/evaluate
                       the spline anywhere via eval_spline_f() / eval_spline_fp()
    A_fit, phi_fit  : fitted amplitude (fixed at 1) and phase offset
    qp_voltages, qp_slopes : this direction's own measured quadrature points
    """
    alpha = 4 * np.pi / wavelength   # rad/nm

    order      = np.argsort(V)
    V_sorted   = V[order]
    ndi_sorted = ndi[order]

    knots = build_spline_knots(V_sorted, degree, n_interior_knots)

    # 1. Dense data: phase-unwrap the whole monotone sweep -> f(V) [nm]
    f_rad = unwrap_phase(V_sorted, ndi_sorted)
    f_ndi = (wavelength / (4 * np.pi)) * f_rad   # rad -> nm

    # 2. Sparse data: direct slope measurements at THIS direction's own
    # quadrature points (its own NDI model's zero crossings)
    qp_voltages, qp_slopes = find_measured_qp_slopes(V, ndi)
    fp_q = (wavelength / (4 * np.pi)) * np.abs(qp_slopes)   # nm/V magnitude
    print(f"    Measured {len(qp_voltages)} QP slopes: "
          f"V={np.round(qp_voltages, 3)}  f'={np.round(fp_q, 1)} nm/V")

    N_ndi, N_qp = len(V_sorted), len(qp_voltages)
    basis_ndi = BSpline.design_matrix(V_sorted, knots, degree).toarray()

    if N_qp == 0:
        print("    WARNING: no quadrature points found -- using NDI data only")
        coeffs, *_ = np.linalg.lstsq(basis_ndi, f_ndi, rcond=None)
    else:
        f_scale  = float(np.std(f_ndi)) or 1.0
        fp_scale = float(np.std(fp_q))  or 1.0
        w_ndi_pp = np.sqrt(weight_ndi / N_ndi) / f_scale
        w_qp_pp  = np.sqrt(weight_qp  / N_qp)  / fp_scale

        A_ndi = basis_ndi * w_ndi_pp
        b_ndi = f_ndi * w_ndi_pp

        basis_qp_deriv = spline_derivative_design_matrix(qp_voltages, knots, degree)
        A_qp = basis_qp_deriv * w_qp_pp
        b_qp = fp_q * w_qp_pp

        A_stack = np.vstack([A_ndi, A_qp])
        b_stack = np.concatenate([b_ndi, b_qp])
        coeffs, *_ = np.linalg.lstsq(A_stack, b_stack, rcond=None)

    spline = BSpline(knots, coeffs, degree, extrapolate=True)
    f0 = float(spline(0.0))
    f_fit = spline(V_sorted) - f0

    # 3. Linear fit for phi given f(V). Amplitude fixed at 1 (NDI is
    # already normalised, so the model shouldn't need to rescale it).
    phase_arg  = alpha * f_fit
    M          = np.column_stack([np.sin(phase_arg), np.cos(phase_arg)])
    (u, w), *_ = np.linalg.lstsq(M, ndi_sorted, rcond=None)
    A_fit      = 1.0
    phi_fit    = float(np.arctan2(w, u))
    ndi_fit    = A_fit * np.sin(phase_arg + phi_fit)

    spline_info = (knots, coeffs, degree, f0)
    return f_fit, ndi_fit, V_sorted, spline_info, A_fit, phi_fit, qp_voltages, qp_slopes


def eval_spline_f(spline_info, V):
    """
    Evaluate the fitted f(V) [nm] at arbitrary voltages, f(0)=0 enforced.
    extrapolate=True lets this be evaluated slightly outside the knot
    range (e.g. exactly at V=0 if the data never quite reached it) --
    accuracy degrades the further outside the fitted range you go.
    """
    knots, coeffs, degree, f0 = spline_info
    spline = BSpline(knots, coeffs, degree, extrapolate=True)
    return spline(V) - f0


def eval_spline_fp(spline_info, V):
    """Evaluate the fitted f'(V) [nm/V] at arbitrary voltages."""
    knots, coeffs, degree, f0 = spline_info
    spline = BSpline(knots, coeffs, degree, extrapolate=True)
    return spline.derivative()(V)


print("\nFitting piezo model (up stroke)...")
f_up, ndi_up_fit, V_up_s, spline_up, A_up, phi_up, qp_v_up, qp_s_up = \
    fit_piezo_model(asg_up, ndi_up)

print(f"  A={A_up:.4f}  phi={phi_up:.4f} rad")
print(f"  {len(qp_v_up)} quadrature points at V={np.round(qp_v_up, 3)}")

print("\nFitting piezo model (down stroke)...")
f_dn, ndi_dn_fit, V_dn_s, spline_dn, A_dn, phi_dn, qp_v_dn, qp_s_dn = \
    fit_piezo_model(asg_dn, ndi_dn)

print(f"  A={A_dn:.4f}  phi={phi_dn:.4f} rad")
print(f"  {len(qp_v_dn)} quadrature points at V={np.round(qp_v_dn, 3)}")

ndi_up_s = ndi_up[np.argsort(asg_up)]
ndi_dn_s = ndi_dn[np.argsort(asg_dn)]

# f'(V) at each quadrature point — should equal (λ/4π) * |dNDI/dV| there
lam_over_4pi = WAVELENGTH / (4 * np.pi)
fp_up_qp = eval_spline_fp(spline_up, qp_v_up)
fp_dn_qp = eval_spline_fp(spline_dn, qp_v_dn)
print(f"\nConsistency check — f'(V_q) vs (λ/4π)|dNDI/dV| at quadrature points:")
print(f"  Up  : f'={np.round(fp_up_qp,2)}  expected={np.round(lam_over_4pi*np.abs(qp_s_up),2)}")
print(f"  Down: f'={np.round(fp_dn_qp,2)}  expected={np.round(lam_over_4pi*np.abs(qp_s_dn),2)}")

# ── Half-wavelength sanity check ─────────────────────────────────────────────
#
# Two consecutive quadrature points with the SAME (positive) slope sign are
# exactly one NDI fringe apart -- the optical phase advances by exactly 2*pi
# between them, which by definition corresponds to a physical displacement
# of exactly lambda/2 (one full wavelength of round-trip path difference is
# lambda, so the one-way mirror displacement is lambda/2).
#
# This is a model-independent ground truth: it has to be lambda/2 regardless
# of what f(V) looks like. So we find two positive-slope QPs closest to
# V_CENTER, read their voltages off the data directly (not the model), then
# use the model's f(V) to predict the displacement between those two
# voltages. Comparing that prediction to the known lambda/2 directly tests
# how self-consistent and locally accurate each direction's fit is.

def find_two_positive_slope_qps_near_center(qp_voltages, qp_slopes, v_center):
    """
    From a set of measured quadrature points, keep only positive-slope ones
    (qp_slopes > 0) and return the two whose voltages are closest to
    v_center, sorted by voltage. These are guaranteed to be exactly one NDI
    fringe (lambda/2) apart, by definition of "positive-slope quadrature
    point" repeating every fringe period.
    """
    pos_mask = qp_slopes > 0
    pos_v    = qp_voltages[pos_mask]
    if len(pos_v) < 2:
        return None, None
    dist     = np.abs(pos_v - v_center)
    closest2 = pos_v[np.argsort(dist)[:2]]
    return float(np.min(closest2)), float(np.max(closest2))


def find_closest_positive_slope_qp(qp_voltages, qp_slopes, v_center):
    """
    Return the single positive-slope quadrature point closest to v_center
    (voltage, slope), or (None, None) if no positive-slope QP was found.
    This is the recommended lock point: the nearest fringe with the sign
    convention needed for the chosen PID error polarity.
    """
    pos_mask = qp_slopes > 0
    pos_v    = qp_voltages[pos_mask]
    pos_s    = qp_slopes[pos_mask]
    if len(pos_v) == 0:
        return None, None
    idx = np.argmin(np.abs(pos_v - v_center))
    return float(pos_v[idx]), float(pos_s[idx])


half_lambda = WAVELENGTH / 2.0   # ground truth: 775.0 nm

print(f"\nHalf-wavelength sanity check  (ground truth: λ/2 = {half_lambda:.2f} nm):")

recommended_qp = {}   # collected for CSV export below

for label, qp_v, qp_s, spline_info in [
    ('Up',   qp_v_up, qp_s_up, spline_up),
    ('Down', qp_v_dn, qp_s_dn, spline_dn),
]:
    v_lo_qp, v_hi_qp = find_two_positive_slope_qps_near_center(qp_v, qp_s, V_CENTER)
    if v_lo_qp is None:
        print(f"  {label}: fewer than 2 positive-slope QPs found -- skipping")
    else:
        f_lo = eval_spline_f(spline_info, np.array([v_lo_qp]))[0]
        f_hi = eval_spline_f(spline_info, np.array([v_hi_qp]))[0]
        model_displacement = f_hi - f_lo

        error_nm  = model_displacement - half_lambda
        error_pct = 100.0 * error_nm / half_lambda

        print(f"  {label}:  V1={v_lo_qp:.4f} V   V2={v_hi_qp:.4f} V   "
              f"ΔV={v_hi_qp - v_lo_qp:.4f} V")
        print(f"         model displacement = {model_displacement:.2f} nm   "
              f"(expected {half_lambda:.2f} nm)   "
              f"error = {error_nm:+.2f} nm  ({error_pct:+.2f}%)")

    # Single closest positive-slope QP -- recommended lock point
    v_rec, s_rec = find_closest_positive_slope_qp(qp_v, qp_s, V_CENTER)
    recommended_qp[label] = {'voltage': v_rec, 'slope': s_rec}
    if v_rec is None:
        print(f"  {label}: no positive-slope QP found for recommended lock point")
    else:
        fp_rec = eval_spline_fp(spline_info, np.array([v_rec]))[0]
        print(f"  {label} recommended QP (closest positive-slope to V_CENTER={V_CENTER}): "
              f"V={v_rec:.4f} V   slope={s_rec:.3f}   f'(V)={fp_rec:.1f} nm/V")

# ── Save CSV ──────────────────────────────────────────────────────────────────

csv_path = os.path.join(OUTPUT_DIR, 'data.csv')
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['timestamp_s', 'in1_V', 'in2_V', 'asg_V',
                     'in1_norm', 'in2_norm', 'asg_direction'])
    for i in range(len(t)):
        direction = 'up' if up_mask[i] else 'down'
        writer.writerow([
            round(float(t[i]),            8),
            round(float(ch1[i]),          6),
            round(float(ch2[i]),          6),
            round(float(asg_waveform[i]), 6),
            round(float(ch1_norm[i]),     6),
            round(float(ch2_norm[i]),     6),
            direction,
        ])
print("Saved data.csv")

# ── Save quadrature points CSV ────────────────────────────────────────────────
#
# All measured quadrature points for both directions, plus a flag marking
# the recommended lock point: the positive-slope QP closest to V_CENTER.

qp_csv_path = os.path.join(OUTPUT_DIR, 'quadrature_points.csv')
with open(qp_csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['direction', 'voltage_V', 'slope_dNDIdV', 'slope_sign',
                     'f_prime_nm_per_V', 'is_recommended'])
    for label, qp_v, qp_s, spline_info, rec_key in [
        ('up',   qp_v_up, qp_s_up, spline_up,   'Up'),
        ('down', qp_v_dn, qp_s_dn, spline_dn,   'Down'),
    ]:
        rec   = recommended_qp.get(rec_key)
        rec_v = rec['voltage'] if rec else None
        for v, s in zip(qp_v, qp_s):
            fp = eval_spline_fp(spline_info, np.array([v]))[0]
            is_rec = (rec_v is not None) and (abs(v - rec_v) < 1e-9)
            writer.writerow([
                label,
                round(float(v), 6),
                round(float(s), 6),
                int(np.sign(s)),
                round(float(fp), 4),
                is_rec,
            ])
print("Saved quadrature_points.csv")

# ── Save calibration JSON ─────────────────────────────────────────────────────
# Serialises everything piezotest.py needs: both spline models (knots,
# coeffs, degree, f0), phase offsets per direction, normalisation ranges,
# and the recommended quadrature point.

def serialise_spline(spline_info):
    knots, coeffs, degree, f0 = spline_info
    return {
        'knots':  knots.tolist(),
        'coeffs': coeffs.tolist(),
        'degree': int(degree),
        'f0':     float(f0),
    }

rec_up = recommended_qp.get('Up',   {})
rec_dn = recommended_qp.get('Down', {})

calibration_json = {
    'timestamp':    RUN_TIMESTAMP,
    'wavelength_nm': WAVELENGTH,
    'in1': {
        'v_min': float(ch1.min()),
        'v_max': float(ch1.max()),
    },
    'in2': {
        'v_min': float(ch2.min()),
        'v_max': float(ch2.max()),
    },
    'piezo_model': {
        'spline_up': serialise_spline(spline_up),
        'spline_dn': serialise_spline(spline_dn),
        # phi_up / phi_dn intentionally not saved: piezotest.py locks to
        # NDI=0 (quadrature) before the ramp, so phase=0 at the start
        # and the prediction is simply sin((4pi/lambda)*delta_f).
        'recommended_qp': {
            'voltage':    rec_up.get('voltage'),
            'slope':      rec_up.get('slope'),
        },
        'recommended_qp_down': {
            'voltage':    rec_dn.get('voltage'),
            'slope':      rec_dn.get('slope'),
        },
    },
}

cal_json_path = os.path.join(OUTPUT_DIR, 'calibration.json')
with open(cal_json_path, 'w') as f:
    json.dump(calibration_json, f, indent=4)
print(f"Saved calibration.json  ({cal_json_path})")

# ── Plot 1: raw signals + ASG drive ──────────────────────────────────────────

fine = t <= FINE_WINDOW

fig1, ax1 = plt.subplots(figsize=(13, 5))
ax1.plot(t[fine], ch1[fine], color='steelblue', lw=0.8, label='IN1')
ax1.plot(t[fine], ch2[fine], color='tomato',    lw=0.8, label='IN2')
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Signal voltage (V)")
ax1.grid(True, alpha=0.3)
ax1b = ax1.twinx()
ax1b.plot(t[fine], asg_waveform[fine],
          color='green', lw=1.2, ls='--', alpha=0.7, label='ASG (reconstructed)')
ax1b.set_ylabel("Drive voltage (V)", color='green')
ax1b.tick_params(axis='y', labelcolor='green')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper right')
fig1.suptitle(f"Raw signals  |  {RUN_TIMESTAMP}  |  "
              f"freq={actual_freq:.4f} Hz  |  first {FINE_WINDOW}s", fontsize=10)
fig1.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'plot_raw.png'), dpi=150)
print("Saved plot_raw.png")

# ── Plot 2: normalised channels + phase alignment ─────────────────────────────

fig2, axes = plt.subplots(2, 2, figsize=(15, 8), sharey=True)
fig2.suptitle(f"Normalised channels — phase alignment by direction  |  {RUN_TIMESTAMP}",
              fontsize=10)
for col, (ch1_seg, ch2_seg, ch2_al, shift, lbl, asg_seg) in enumerate([
    (ch1_up, ch2_up, ch2_up_aligned, shift_up, 'Up (rising)',    asg_up),
    (ch1_dn, ch2_dn, ch2_dn_aligned, shift_dn, 'Down (falling)', asg_dn),
]):
    sidx = np.argsort(asg_seg)
    ax = axes[0, col]
    ax.plot(asg_seg[sidx], ch1_seg[sidx], color='steelblue', lw=0.6, alpha=0.7, label='IN1')
    ax.plot(asg_seg[sidx], ch2_seg[sidx], color='tomato',    lw=0.6, alpha=0.4, label='IN2 (raw)')
    ax.plot(asg_seg[sidx], ch2_al[sidx],  color='tomato',    lw=0.9, ls='--',
            label=f'IN2 (shift={shift})')
    ax.set_title(f"{lbl} sweep")
    ax.set_xlabel("Drive voltage (V)")
    ax.set_ylabel("Normalised intensity")
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)

    nti_seg    = ch1_seg + ch2_al
    nti_before = ch1_seg + ch2_seg
    ax2 = axes[1, col]
    ax2.plot(asg_seg[sidx], nti_before[sidx], color='gray',      lw=0.6, alpha=0.6,
             label=f'NTI before  std={np.std(nti_before):.4f}')
    ax2.plot(asg_seg[sidx], nti_seg[sidx],    color='steelblue', lw=0.8,
             label=f'NTI after   std={np.std(nti_seg):.4f}')
    ax2.axhline(np.mean(nti_seg), color='red', ls='--', lw=0.8,
                label=f'mean={np.mean(nti_seg):.4f}')
    ax2.set_xlabel("Drive voltage (V)")
    ax2.set_ylabel("NTI")
    ax2.set_title(f"NTI — {lbl}")
    ax2.legend(fontsize=8);  ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'plot_phase.png'), dpi=150)
print("Saved plot_phase.png")

# ── Plot 3: NDI and NTI, up/down overlaid ────────────────────────────────────

fig3, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
fig3.suptitle(f"NDI & NTI — up/down comparison  |  {RUN_TIMESTAMP}", fontsize=10)
axes[0].plot(V_up_s, ndi_up_s,  color='steelblue', lw=0.8, alpha=0.5,
             label=f'NDI up   std={np.std(ndi_up):.4f}')
axes[0].plot(V_dn_s, ndi_dn_s,  color='tomato',    lw=0.8, alpha=0.5,
             label=f'NDI down std={np.std(ndi_dn):.4f}')
axes[0].axhline(0, color='gray', ls='--', lw=0.6)
axes[0].set_ylabel("NDI  (IN1' - IN2')")
axes[0].set_title("Normalised differential intensity")
axes[0].legend(fontsize=9);  axes[0].grid(True, alpha=0.3)

sort_up_plot = np.argsort(asg_up)
sort_dn_plot = np.argsort(asg_dn)
axes[1].plot(V_up_s, nti_up[sort_up_plot], color='steelblue', lw=0.8,
             label=f'NTI up   std={np.std(nti_up):.4f}')
axes[1].plot(V_dn_s, nti_dn[sort_dn_plot], color='tomato',    lw=0.8,
             label=f'NTI down std={np.std(nti_dn):.4f}')
axes[1].axhline(np.mean(nti_up), color='steelblue', ls='--', lw=0.6, alpha=0.5)
axes[1].axhline(np.mean(nti_dn), color='tomato',    ls='--', lw=0.6, alpha=0.5)
axes[1].set_xlabel("Drive voltage (V)")
axes[1].set_ylabel("NTI  (IN1' + IN2')")
axes[1].set_title("Normalised total intensity")
axes[1].legend(fontsize=9);  axes[1].grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'plot_ndi_nti.png'), dpi=150)
print("Saved plot_ndi_nti.png")

# ── Plot 4: NDI model fit ─────────────────────────────────────────────────────

fig4, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
fig4.suptitle(f"Piezo model fit  NDI = sin(4π/λ · f(V) + φ)  |  {RUN_TIMESTAMP}",
              fontsize=10)
for ax, V_s, ndi_s, ndi_f, qp_v, lbl, col in [
    (axes[0], V_up_s, ndi_up_s, ndi_up_fit, qp_v_up, 'Up (rising)',    'steelblue'),
    (axes[1], V_dn_s, ndi_dn_s, ndi_dn_fit, qp_v_dn, 'Down (falling)', 'tomato'),
]:
    ax.scatter(V_s, ndi_s, color=col, s=2, alpha=0.3, label='NDI data')
    ax.plot(V_s, ndi_f, color='black', lw=1.5, label='model fit')
    for vq in qp_v:
        ax.axvline(vq, color='orange', lw=0.8, alpha=0.7)
    ax.axhline(0, color='gray', ls='--', lw=0.5)
    ax.set_xlabel("Drive voltage (V)")
    ax.set_ylabel("NDI")
    ax.set_title(f"{lbl}  |  orange = quadrature points")
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)
fig4.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, 'plot_model_fit.png'), dpi=150)
print("Saved plot_model_fit.png")

# ── Plot 5: f(V) displacement + hysteresis ───────────────────────────────────
#
# The spline was only FIT using data within [V_CENTER-W, V_CENTER+W], but
# extrapolate=True lets it be evaluated outside that range too. Showing the
# full V_START-V_END sweep makes clear how much of the curve is genuine fit
# vs extrapolation -- the shaded band marks the actual fitted region.

V_common = np.linspace(V_START, V_END, 500)
f_up_common = eval_spline_f(spline_up, V_common)
f_dn_common = eval_spline_f(spline_dn, V_common)

fig5, axes = plt.subplots(2, 1, figsize=(13, 8))
fig5.suptitle(f"Piezo displacement f(V) & hysteresis  |  {RUN_TIMESTAMP}", fontsize=10)

for ax in axes:
    ax.axvspan(v_lo, v_hi, color='gold', alpha=0.15,
               label=f'fitted region [{v_lo:.2f}, {v_hi:.2f}] V')

axes[0].plot(V_common, f_up_common, color='steelblue', lw=2.0, label='f(V) — up stroke')
axes[0].plot(V_common, f_dn_common, color='tomato',    lw=2.0, label='f(V) — down stroke')
axes[0].set_xlabel("Drive voltage (V)")
axes[0].set_ylabel("Displacement f(V)  [nm]")
axes[0].set_title("Piezo displacement f(V)  "
                  "(solid line outside shaded band = extrapolated, not fitted)")
axes[0].legend(fontsize=9);  axes[0].grid(True, alpha=0.3)

hysteresis = f_up_common - f_dn_common
in_band    = (V_common >= v_lo) & (V_common <= v_hi)
axes[1].plot(V_common, hysteresis, color='purple', lw=2.0)
axes[1].fill_between(V_common, hysteresis, alpha=0.15, color='purple')
axes[1].axhline(0, color='gray', ls='--', lw=0.8)
axes[1].set_xlabel("Drive voltage (V)")
axes[1].set_ylabel("f_up(V) - f_down(V)  [nm]")
axes[1].set_title(
    f"Hysteresis  |  in fitted region: "
    f"peak={np.max(np.abs(hysteresis[in_band])):.1f} nm  "
    f"mean={np.mean(np.abs(hysteresis[in_band])):.1f} nm")
axes[1].legend(fontsize=8, loc='upper left')
axes[1].grid(True, alpha=0.3)

fig5.tight_layout()
fig5.savefig(os.path.join(OUTPUT_DIR, 'plot_hysteresis.png'), dpi=150)
print("Saved plot_hysteresis.png")


# ── Export all plot data as CSVs ──────────────────────────────────────────────

import csv as _csv

# Plot 1: raw signals (fine window only)
with open(os.path.join(OUTPUT_DIR, 'csv_plot1_raw.csv'), 'w', newline='') as f:
    w = _csv.writer(f)
    w.writerow(['time_s', 'in1_V', 'in2_V', 'asg_V'])
    for i in np.where(fine)[0]:
        w.writerow([round(float(t[i]),8), round(float(ch1[i]),6),
                    round(float(ch2[i]),6), round(float(asg_waveform[i]),6)])
print("Saved csv_plot1_raw.csv")

# Plot 2: normalised channels + NTI, both directions
with open(os.path.join(OUTPUT_DIR, 'csv_plot2_normalised.csv'), 'w', newline='') as f:
    w = _csv.writer(f)
    w.writerow(['direction', 'asg_V', 'ch1_norm', 'ch2_norm_raw',
                'ch2_norm_aligned', 'nti_before', 'nti_after'])
    for sidx, ch1_seg, ch2_seg, ch2_al, asg_seg, lbl in [
        (np.argsort(asg_up), ch1_up, ch2_up, ch2_up_aligned, asg_up, 'up'),
        (np.argsort(asg_dn), ch1_dn, ch2_dn, ch2_dn_aligned, asg_dn, 'down'),
    ]:
        for i in sidx:
            w.writerow([lbl,
                        round(float(asg_seg[i]),6),
                        round(float(ch1_seg[i]),6),
                        round(float(ch2_seg[i]),6),
                        round(float(ch2_al[i]),6),
                        round(float(ch1_seg[i]+ch2_seg[i]),6),
                        round(float(ch1_seg[i]+ch2_al[i]),6)])
print("Saved csv_plot2_normalised.csv")

# Plot 3: NDI and NTI vs voltage, both directions
with open(os.path.join(OUTPUT_DIR, 'csv_plot3_ndi_nti.csv'), 'w', newline='') as f:
    w = _csv.writer(f)
    w.writerow(['direction', 'asg_V', 'ndi', 'nti'])
    for V_s, ndi_s, nti_s, lbl in [
        (V_up_s, ndi_up_s, nti_up[np.argsort(asg_up)], 'up'),
        (V_dn_s, ndi_dn_s, nti_dn[np.argsort(asg_dn)], 'down'),
    ]:
        for i in range(len(V_s)):
            w.writerow([lbl, round(float(V_s[i]),6),
                        round(float(ndi_s[i]),6), round(float(nti_s[i]),6)])
print("Saved csv_plot3_ndi_nti.csv")

# Plot 4: NDI model fit vs data, both directions
with open(os.path.join(OUTPUT_DIR, 'csv_plot4_model_fit.csv'), 'w', newline='') as f:
    w = _csv.writer(f)
    w.writerow(['direction', 'asg_V', 'ndi_measured', 'ndi_model'])
    for V_s, ndi_s, ndi_f, lbl in [
        (V_up_s, ndi_up_s, ndi_up_fit, 'up'),
        (V_dn_s, ndi_dn_s, ndi_dn_fit, 'down'),
    ]:
        for i in range(len(V_s)):
            w.writerow([lbl, round(float(V_s[i]),6),
                        round(float(ndi_s[i]),6), round(float(ndi_f[i]),6)])
print("Saved csv_plot4_model_fit.csv")

# Plot 5: f(V) displacement and hysteresis
with open(os.path.join(OUTPUT_DIR, 'csv_plot5_displacement.csv'), 'w', newline='') as f:
    w = _csv.writer(f)
    w.writerow(['asg_V', 'f_up_nm', 'f_dn_nm', 'hysteresis_nm', 'in_fitted_region'])
    for i in range(len(V_common)):
        w.writerow([round(float(V_common[i]),6),
                    round(float(f_up_common[i]),4),
                    round(float(f_dn_common[i]),4),
                    round(float(hysteresis[i]),4),
                    bool(in_band[i])])
print("Saved csv_plot5_displacement.csv")

print(f"\nAll output logged to: {_log_path}")
sys.stdout = sys.__stdout__
_log_file.close()

plt.show()