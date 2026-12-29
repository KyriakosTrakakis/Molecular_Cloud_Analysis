#!/usr/bin/env python3
"""Reid arm assignment for the combined FUGIN–Mopra–MWISP catalogue.

Consolidates Mopra_spiral_fits.ipynb and Fourier_analysis.ipynb.
Input: x_cen, y_cen (deg), final_distance (kpc), v_cen (m/s by default).
No filtering by mass. Original rows and columns are retained; derived
coordinates and assignments are recomputed. Missing velocities permit
spatial assignments only, never velocity-checked assignments.

Notebook:
    from spiral_arm_assignment import assign_spiral_arms
    df_assigned, extended_arms = assign_spiral_arms(df, velocity_unit="m/s")
CLI:
    python spiral_arm_assignment.py input.csv output.csv --velocity-unit m/s
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# beta_min, beta_max, beta_kink, R_kink, pitch_low, pitch_high:
# angles in degrees, radius in kpc. Copied from the notebooks.
PARAMETERS = {
    "3-kpc":   (15, 18, 15, 3.52, -4.2, -4.2),
    "Norma":   (5, 54, 18, 4.46, -1.0, 19.5),
    "Sct-Cen": (0, 104, 23, 4.91, 14.1, 12.1),
    "Sgr-Car": (2, 97, 24, 6.04, 17.1, 1.0),
    "Local":   (-8, 34, 9, 8.26, 11.4, 11.4),
    "Perseus": (-23, 115, 40, 8.87, 10.3, 8.7),
    "Outer":   (-16, 71, 18, 12.24, 3.0, 9.4),
}
ARM_NAMES = ("Norma", "Sct-Cen", "Sgr-Car", "Perseus", "3-kpc")
ALL_ARM_NAMES = (*ARM_NAMES, "Local", "Outer")
ARM_WIDTHS = {
    "Norma":   0.14,
    "Sct-Cen": 0.23,
    "Sgr-Car": 0.27,
    "Perseus": 0.35,
    "3-kpc":   0.18,
    "Local":   0.31,
    "Outer":   0.65
}
COLOURS = {"Norma": "red", "Sct-Cen": "blue", "Sgr-Car": "purple",
           "Perseus": "black", "3-kpc": "orange", "Local": "green",
           "Outer": "brown"}


def brand_blitz(R, R0=8.15, Theta0=236.0):
    """Circular rotation speed in km/s, normalized at R0."""
    a1, a2, a3 = 1.00767, 0.0394, 0.00712
    return Theta0 * (a1 * (np.asarray(R) / R0)**a2 + a3) / (a1 + a3)


def reid_arm(name, n=2000, extend_low=130, extend_high=130,
             params=None, R0=8.15, Theta0=236.0):
    """Extended, kinked logarithmic arm with plane (b=0) LSR velocities."""
    if params is None:
        params = PARAMETERS
    bmin, bmax, bkink, Rkink, p_low, p_high = params[name]
    beta = np.linspace(bmin - extend_low, bmax + extend_high, n)
    pitch = np.where(beta <= bkink, p_low, p_high)
    R = Rkink * np.exp(-np.radians(beta - bkink) * np.tan(np.radians(pitch)))
    X = R * np.sin(np.radians(beta))
    Y = R * np.cos(np.radians(beta))
    l = np.degrees(np.arctan2(X, R0 - Y)) % 360
    Theta = brand_blitz(R, R0, Theta0)
    V_lsr = (Theta * R0 / R - Theta0) * np.sin(np.radians(l))
    return dict(beta=beta, R=R, X=X, Y=Y, X_GC=Y, Y_GC=X,
                Z_GC=np.zeros_like(R), l=l, Theta=Theta, V_lsr=V_lsr,
                original=(beta >= bmin) & (beta <= bmax))


def numeric(df, col):
    return pd.to_numeric(df[col], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan, copy=True)


def assign_spiral_arms(
    df, n_sigma=3.0, max_distance=0.3, max_velocity=10.0,
    velocity_unit="m/s", velocity_col="v_cen", velocity_unit_col=None,
    arm_names=ARM_NAMES, arm_widths=None, params=None,
    R0=8.15, Theta0=236.0, extend_low=130, extend_high=130,
    n_curve_points=2000,
):
    """Return (catalogue copy, extended_arms).

    assigned_arm_nearest_3width: nearest in XY, within n_sigma*width.
    assigned_arm_3width: minimum distance/width, within n_sigma.
    assigned_arm_spatial: nearest in XY, distance < max_distance (kpc).
    assigned_arm: nearest in XY, distance < max_distance AND velocity
        offset < max_velocity (km/s), tested at the nearest arm point.
        No second-arm fallback, matching Fourier_analysis.ipynb.

    For mixed input velocity units, set velocity_unit_col to a column
    holding 'm/s' or 'km/s' per source. Otherwise velocity_unit applies
    to the whole catalogue. The original velocity column is not changed.

    Default arm set is the original five. Pass arm_names=ALL_ARM_NAMES
    to add Local and Outer. They have no widths in the source notebooks:
    they enter fixed-cut assignments but are excluded from width ranking
    unless arm_widths={'Local': ..., 'Outer': ...} supplies positive kpc
    widths. No width is invented.
    """
    if not np.isfinite([n_sigma, max_distance, max_velocity, R0, Theta0]).all() or min(
        n_sigma, max_distance, max_velocity, R0, Theta0) <= 0:
        raise ValueError("Thresholds and rotation constants must be positive and finite")
    if n_curve_points < 2 or min(extend_low, extend_high) < 0:
        raise ValueError("Need >= 2 curve points and nonnegative extensions")
    names = tuple(arm_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("arm_names must contain unique arm names")
    widths = {**ARM_WIDTHS, **(arm_widths or {})}
    for name in names:
        if name in widths and not (np.isfinite(widths[name]) and widths[name] > 0):
            raise ValueError(f"Width of {name} must be finite and positive")
    w = np.array([widths.get(name, np.nan) for name in names])
    unknown = [name for name in names if name not in widths]
    if unknown:
        warnings.warn(f"No widths for {unknown}; using them only in fixed-cut tests",
                      stacklevel=2)

    out = df.copy()
    l = np.radians(numeric(out, "x_cen"))
    b = np.radians(numeric(out, "y_cen"))
    d = numeric(out, "final_distance")
    valid = np.isfinite(l) & np.isfinite(b) & np.isfinite(d) & (d > 0)
    valid &= np.abs(b) <= np.pi / 2
    X, Y, Z = (np.full(len(out), np.nan) for _ in range(3))
    X[valid] = d[valid] * np.cos(b[valid]) * np.sin(l[valid])
    Y[valid] = R0 - d[valid] * np.cos(b[valid]) * np.cos(l[valid])
    Z[valid] = d[valid] * np.sin(b[valid])
    R = np.hypot(X, Y)
    beta = np.degrees(np.arctan2(X, Y))

    # Old Reid convention: Sun=(0,R0). Current warp convention: Sun=(R0,0).
    out["X_kpc"], out["Y_kpc"] = X, Y
    out["X_GC"], out["Y_GC"], out["Z_GC"] = Y, X, Z
    out["R_kpc"], out["R_cyl"] = R, R
    out["beta_deg"], out["phi_GC"] = beta, beta
    ln_R = np.full(len(out), np.nan)
    np.log(R, out=ln_R, where=np.isfinite(R) & (R > 0))
    out["ln_R"] = ln_R

    # Never infer velocity units from magnitudes.
    if velocity_unit not in {"m/s", "km/s"}:
        raise ValueError("velocity_unit must be 'm/s' or 'km/s'")
    if velocity_col in out:
        v = numeric(out, velocity_col)
        if velocity_unit_col is None:
            if velocity_unit == "m/s":
                v /= 1000
        else:
            units = out[velocity_unit_col].astype("string").str.strip()
            ms = units.eq("m/s").fillna(False).to_numpy(dtype=bool)
            kms = units.eq("km/s").fillna(False).to_numpy(dtype=bool)
            if np.any(np.isfinite(v) & ~(ms | kms)):
                raise ValueError("Unknown/missing units for finite velocities")
            v[ms] /= 1000
            v[~(ms | kms)] = np.nan
    else:
        warnings.warn(f"Missing {velocity_col!r}; only spatial assignments possible",
                      stacklevel=2)
        v = np.full(len(out), np.nan)
    out["v_cen_kms"] = v

    arms = {name: reid_arm(name, n_curve_points, extend_low, extend_high,
                           params, R0, Theta0) for name in names}
    xy = np.column_stack([X, Y])
    D = np.full((len(out), len(names)), np.nan)
    V = np.full_like(D, np.nan)
    for j, (name, arm) in enumerate(arms.items()):
        tree = cKDTree(np.column_stack([arm["X"], arm["Y"]]))
        dist, idx = tree.query(xy[valid])
        D[valid, j], V[valid, j] = dist, arm["V_lsr"][idx]
        out[f"dist_{name}_kpc"] = D[:, j]
        out[f"z_{name}"] = D[:, j] / w[j]
        out[f"dv_{name}_kms"] = np.abs(v - V[:, j])

    # Nearest arm in physical distance.
    labels = np.array(names, dtype=object)
    rr = np.flatnonzero(valid)
    jj = np.argmin(D[valid], axis=1)
    near = np.full(len(out), None, dtype=object)
    near_d, near_v, near_w = (np.full(len(out), np.nan) for _ in range(3))
    near[rr], near_d[rr], near_v[rr], near_w[rr] = (
        labels[jj], D[rr, jj], V[rr, jj], w[jj])
    dv = np.abs(v - near_v)
    out["nearest_arm"], out["arm_distance_kpc"] = near, near_d
    out["arm_velocity"], out["velocity_difference"] = near_v, dv

    # Original nearest-arm width cut.
    out["assigned_arm_nearest_3width"] = np.where(
        valid & (near_d <= n_sigma * near_w), near, "Unassigned")

    # Later width-normalized ranking from Mopra_spiral_fits.
    best_z, second_z = (np.full(len(out), np.nan) for _ in range(2))
    width_arm = np.full(len(out), "Unassigned", dtype=object)
    width_idx = np.flatnonzero(np.isfinite(w))
    if len(width_idx):
        z = D[np.ix_(rr, width_idx)] / w[width_idx]
        best = np.argmin(z, axis=1)
        best_z[rr] = z[np.arange(len(rr)), best]
        accepted = best_z[rr] <= n_sigma
        width_arm[rr[accepted]] = labels[width_idx[best[accepted]]]
        if len(width_idx) > 1:
            second_z[rr] = np.sort(z, axis=1)[:, 1]
    out["assigned_arm_3width"] = width_arm
    out["arm_z"], out["second_best_z"] = best_z, second_z
    out["arm_separation_z"] = second_z - best_z

    # Final selection, with both spatial and velocity requirements.
    spatial = valid & (near_d < max_distance)
    final = spatial & np.isfinite(dv) & (dv < max_velocity)
    out["assigned_arm_spatial"] = np.where(spatial, near, "Unassigned")
    out["assigned_arm"] = np.where(final, near, "Unassigned")
    status = np.full(len(out), "invalid_position", dtype=object)
    status[valid] = "spatial_cut_failed"
    status[spatial] = "velocity_missing"
    status[spatial & np.isfinite(dv)] = "velocity_cut_failed"
    status[final] = "assigned"
    out["arm_assignment_status"] = status
    return out, arms


def arm_points_dataframe(extended_arms):
    """Optional table of model points in the current warp coordinates."""
    return pd.concat([
        pd.DataFrame(dict(arm=name, beta_deg=a["beta"], R_cyl=a["R"],
                          X_kpc=a["X"], Y_kpc=a["Y"],
                          X_GC=a["X_GC"], Y_GC=a["Y_GC"], Z_GC=a["Z_GC"],
                          x_cen=a["l"], y_cen=0.0, v_cen_kms=a["V_lsr"],
                          original=a["original"]))
        for name, a in extended_arms.items()
    ], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--velocity-unit", choices=["m/s", "km/s"], default="m/s")
    parser.add_argument("--velocity-col", default="v_cen")
    parser.add_argument("--velocity-unit-col")
    parser.add_argument("--n-sigma", type=float, default=3.0)
    parser.add_argument("--max-distance", type=float, default=0.3)
    parser.add_argument("--max-velocity", type=float, default=10.0)
    parser.add_argument("--all-arms", action="store_true")
    parser.add_argument("--arm-points", help="Optional arm point output CSV")
    args = parser.parse_args()
    result, arms = assign_spiral_arms(
        pd.read_csv(args.input_csv), n_sigma=args.n_sigma,
        max_distance=args.max_distance, max_velocity=args.max_velocity,
        velocity_unit=args.velocity_unit, velocity_col=args.velocity_col,
        velocity_unit_col=args.velocity_unit_col,
        arm_names=ALL_ARM_NAMES if args.all_arms else ARM_NAMES)
    result.to_csv(args.output_csv, index=False)
    if args.arm_points:
        arm_points_dataframe(arms).to_csv(args.arm_points, index=False)
    for col in ["assigned_arm_nearest_3width", "assigned_arm_3width",
                "assigned_arm_spatial", "assigned_arm", "arm_assignment_status"]:
        print(f"\n{col}\n{result[col].value_counts().to_string()}")
    print(f"\nSaved {len(result)} clouds to {args.output_csv}")


if __name__ == "__main__":
    main()
