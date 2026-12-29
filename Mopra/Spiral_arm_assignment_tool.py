#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 15:19:42 2026

@author: kyriakos.trakakis
"""

import pandas as pd
from spiral_arm_assignment import assign_spiral_arms, ALL_ARM_NAMES
import numpy as np
import matplotlib.pyplot as plt
from spiral_arm_assignment import COLOURS
from spiral_arm_assignment import ARM_WIDTHS

df = pd.read_csv(
    '/Users/kyriakos.trakakis/Downloads/Other_stuff/FGN_Mopra_MWISP_CC.csv'
)
df = df[df['X-mass'] > 10000]

def assign_combined(df, extended_arms, n_sigma=2, max_velocity=10):

    df_temp = df.copy()

    widths = {
        **ARM_WIDTHS,
        'Local': 0.31,
        'Outer': 0.65
    }

    names = list(extended_arms.keys())

    # Spatial distances to every arm
    D = np.column_stack([
        df_temp[f'dist_{name}_kpc'].to_numpy()
        for name in names
    ])

    # Velocity differences to every arm
    DV = np.column_stack([
        df_temp[f'dv_{name}_kms'].to_numpy()
        for name in names
    ])

    # Arm widths
    W = np.array([widths[name] for name in names])

    # Width-normalised spatial distances
    D_norm = D / W

    # Both spatial and velocity criteria
    valid = (
        np.isfinite(D_norm) &
        np.isfinite(DV) &
        (D_norm <= n_sigma) &
        (DV <= max_velocity)
    )

    # Rank only the arms satisfying both conditions
    scores = np.where(valid, D_norm, np.inf)

    best = np.argmin(scores, axis=1)
    accepted = valid.any(axis=1)

    labels = np.full(len(df_temp), 'Unassigned', dtype=object)

    labels[accepted] = np.array(names)[best[accepted]]

    df_temp['assigned_arm_combined'] = labels

    # Additional diagnostics
    rows = np.arange(len(df_temp))

    df_temp['combined_distance_kpc'] = np.where(
        accepted, D[rows, best], np.nan
    )

    df_temp['combined_distance_sigma'] = np.where(
        accepted, D_norm[rows, best], np.nan
    )

    df_temp['combined_dv_kms'] = np.where(
        accepted, DV[rows, best], np.nan
    )

    df_temp['N_candidate_arms'] = valid.sum(axis=1)

    return df_temp

df_assigned, extended_arms = assign_spiral_arms(
    df,
    n_sigma=3,
    max_distance=0.3,
    max_velocity=10,
    velocity_unit="m/s",
    arm_names=ALL_ARM_NAMES
)

df_assigned = assign_combined(
    df_assigned,
    extended_arms,
    n_sigma=2,
    max_velocity=10
)



# Select assignment method

#assignment = 'assigned_arm_nearest_3width'
#assignment = 'assigned_arm_3width'
#assignment = 'assigned_arm_spatial'
#assignment = "assigned_arm"
assignment = 'assigned_arm_combined'







print(f"\nAssignment method: {assignment}")
print(df_assigned[assignment].value_counts())

fig, ax = plt.subplots(figsize=(11, 11))

# ----- Unassigned clouds -----
unassigned = df_assigned[df_assigned[assignment] == "Unassigned"]

ax.scatter(
    unassigned["X_GC"],
    unassigned["Y_GC"],
    s=3, color="lightgrey", alpha=0.3,
    label=f"Unassigned (N={len(unassigned)})",
    rasterized=True
)

# ----- Spiral arms and assigned clouds -----
for name, arm in extended_arms.items():

    col = COLOURS[name]

    subset = df_assigned[df_assigned[assignment] == name]

    ax.scatter(
        subset["X_GC"],
        subset["Y_GC"],
        s=5, color=col, alpha=0.6,
        label=f"{name} (N={len(subset)})",
        rasterized=True
    )

    # Full extended arm
    ax.plot(
        arm["X_GC"], arm["Y_GC"],
        color=col, linestyle=":", linewidth=1.5
    )

    # Original Reid segment
    original = arm["original"]

    ax.plot(
        arm["X_GC"][original],
        arm["Y_GC"][original],
        color=col, linewidth=2.5
    )

# ----- Galactic Centre and Sun -----
ax.scatter(
    0, 0, marker="*", s=200,
    color="black", label="Galactic Centre", zorder=10
)

ax.scatter(
    8.15, 0, marker="*", s=200,
    color="gold", edgecolor="black", label="Sun", zorder=10
)

# ----- Solar circle -----
ax.add_patch(
    plt.Circle(
        (0, 0), 8.15,
        fill=False, linestyle="--",
        color="grey", alpha=0.5
    )
)

# ----- Formatting -----
ax.set_xlabel(r"$X_{\rm GC}$ (kpc)")
ax.set_ylabel(r"$Y_{\rm GC}$ (kpc)")
ax.set_aspect("equal")

ax.set_xlim(-16, 16)
ax.set_ylim(-16, 16)

ax.set_title(f"Spiral arm associations — {assignment}")
ax.legend(loc="upper left", markerscale=2)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()

# ----- Assignment statistics -----
n_assigned = (df_assigned[assignment] != "Unassigned").sum()

print(f"Total clouds: {len(df_assigned)}")
print(f"Assigned clouds: {n_assigned}")
print(f"Coverage fraction: {n_assigned / len(df_assigned):.2%}")



df_lv = df_assigned.copy()

# Convert longitude to [-180, 180)
df_lv['l_signed'] = (df_lv['x_cen'] + 180) % 360 - 180

# Convert cloud velocities from m/s to km/s
df_lv['v_kms'] = df_lv['v_cen'] / 1000

fig, ax = plt.subplots(figsize=(16, 7))

# ----- Unassigned clouds -----
unassigned = df_lv[
    ~df_lv[assignment].isin(extended_arms.keys())
]

ax.scatter(
    unassigned['l_signed'],
    unassigned['v_kms'],
    s=3, color='lightgrey', alpha=0.4,
    label=f'Unassigned (N={len(unassigned)})',
    rasterized=True
)

# ----- Spiral arms and assigned clouds -----
for name, arm in extended_arms.items():

    col = COLOURS[name]

    subset = df_lv[df_lv[assignment] == name]

    ax.scatter(
        subset['l_signed'],
        subset['v_kms'],
        s=5, color=col, alpha=0.6,
        label=f'{name} (N={len(subset)})',
        rasterized=True
    )

    # Spiral arm longitude and predicted LSR velocity
    l_arm = (arm['l'] + 180) % 360 - 180
    v_arm = arm['V_lsr']

    # Avoid connecting across the +/-180 degree boundary
    breaks = np.where(np.abs(np.diff(l_arm)) > 180)[0] + 1

    segments = np.split(np.arange(len(l_arm)), breaks)

    for idx in segments:

        # Full extended arm
        ax.plot(
            l_arm[idx],
            v_arm[idx],
            color=col,
            linestyle=':',
            linewidth=1.5,
            zorder=5
        )

        # Original Reid segment
        ax.plot(
            l_arm[idx],
            np.where(arm['original'][idx], v_arm[idx], np.nan),
            color=col,
            linewidth=2.5,
            zorder=6
        )

# ----- Reference lines -----
ax.axhline(0, color='grey', linestyle='--', linewidth=0.8)
ax.axvline(0, color='grey', linestyle='--', linewidth=0.8)

# ----- Formatting -----
ax.set_xlim(180, -180)
ax.set_xticks(np.arange(-180, 181, 30))

ax.set_xlabel(r'Galactic longitude $l$ (deg)')
ax.set_ylabel(r'$V_{\rm LSR}$ (km s$^{-1}$)')

ax.set_title(f'Spiral arm associations in LV space — {assignment}')

ax.legend(loc='upper right', markerscale=2, ncol=2)
ax.grid(alpha=0.15)

plt.tight_layout()
plt.show()