#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 13:41:49 2026

@author: kyriakos.trakakis
"""

from scipy.spatial import cKDTree
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def match_cloud_catalogues(
    df1, df2,
    l_tol=60/60,
    b_tol=60/60,
    v_tol=7,
    cols1=('x_cen', 'y_cen', 'v_cen_kms'),
    cols2=('x_cen', 'y_cen', 'v_cen')
):

    # Extract PPV coordinates
    p1 = df1[list(cols1)].to_numpy(float).copy()
    p2 = df2[list(cols2)].to_numpy(float).copy()

    # Remove invalid coordinates
    ok1 = np.isfinite(p1).all(axis=1)
    ok2 = np.isfinite(p2).all(axis=1)

    idx1 = np.flatnonzero(ok1)
    idx2 = np.flatnonzero(ok2)

    p1 = p1[ok1]
    p2 = p2[ok2]

    # Standardise longitude convention
    p1[:, 0] %= 360
    p2[:, 0] %= 360

    # Account for longitude wrapping
    p2_extended = np.vstack([
        p2 - [360, 0, 0],
        p2,
        p2 + [360, 0, 0]
    ])

    idx2_extended = np.tile(idx2, 3)

    # Normalise coordinates by matching tolerances
    tolerances = np.array([l_tol, b_tol, v_tol])

    tree = cKDTree(p2_extended / tolerances)

    # Find all matches satisfying the three individual tolerances
    neighbours = tree.query_ball_point(
        p1 / tolerances,
        r=1,
        p=np.inf
    )

    matches = []

    for i, candidates in enumerate(neighbours):

        for j in candidates:

            dl, db, dv = p1[i] - p2_extended[j]

            # Normalised PPV separation
            score = np.sqrt(
                (dl/l_tol)**2 +
                (db/b_tol)**2 +
                (dv/v_tol)**2
            )

            matches.append({
                'idx_1': idx1[i],
                'idx_2': idx2_extended[j],
                'l_FM': df1.iloc[idx1[i]][cols1[0]],
                'b_FM': p1[i, 1],
                'v_FM': p1[i, 2],
                'delta_l_arcmin': dl*60,
                'delta_b_arcmin': db*60,
                'delta_v_kms': dv,
                'PPV_score': score
})

    df_matches = pd.DataFrame(
        matches,
        columns=[
            'idx_1', 'idx_2', 'l_FM', 'b_FM', 'v_FM',
            'delta_l_arcmin',
            'delta_b_arcmin',
            'delta_v_kms',
            'PPV_score'
        ]
    )

    df_matches = df_matches.sort_values(
        'PPV_score'
    ).reset_index(drop=True)

    print(f'Catalogue 1: {len(df1)} clouds')
    print(f'Catalogue 2: {len(df2)} clouds')
    print(f'Matching pairs: {len(df_matches)}')
    print(f'Matched catalogue 1 clouds: {df_matches["idx_1"].nunique()}')
    print(f'Matched catalogue 2 clouds: {df_matches["idx_2"].nunique()}')

    return df_matches


df = pd.read_csv('Full_cloud_catalogue_arms.csv')
df_MWISP = pd.read_csv('/Users/kyriakos.trakakis/Downloads/Other_stuff/MWISP_Cloud_Catalogue.csv')

df['v_cen_kms'] = df['v_cen'] / 1000


df_matches = match_cloud_catalogues(
    df,
    df_MWISP,
    l_tol=2/60,
    b_tol=2/60,
    v_tol=5
)

display(df_matches)


df_FM_overlap = df.iloc[
    df_matches['idx_1'].unique()
].copy()

df_MWISP_overlap = df_MWISP.iloc[
    df_matches['idx_2'].unique()
].copy()


fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, col, xlabel, tol in zip(
    axes,
    ['delta_l_arcmin', 'delta_b_arcmin', 'delta_v_kms'],
    [r'$\Delta l$ (arcmin)',
     r'$\Delta b$ (arcmin)',
     r'$\Delta v$ (km/s)'],
    [2, 2, 5]
):

    ax.hist(
        df_matches[col],
        bins=30,
        range=(-tol, tol),
        edgecolor='black',
        alpha=0.7
    )

    ax.axvline(0, color='black', linestyle='--')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Number of matches')

plt.tight_layout()
plt.show()

multiplicity_FM = df_matches.groupby('idx_1').size()
multiplicity_MWISP = df_matches.groupby('idx_2').size()

print('FUGIN-Mopra clouds with multiple counterparts:',
      (multiplicity_FM > 1).sum())

print('MWISP clouds with multiple counterparts:',
      (multiplicity_MWISP > 1).sum())