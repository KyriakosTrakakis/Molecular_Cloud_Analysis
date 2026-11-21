#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 10:42:13 2026

@author: kyriakos.trakakis
"""

import numpy as np
import pandas as pd

from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from scipy.ndimage import distance_transform_edt
import re

MASK_DIR = Path("/Users/kyriakos.trakakis/Downloads/Mopra_FGN_project/Mopra/13CO")
cloud_df  = pd.read_csv('/Users/kyriakos.trakakis/Downloads/Mopra_FGN_project/Mopra/13CO/Mopra_Full_Cloud_Catalogue_cleaned_angle.csv')
master_df = pd.read_csv('/Users/kyriakos.trakakis/Downloads/Mopra_HiGAL/Full_Mopra/Mopra_Master_HiGAL_catalogue.csv')

BEAM_ARCSEC = 40.0
VELOCITY_SIGMA_FACTOR = 1.0

CLOUD_ID_REMAP = {
    10061: 10309,
    10096: 10309,
    10200: 10309,
    10214: 10309,
    10224: 10309,
    10308: 10309
}

MASK_SUFFIX = (
    "-13CO_smallercube_05res"
    "_min_del_2_parallel_clusters.fits"
)


mask_files = sorted(MASK_DIR.glob(f"*{MASK_SUFFIX}"))

main_mask_files = [
    p for p in mask_files
    if re.match(r"G\d{3}-\d{3}-", p.name)
]

border_mask_files = [
    p for p in mask_files
    if re.match(r"G\d{3}-", p.name)
    and p not in main_mask_files
    and int(p.name[1:4]) >= 300
]

print(f"Found {len(mask_files)} SCIMES masks:")

#for path in mask_files:
#    print(path.name)
    

cloud_properties = cloud_df.copy()

cloud_properties["_idx"] = pd.to_numeric(
    cloud_properties["_idx"], errors="coerce"
)

cloud_properties = cloud_properties.dropna(subset=["_idx"])

cloud_properties["_idx"] = cloud_properties["_idx"].astype(int)

# Only SCIMES mask labels represented in the catalogue
valid_cloud_ids = set(cloud_properties["_idx"])

# Velocity dispersion indexed by SCIMES mask label
sigma_lookup = (
    cloud_properties.drop_duplicates("_idx")
    .set_index("_idx")["sigv_kms"]
    .to_dict()
)

# Universal ID indexed by SCIMES mask label
id_lookup = (
    cloud_properties.drop_duplicates("_idx")
    .set_index("_idx")["Universal_ID"]
    .to_dict()
)

#print(f"Catalogue clouds: {len(valid_cloud_ids)}")

def get_clump_cube_regions(l):
    """
    Return the main cube and optional border cube
    corresponding to a clump's Galactic longitude.
    """

    if not np.isfinite(l):
        return None, None

    l = l % 360

    if 250 <= l < 350:
        start = int(l // 10) * 10
        main = f"G{start}-{start + 10}"

        border = f"G{start}" if start >= 300 else None

    elif 350 <= l <= 355:
        main = "G350-355"
        border = "G350"

    else:
        return None, None

    return main, border

def get_cube_bounds(mask_path):
    """
    Extract the longitude range of a SCIMES mask cube.
    """
    name = mask_path.name

    # Main cube, e.g. G310-320
    match = re.match(r"G(\d{3})-(\d{3})-13CO", name)

    if match:
        return int(match.group(1)), int(match.group(2))

    # Border cube, e.g. G310 (1 x 2 degree region)
    match = re.match(r"G(\d{3})-13CO", name)

    if match:
        start = int(match.group(1))
        return start, start + 10

    return None, None

def match_clumps_to_scimes(
    master_df,
    mask_files,
    sigma_lookup,
    cloud_df,
    valid_cloud_ids,
    beam_arcsec=40.0,
    sigma_factor=1.0
):

    clumps = master_df.copy()

    clump_l = pd.to_numeric(
        clumps["GLON"], errors="coerce"
    ).to_numpy(dtype=float)

    clump_b = pd.to_numeric(
        clumps["GLAT"], errors="coerce"
    ).to_numpy(dtype=float)

    clump_v = pd.to_numeric(
        clumps["Vlsr_new"], errors="coerce"
    ).to_numpy(dtype=float)

    results = []
    warnings = []
    
    # Create lookup from cloud ID to Universal_ID
    id_lookup = (
    cloud_df.dropna(subset=["Universal_ID"])
    .drop_duplicates(subset="_idx")
    .set_index("_idx")["Universal_ID"]
    .to_dict()
)
    


    for mask_path in mask_files:

        print(f"Processing {mask_path.name}")
        
        cube_region = mask_path.name.split("-13CO")[0]

        allowed_clumps = np.array([
            cube_region in get_clump_cube_regions(l)
            for l in clump_l
            ])
        
        # Longitude range corresponding to this cube
        lon_min, lon_max = get_cube_bounds(mask_path)

        if lon_min is None:
            continue

        # Only catalogue clouds belonging to this longitude region
        cube_cloud_df = cloud_df[
            (cloud_df["x_cen"] >= lon_min)
            & (cloud_df["x_cen"] < lon_max)
            ].copy()

        # Valid SCIMES labels for this cube
        cube_valid_ids = set(cube_cloud_df["_idx"])

        # Universal_ID lookup for this cube
        cube_id_lookup = (
            cube_cloud_df.dropna(subset=["Universal_ID"])
            .drop_duplicates("_idx")
            .set_index("_idx")["Universal_ID"]
            .to_dict()
            )

    # Velocity dispersion lookup for this cube
        cube_sigma_lookup = (
            cube_cloud_df.drop_duplicates("_idx")
            .set_index("_idx")["sigv_kms"]
            .to_dict()
            )

        with fits.open(mask_path, memmap=True) as hdul:

            data = hdul[0].data
            header = hdul[0].header
            wcs = WCS(header)

            if data.ndim != 3:
                warnings.append(
                    f"{mask_path.name}: expected 3D mask"
                )
                continue

            # Convert clump coordinates to mask voxel coordinates
            try:
                spectral_world = (
                    clump_v * u.km / u.s
                ).to(
                    u.Unit(wcs.wcs.cunit[2])
                ).value

                xpix, ypix, vpix = wcs.all_world2pix(
                    clump_l,
                    clump_b,
                    spectral_world,
                    0
                )

            except Exception as e:
                warnings.append(
                    f"{mask_path.name}: WCS error: {e}"
                )
                continue

            # Approximate spatial and spectral pixel scales
            spatial_scale_x = abs(
                header["CDELT1"]
            ) * 3600.0

            spatial_scale_y = abs(
                header["CDELT2"]
            ) * 3600.0

            spectral_scale = abs(
                header["CDELT3"]
            ) * u.Unit(
                header.get("CUNIT3", "m/s")
            )

            spectral_scale = spectral_scale.to(
                u.km / u.s
            ).value

            spatial_radius_x = int(
                np.ceil(beam_arcsec / spatial_scale_x)
            ) + 1

            spatial_radius_y = int(
                np.ceil(beam_arcsec / spatial_scale_y)
            ) + 1

            # Only clumps whose spatial coordinates lie in this cube
            spatially_inside = (
                allowed_clumps
                & np.isfinite(xpix)
                & np.isfinite(ypix)
                & (xpix >= 0)
                & (xpix < data.shape[2])
                & (ypix >= 0)
                & (ypix < data.shape[1])
            )

            for i in np.flatnonzero(spatially_inside):

                if not np.isfinite(vpix[i]):
                    continue

                x = int(np.rint(xpix[i]))
                y = int(np.rint(ypix[i]))
                v = int(np.rint(vpix[i]))

                if not (
                    0 <= x < data.shape[2]
                    and 0 <= y < data.shape[1]
                ):
                    continue

                # ----------------------------------
                # PERFECT MATCH
                # ----------------------------------

                if 0 <= v < data.shape[0]:

                    label = data[v, y, x]

                    if np.isfinite(label) and label > 0:

                        original_id = int(label)
                        final_id = CLOUD_ID_REMAP.get(original_id,original_id)
                        
                        if final_id in cube_valid_ids and final_id in cube_id_lookup:

                            results.append({
                                "Clump_Index": clumps.index[i],
                                "Universal_ID": cube_id_lookup[final_id],
                                "Object Name": clumps.iloc[i]["Object Name"],
                                "Cloud_ID_mask": original_id,
                                "Cloud_ID": final_id,
                                "Match_Type": "Perfect",
                                "Spatial_offset_arcsec": 0.0,
                                "Velocity_offset_kms": 0.0,
                                "Mask_Cube": mask_path.name
                                })

                # ----------------------------------
                # PARTIAL MATCHES
                # ----------------------------------

                x0 = max(0, x - spatial_radius_x)
                x1 = min(data.shape[2], x + spatial_radius_x + 1)

                y0 = max(0, y - spatial_radius_y)
                y1 = min(data.shape[1], y + spatial_radius_y + 1)

                # Use the largest cloud sigma to define
                # the initial velocity search window
                max_sigma = max(
                    (
                        s for s in cube_sigma_lookup.values()
                        if np.isfinite(s) and s > 0
                        ),
                    default=0
                    )

                velocity_radius = int(
                    np.ceil(
                        sigma_factor * max_sigma
                        / spectral_scale
                    )
                ) + 1

                v0 = max(0, v - velocity_radius)
                v1 = min(data.shape[0], v + velocity_radius + 1)

                if v0 >= v1:
                    continue

                submask = data[
                    v0:v1,
                    y0:y1,
                    x0:x1
                ]

                labels = np.unique(submask)
                labels = labels[
                    np.isfinite(labels) & (labels > 0)
                ]

                for label in labels:

                    original_id = int(label)

                    final_id = CLOUD_ID_REMAP.get(
                        original_id,
                        original_id
                    )

                    if final_id not in cube_valid_ids:
                        continue

                    if final_id not in cube_id_lookup:
                        continue

                    sigma_v = cube_sigma_lookup.get(
                        final_id,
                        np.nan
                    )

                    if not (
                        np.isfinite(sigma_v)
                        and sigma_v > 0
                    ):
                        continue

                    # Coordinates of this cloud's voxels
                    zz, yy, xx = np.where(
                        submask == label
                    )

                    # Offsets relative to clump position
                    dx = (
                        xx + x0 - xpix[i]
                    ) * spatial_scale_x

                    dy = (
                        yy + y0 - ypix[i]
                    ) * spatial_scale_y

                    dv = (
                        zz + v0 - vpix[i]
                    ) * spectral_scale

                    spatial_dist = np.sqrt(
                        dx**2 + dy**2
                    )

                    velocity_dist = np.abs(dv)

                    # Both spatial and velocity tolerances
                    valid_nearby = (
                        (spatial_dist <= beam_arcsec)
                        & (
                            velocity_dist
                            <= sigma_factor * sigma_v
                        )
                    )

                    if not np.any(valid_nearby):
                        continue

                    # Rank by normalized PPV separation
                    score = np.sqrt(
                        (spatial_dist[valid_nearby] / beam_arcsec)**2
                        + (
                            velocity_dist[valid_nearby]
                            / (sigma_factor * sigma_v)
                        )**2
                    )

                    best = np.argmin(score)

                    results.append({
                        "Clump_Index": clumps.index[i],
                        "Universal_ID": cube_id_lookup.get(final_id, np.nan),
                        "Object Name": clumps.iloc[i]["Object Name"],
                        "Cloud_ID_mask": original_id,
                        "Cloud_ID": final_id,
                        "Match_Type": "Partial",
                        "Spatial_offset_arcsec": spatial_dist[valid_nearby][best],
                        "Velocity_offset_kms": velocity_dist[valid_nearby][best],
                        "Mask_Cube": mask_path.name
                    })

    matches = pd.DataFrame(results)

    if matches.empty:
        print("No matches found.")
        return matches, pd.DataFrame(), warnings

    # Remove duplicate associations, preferring Perfect
    matches["Match_Priority"] = matches["Match_Type"].map(
        {"Perfect": 0, "Partial": 1}
    )

    matches = matches.sort_values(
        [
            "Clump_Index",
            "Cloud_ID",
            "Match_Priority",
            "Spatial_offset_arcsec",
            "Velocity_offset_kms"
        ]
    )

    matches = matches.drop_duplicates(
        subset=["Clump_Index", "Cloud_ID"],
        keep="first"
    )

    # Count candidate clouds per clump
    matches["N_candidate_clouds"] = (
        matches.groupby("Clump_Index")["Cloud_ID"]
        .transform("size")
    )

    # Preferred match: Perfect before Partial
    matches = matches.sort_values(
        [
            "Clump_Index",
            "Match_Priority",
            "Spatial_offset_arcsec",
            "Velocity_offset_kms"
        ]
    )

    best_matches = matches.drop_duplicates(
        subset="Clump_Index",
        keep="first"
    ).copy()

    return matches, best_matches, warnings



# First: main 10-degree cubes
main_matches, _, main_warnings = match_clumps_to_scimes(
    master_df=master_df,
    mask_files=main_mask_files,
    sigma_lookup=sigma_lookup,
    cloud_df=cloud_df,
    valid_cloud_ids=valid_cloud_ids,
    beam_arcsec=BEAM_ARCSEC,
    sigma_factor=VELOCITY_SIGMA_FACTOR
)

# Identify clumps without ANY main-cube match
matched_indices = set(main_matches["Clump_Index"])

unmatched_clumps = master_df.loc[
    ~master_df.index.isin(matched_indices)
].copy()

# Second: border cubes, only for unmatched clumps
border_matches, _, border_warnings = match_clumps_to_scimes(
    master_df=unmatched_clumps,
    mask_files=border_mask_files,
    sigma_lookup=sigma_lookup,
    cloud_df=cloud_df,
    valid_cloud_ids=valid_cloud_ids,
    beam_arcsec=BEAM_ARCSEC,
    sigma_factor=VELOCITY_SIGMA_FACTOR
)


scimes_matches_df = pd.concat(
    [main_matches, border_matches],
    ignore_index=True
)

warnings = main_warnings + border_warnings

# Recalculate candidate counts
scimes_matches_df["N_candidate_clouds"] = (
    scimes_matches_df.groupby("Clump_Index")["Cloud_ID"]
    .transform("nunique")
)

# Preferred match
scimes_matches_df = scimes_matches_df.sort_values(
    [
        "Clump_Index",
        "Match_Priority",
        "Spatial_offset_arcsec",
        "Velocity_offset_kms"
    ]
)

scimes_best_df = scimes_matches_df.drop_duplicates(
    subset="Clump_Index",
    keep="first"
).copy()


main_clumps = set(main_matches["Clump_Index"])
border_clumps = set(border_matches["Clump_Index"])

print("Clumps matched in main cubes:", len(main_clumps))
print("Clumps matched in border cubes:", len(border_clumps))

print(
    "Clumps matched in both:",
    len(main_clumps & border_clumps)
)