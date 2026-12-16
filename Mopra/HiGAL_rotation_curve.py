#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 13:02:39 2026

@author: kyriakos.trakakis
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from math import sin, cos, tan, radians, sqrt, pi
import pandas as pd
import os
import subprocess

# Load FITS table
#with fits.open("FGN_027_037_23arcsec_aligned_SNR_min_del_2_parallel_clusters_table.fits") as hdul:
#    data = Table(hdul[1].data)

with open("/Users/kyriakos.trakakis/Downloads/Other_stuff/HiGAL_360_clump_catalogue.tab", "r") as f:
    header = f.readline()

columns = [
    col.strip()
    for col in header.strip().strip("|").split("|")
]

df = pd.read_csv(
    "/Users/kyriakos.trakakis/Downloads/Other_stuff/HiGAL_360_clump_catalogue.tab",
    sep=r"\s+",
    skiprows=3,
    names=columns,
    na_values=["-"],
    low_memory=False
)
print('Data read')

cluster_ids = df['ID']
cluster_ids = cluster_ids.to_numpy()

df_inp = pd.DataFrame({
    'Source'       : df['ID'],
    'Long (deg)'   : df['GLON'],
    'Lat (deg)'    : df['GLAT'],
    'vlsr (km/s)'  : df['VLSR'],
    'v_rms (km/s)' : 2,
    'P': 0.5
})


# Save to .inp file with space-separated columns
output_path = '/Users/kyriakos.trakakis/Downloads/v2.4.1_bundle/'
output_file = 'sources_info.inp'

with open(output_path+output_file, 'w') as f:
    f.write('! Source Long(deg) Lat(deg) vlsr(km/s) v_rms(km/s) P\n')  # comment line
    df_inp.to_csv(f, sep=' ', index=False, header=False, float_format='%.4f')


# Path to the Fortran executable
exe_path = "/Users/kyriakos.trakakis/Downloads/v2.4.1_bundle/distance_calculator"
distance_dir='/Users/kyriakos.trakakis/Downloads/v2.4.1_bundle/'
os.chdir(distance_dir)

try:
    result = subprocess.run([exe_path], check=True, capture_output=True, text=True)
    print("Program output:")
    print(result.stdout)
except subprocess.CalledProcessError as e:
    print("Error running Fortran program:")
    print(e.stderr)
    
    

print('Starting rotation curve')
# Constants
a1, a2, a3 = 1.0077, 0.0394, 0.0071  # Brand & Blitz (1993)
theta0 = 236.0                      # km/s
R0 = 8.15                           # kpc
omega0 = theta0 / R0
dtor = pi / 180

# Initialize outputs
n = len(df)
R = np.zeros(n)
Vcalc = np.zeros(n)
near_dist = np.zeros(n)
far_dist = np.zeros(n)
distance = np.full(n, np.nan)
dist_method = np.zeros(n, dtype=int)

# Step 1: Rotation Curve + Near/Far Distance Calculation
for i in range(n):
    #l, b, V = data['x_cen'][i], data['y_cen'][i], data['v_cen'][i]/1000
    l, b, V = df['GLON'][i], df['GLAT'][i], df['VLSR'][i]
    
    Ri = 0.5
    count = 0
    while True:
        count +=1
        Ri += 0.01
        wi = omega0 * ((a1 * (Ri/R0)**(a2 - 1)) + a3 * (R0 / Ri))
        Vtest = R0 * (wi - omega0) * sin(radians(l)) * cos(radians(b))
      #  print(Vtest)
        if abs(Vtest - V) < 0.4:
          #  print("Convergence reached", i)
            break
        if count > 3e3:
            count = 0
            Ri = -999
           # print('Not reached', i)
            break
        
    R[i] = Ri
    Vcalc[i] = Vtest

    A = cos(radians(b))**2
    B = 2 * R0 * cos(radians(b)) * cos(radians(l))
    C = R0**2 - Ri**2
    delta = B**2 - 4 * A * C


    if delta <= 0:
        d1 = d2 = R0 * cos(radians(l)) / cos(radians(b))
    else:
        sqrt_delta = sqrt(delta)
        d1 = -( -B + sqrt_delta ) / (2 * A)
        d2 = -( -B - sqrt_delta ) / (2 * A)

    near_dist[i], far_dist[i] = min(d1, d2), max(d1, d2)

    # Outer Galaxy check
    if R[i] >= R0 or near_dist[i] <= 0:
        distance[i] = far_dist[i]
        dist_method[i] = 2  # Outer Galaxy
        
    if i%1000 == 0:
        print(i)

# Step 2: Tangent Point Method
# Apply only to unresolved sources (dist_method = 0)
for i in range(n):
    if dist_method[i] != 0:
        continue
   # l = data['x_cen'][i]
   # V = data['v_cen'][i]
    l = df['GLON'][i]
    V = df['VLSR'][i]
    tan_vel = theta0 * sin(radians(l))
    if abs(V - tan_vel) < 10 and (far_dist[i] - near_dist[i]) <= 1.0:
        distance[i] = (near_dist[i] + far_dist[i]) / 2
        dist_method[i] = 3  # Tangent method

# Step 3: Scale Height Method
# Still unresolved sources
for i in range(n):
    if dist_method[i] != 0:
        continue
   # b = data['y_cen'][i]
    b = df['GLAT'][i]
    z = far_dist[i] * 1000 * tan(radians(b))  # pc
    if abs(z) > 120:
        distance[i] = near_dist[i]
        dist_method[i] = 4  # Scale height method

# Step 4: Append Results
df['R_GC'] = R
df['near_dist'] = near_dist
df['far_dist'] = far_dist
df['distance'] = distance
df['dist_method'] = dist_method

df_good = df[df['R_GC'] > 0]

def determine_distance_assignment(txt_path, d_near, d_far):
    components = []

    with open(txt_path, 'r') as f:
        lines = f.readlines()

    # Filter lines that contain "Probability component"
    prob_lines = [line.strip() for line in lines if line.strip().startswith("Probability component")]

    for line in prob_lines:
        parts = line.split()
        try:
            dist = float(parts[3])
            prob = float(parts[5])
            components.append((dist, prob))
        except (IndexError, ValueError):
            continue

    if not components:
        raise ValueError("No valid probability components found.")

    # Get distance of component with highest probability
    best_dist, _ = max(components, key=lambda x: x[1])
    #print(best_dist)
    
    all_distances = [comp[0] for comp in components]
    min_distance = min(all_distances)
    max_distance = max(all_distances)

    if abs(best_dist - d_near) <= abs(best_dist - d_far):
            return 'near'
    else:
            return 'far'

prt_dir = '/Users/kyriakos.trakakis/Downloads/v2.4.1_bundle/'  # Update if needed
final_distances = []
distance_flags = []  # Optional: stores 'near' or 'far'


# Selects near or far distances
# Run fearlessly

for idx, row in df_good.iterrows():
    obj_id = int(row['ID'])
    prt_file = os.path.join(prt_dir, f"{obj_id}.prt")

    if row['R_GC'] < R0:

        try:
            choice = determine_distance_assignment(prt_file, row['near_dist'], row['far_dist'])
            if choice == 'near':
                final_distances.append(row['near_dist'])
                distance_flags.append('near')
            else:
                final_distances.append(row['far_dist'])
                distance_flags.append('far')
        except Exception as e:
            print(f"Warning: Failed to process {prt_file} due to {e}")
            final_distances.append(np.nan)
            distance_flags.append('error')

    else:
        final_distances.append(row['far_dist'])
        distance_flags.append('No_KDA')

df_good['distance'] = final_distances
df_good['distance_flag'] = distance_flags  # Optional for debugging
#df['structure_type'] = df['structure_type'].str.decode('utf-8').str.strip() 

df_good = df_good[df_good['distance'] > 0]

# Save output
df_good.to_csv("/Users/kyriakos.trakakis/Downloads/Other_stuff/HiGAL_360_clump_catalogue_newdist.csv")
