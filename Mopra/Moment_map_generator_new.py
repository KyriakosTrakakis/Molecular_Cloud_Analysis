#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 17:08:10 2026

@author: kyriakos.trakakis
"""

"""Create per-Gaussian Mopra moment-0 FITS and PNG maps from Final_clumps.csv.

Edit CATALOG_FILE, MOPRA_ROOT, OUTPUT_DIR and spatial settings below.
Requires numpy, pandas, astropy, matplotlib.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs.utils import proj_plane_pixel_scales

CATALOG_FILE = Path('Final_clumps.csv')
MOPRA_ROOT = Path('/Users/kyriakos.trakakis/Downloads/Mopra_FGN_project/Mopra')
OUTPUT_DIR = Path('Moment Maps')
TRACERS = ('12CO', '13CO', 'C18O')
# Choose 'arcsec' for literal 5x5 arcsec or 'pixels' for 5x5 cube pixels.
SPATIAL_MODE = 'arcsec'
SPATIAL_SIZE = 300
SIGMA_MULTIPLIER = 2.354
# Set True for an initial small test.
TEST_FIRST_N = 10


def cube_path(tracer, longitude):
    """Return cube path for Mopra longitude coverage, or None outside it."""
    for lo in range(250, 350, 10):
        if lo <= longitude < lo + 10:
            region = f'G{lo}-{lo + 10}'
            return MOPRA_ROOT / tracer / f'{region}-{tracer}_smallercube_05res.fits'
    if 350 <= longitude <= 355:
        return MOPRA_ROOT / tracer / f'G350-355-{tracer}_smallercube_05res.fits'
    return None


def safe_name(name):
    return re.sub(r'[^A-Za-z0-9_.+-]', '_', str(name))


def spatial_bounds(celestial_wcs, longitude, latitude, nx, ny):
    coord = SkyCoord(l=longitude * u.deg, b=latitude * u.deg, frame='galactic')
    x, y = celestial_wcs.world_to_pixel(coord)
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError('Invalid WCS pixel coordinate')
    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError('Clump lies outside cube spatial footprint')

    if SPATIAL_MODE == 'pixels':
        side = int(SPATIAL_SIZE)
        if side < 1:
            raise ValueError('SPATIAL_SIZE must be positive')
        x0 = int(np.floor(x)) - (side - 1) // 2
        y0 = int(np.floor(y)) - (side - 1) // 2
        x1, y1 = x0 + side, y0 + side
    elif SPATIAL_MODE == 'arcsec':
        # Local celestial pixel scale in degrees/pixel; includes projection scaling.
        scales = proj_plane_pixel_scales(celestial_wcs) * 3600.0
        hx = (SPATIAL_SIZE / 2) / scales[0]
        hy = (SPATIAL_SIZE / 2) / scales[1]
        x0, x1 = int(np.ceil(x - hx)), int(np.floor(x + hx)) + 1
        y0, y1 = int(np.ceil(y - hy)), int(np.floor(y + hy)) + 1
        # A very small angular box can contain no pixel centres. Include nearest pixel.
        if x1 <= x0:
            x0, x1 = int(np.rint(x)), int(np.rint(x)) + 1
        if y1 <= y0:
            y0, y1 = int(np.rint(y)), int(np.rint(y)) + 1
    else:
        raise ValueError("SPATIAL_MODE must be 'arcsec' or 'pixels'")

    x0, x1 = max(0, x0), min(nx, x1)
    y0, y1 = max(0, y0), min(ny, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Empty spatial extraction')
    return x0, x1, y0, y1


def make_map(cube, cube_wcs, velocity_axis, row, tracer, component, out_dir):
    v = pd.to_numeric(row[f'Velocity_merged_{component}_{tracer}'], errors='coerce')
    sigma = pd.to_numeric(row[f'Width_merged_{component}_{tracer}'], errors='coerce')
    if not (np.isfinite(v) and np.isfinite(sigma) and sigma > 0):
        raise ValueError('Missing/invalid Gaussian velocity or sigma')

    v_lo, v_hi = v - SIGMA_MULTIPLIER * sigma, v + SIGMA_MULTIPLIER * sigma
    # Use actual WCS channel velocities; works for increasing or decreasing axes.
    selected = np.flatnonzero((velocity_axis >= v_lo) & (velocity_axis <= v_hi))
    if selected.size == 0:
        raise ValueError(f'No channels in velocity window [{v_lo:.2f}, {v_hi:.2f}] km/s')
    if selected.size > 1 and np.any(np.diff(selected) != 1):
        raise ValueError('Velocity selection is non-contiguous')

    celestial_wcs = cube_wcs.celestial
    x0, x1, y0, y1 = spatial_bounds(
        celestial_wcs, float(row['GLON']), float(row['GLAT']),
        cube.shape[2], cube.shape[1]
    )
    # Use the channel spacing (km/s) for a proper zeroth moment.
    # For regularly sampled cubes this is equivalent to sum(T)*abs(dv).
    channel_widths = np.abs(np.gradient(velocity_axis))
    channels = cube[selected[0]:selected[-1] + 1, y0:y1, x0:x1]
    weights = channel_widths[selected][:, None, None]
    moment0 = np.nansum(channels * weights, axis=0).astype(np.float32)
    # Preserve missing-data pixels as NaN rather than falsely reporting zero.
    moment0[~np.isfinite(channels).any(axis=0)] = np.nan

    map_wcs = celestial_wcs.slice((slice(y0, y1), slice(x0, x1)))
    hdr = map_wcs.to_header()
    hdr['BUNIT'] = ('K km/s', 'Velocity-integrated brightness temperature')
    hdr['MOMENT'] = (0, 'Spectral moment')
    hdr['TRACER'] = tracer
    hdr['COMP'] = component
    hdr['VCENT'] = (float(v), 'Gaussian centre [km/s]')
    hdr['SIGMAV'] = (float(sigma), 'Gaussian sigma [km/s]')
    hdr['VMIN'] = (float(v_lo), 'Requested lower velocity [km/s]')
    hdr['VMAX'] = (float(v_hi), 'Requested upper velocity [km/s]')
    hdr['NCHAN'] = (len(selected), 'Number of integrated channels')
    hdr['OBJECT'] = str(row['Object Name'])

    stem = f"{safe_name(row['Object Name'])}_{tracer}_comp{component}_v{v:+.2f}"
    fits_path = out_dir / f'{stem}_moment0.fits'
    png_path = out_dir / f'{stem}_moment0.png'
    fits.PrimaryHDU(data=moment0, header=hdr).writeto(fits_path, overwrite=True)

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection=map_wcs)
    im = ax.imshow(moment0, origin='lower', cmap='inferno')
    ax.coords[0].set_axislabel('Galactic longitude')
    ax.coords[1].set_axislabel('Galactic latitude')
    ax.set_title(f"{row['Object Name']} | {tracer} component {component}\n"
                 f"v={v:.2f}, sigma={sigma:.2f} km/s")
    fig.colorbar(im, ax=ax, label='Integrated intensity (K km/s)', shrink=0.8)
    fig.savefig(png_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    return fits_path, png_path, len(selected), moment0.shape


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_csv(CATALOG_FILE)
    if TEST_FIRST_N is not None:
        catalog = catalog.head(TEST_FIRST_N).copy()

    tasks = {}
    issues = []
    for _, row in catalog.iterrows():
        lon, lat = row['GLON'], row['GLAT']
        if not (np.isfinite(lon) and np.isfinite(lat)):
            issues.append((row['Object Name'], '', '', 'Invalid Galactic coordinates'))
            continue
        for tracer in TRACERS:
            n = pd.to_numeric(row[f'Num Components Merged_{tracer}'], errors='coerce')
            if not np.isfinite(n) or n < 1:
                continue
            path = cube_path(tracer, float(lon))
            if path is None:
                issues.append((row['Object Name'], tracer, '', 'Outside configured Mopra longitude coverage'))
                continue
            for comp in range(1, min(int(n), 3) + 1):
                tasks.setdefault(path, []).append((row, tracer, comp))

    saved = 0
    for path, jobs in tasks.items():
        print(f'Processing {path}: {len(jobs)} components', flush=True)
        if not path.is_file():
            for row, tracer, comp in jobs:
                issues.append((row['Object Name'], tracer, comp, f'Cube missing: {path}'))
            continue
        try:
            with fits.open(path, memmap=True) as hdul:
                cube = hdul[0].data
                cube_wcs = WCS(hdul[0].header)
                if cube.ndim != 3 or cube_wcs.pixel_n_dim != 3:
                    raise ValueError('Expected a 3D FITS cube ordered [velocity, latitude, longitude]')
                velocity_axis = cube_wcs.spectral.pixel_to_world(
                    np.arange(cube.shape[0])
                ).to(u.km / u.s).value
                if not np.all(np.isfinite(velocity_axis)):
                    raise ValueError('Non-finite spectral WCS velocities')
                for row, tracer, comp in jobs:
                    try:
                        make_map(cube, cube_wcs, velocity_axis, row, tracer, comp, OUTPUT_DIR)
                        saved += 1
                    except Exception as exc:
                        issues.append((row['Object Name'], tracer, comp, str(exc)))
        except Exception as exc:
            for row, tracer, comp in jobs:
                issues.append((row['Object Name'], tracer, comp, f'Cube read error: {exc}'))

    pd.DataFrame(issues, columns=['Object Name', 'Tracer', 'Component', 'Reason']).to_csv(
        OUTPUT_DIR / 'skipped_components.csv', index=False
    )
    print(f'Finished: {saved} FITS + {saved} PNG files saved to {OUTPUT_DIR.resolve()}')
    print(f'Skipped/failed components: {len(issues)}; see skipped_components.csv')


if __name__ == '__main__':
    main()
