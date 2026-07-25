"""
process_population.py
─────────────────────
Processes GHSL WUP-POP GeoTIFF files into population.json for the population flow viz.

Expected input files (rename your downloads to match):
  ghsl_1975.tif
  ghsl_1980.tif
  ghsl_1985.tif
  ghsl_1990.tif
  ghsl_1995.tif
  ghsl_2000.tif
  ghsl_2005.tif
  ghsl_2010.tif
  ghsl_2015.tif
  ghsl_2020.tif
  ghsl_2025.tif

Output:
  population.json

Usage:
  pip install rasterio numpy scipy scikit-image
  python process_population.py
"""

import os
import rasterio
import numpy as np
import json
from skimage.transform import resize
from scipy.ndimage import gaussian_filter

# ─── CONFIG ──────────────────────────────────────────────────
OUTPUT_W    = 1024
OUTPUT_H    = 512
OUTPUT_FILE = 'population.json'

GHSL_FILES = {
    1975: 'ghsl_1975.tif',
    1980: 'ghsl_1980.tif',
    1985: 'ghsl_1985.tif',
    1990: 'ghsl_1990.tif',
    1995: 'ghsl_1995.tif',
    2000: 'ghsl_2000.tif',
    2005: 'ghsl_2005.tif',
    2010: 'ghsl_2010.tif',
    2015: 'ghsl_2015.tif',
    2020: 'ghsl_2020.tif',
    2025: 'ghsl_2025.tif',
}

# World population totals for display (billions)
POP_TOTALS = {
    1975:'4.1B', 1980:'4.4B', 1985:'4.8B', 1990:'5.3B', 1995:'5.7B',
    2000:'6.1B', 2005:'6.5B', 2010:'6.9B', 2015:'7.4B', 2020:'7.8B', 2025:'8.2B',
}

# Top 60 cities — same as before
CITIES = [
    {"name": "Tokyo",         "lon": 139.69, "lat": 35.69,  "pop2020": 37.4},
    {"name": "Delhi",         "lon": 77.10,  "lat": 28.61,  "pop2020": 32.9},
    {"name": "Shanghai",      "lon": 121.47, "lat": 31.23,  "pop2020": 27.1},
    {"name": "São Paulo",     "lon": -46.63, "lat": -23.55, "pop2020": 22.4},
    {"name": "Mexico City",   "lon": -99.13, "lat": 19.43,  "pop2020": 21.9},
    {"name": "Cairo",         "lon": 31.24,  "lat": 30.06,  "pop2020": 21.3},
    {"name": "Mumbai",        "lon": 72.88,  "lat": 19.08,  "pop2020": 20.7},
    {"name": "Beijing",       "lon": 116.41, "lat": 39.90,  "pop2020": 20.4},
    {"name": "Dhaka",         "lon": 90.41,  "lat": 23.72,  "pop2020": 21.0},
    {"name": "Osaka",         "lon": 135.50, "lat": 34.69,  "pop2020": 19.1},
    {"name": "New York",      "lon": -74.01, "lat": 40.71,  "pop2020": 18.8},
    {"name": "Karachi",       "lon": 67.01,  "lat": 24.86,  "pop2020": 16.1},
    {"name": "Buenos Aires",  "lon": -58.38, "lat": -34.61, "pop2020": 15.3},
    {"name": "Chongqing",     "lon": 106.55, "lat": 29.56,  "pop2020": 15.4},
    {"name": "Istanbul",      "lon": 28.95,  "lat": 41.01,  "pop2020": 15.2},
    {"name": "Kolkata",       "lon": 88.37,  "lat": 22.57,  "pop2020": 14.9},
    {"name": "Manila",        "lon": 120.98, "lat": 14.60,  "pop2020": 14.4},
    {"name": "Lagos",         "lon": 3.39,   "lat": 6.45,   "pop2020": 14.8},
    {"name": "Kinshasa",      "lon": 15.31,  "lat": -4.32,  "pop2020": 14.3},
    {"name": "Tianjin",       "lon": 117.19, "lat": 39.13,  "pop2020": 13.6},
    {"name": "Guangzhou",     "lon": 113.27, "lat": 23.13,  "pop2020": 13.5},
    {"name": "Rio de Janeiro","lon": -43.17, "lat": -22.91, "pop2020": 13.5},
    {"name": "Los Angeles",   "lon": -118.24,"lat": 34.05,  "pop2020": 12.5},
    {"name": "Moscow",        "lon": 37.62,  "lat": 55.75,  "pop2020": 12.4},
    {"name": "Shenzhen",      "lon": 114.06, "lat": 22.54,  "pop2020": 12.4},
    {"name": "Lahore",        "lon": 74.34,  "lat": 31.55,  "pop2020": 13.1},
    {"name": "Bangalore",     "lon": 77.59,  "lat": 12.97,  "pop2020": 12.3},
    {"name": "Paris",         "lon": 2.35,   "lat": 48.86,  "pop2020": 11.1},
    {"name": "Bogotá",        "lon": -74.07, "lat": 4.71,   "pop2020": 10.9},
    {"name": "Jakarta",       "lon": 106.84, "lat": -6.21,  "pop2020": 10.6},
    {"name": "Chennai",       "lon": 80.28,  "lat": 13.08,  "pop2020": 10.9},
    {"name": "Lima",          "lon": -77.04, "lat": -12.04, "pop2020": 10.7},
    {"name": "Bangkok",       "lon": 100.50, "lat": 13.75,  "pop2020": 10.7},
    {"name": "Seoul",         "lon": 126.98, "lat": 37.57,  "pop2020": 9.96},
    {"name": "Nagoya",        "lon": 136.91, "lat": 35.18,  "pop2020": 9.51},
    {"name": "Hyderabad",     "lon": 78.47,  "lat": 17.36,  "pop2020": 9.48},
    {"name": "London",        "lon": -0.13,  "lat": 51.51,  "pop2020": 9.30},
    {"name": "Tehran",        "lon": 51.39,  "lat": 35.69,  "pop2020": 9.13},
    {"name": "Chicago",       "lon": -87.63, "lat": 41.85,  "pop2020": 8.87},
    {"name": "Chengdu",       "lon": 104.07, "lat": 30.67,  "pop2020": 9.00},
    {"name": "Nanjing",       "lon": 118.80, "lat": 32.06,  "pop2020": 8.50},
    {"name": "Wuhan",         "lon": 114.31, "lat": 30.59,  "pop2020": 8.27},
    {"name": "Ho Chi Minh",   "lon": 106.66, "lat": 10.82,  "pop2020": 8.60},
    {"name": "Luanda",        "lon": 13.23,  "lat": -8.84,  "pop2020": 8.33},
    {"name": "Ahmedabad",     "lon": 72.59,  "lat": 23.03,  "pop2020": 8.05},
    {"name": "Kuala Lumpur",  "lon": 101.69, "lat": 3.14,   "pop2020": 8.21},
    {"name": "Xi'an",         "lon": 108.95, "lat": 34.27,  "pop2020": 8.00},
    {"name": "Hong Kong",     "lon": 114.17, "lat": 22.32,  "pop2020": 7.55},
    {"name": "Dongguan",      "lon": 113.75, "lat": 23.02,  "pop2020": 7.44},
    {"name": "Hangzhou",      "lon": 120.15, "lat": 30.29,  "pop2020": 7.23},
    {"name": "Foshan",        "lon": 113.12, "lat": 23.02,  "pop2020": 7.19},
    {"name": "Shenyang",      "lon": 123.43, "lat": 41.79,  "pop2020": 6.92},
    {"name": "Riyadh",        "lon": 46.72,  "lat": 24.69,  "pop2020": 6.91},
    {"name": "Baghdad",       "lon": 44.36,  "lat": 33.34,  "pop2020": 6.81},
    {"name": "Santiago",      "lon": -70.65, "lat": -33.46, "pop2020": 6.77},
    {"name": "Surat",         "lon": 72.83,  "lat": 21.17,  "pop2020": 6.76},
    {"name": "Madrid",        "lon": -3.70,  "lat": 40.42,  "pop2020": 6.62},
    {"name": "Suzhou",        "lon": 120.62, "lat": 31.32,  "pop2020": 6.60},
    {"name": "Pune",          "lon": 73.86,  "lat": 18.52,  "pop2020": 6.53},
    {"name": "Harbin",        "lon": 126.64, "lat": 45.75,  "pop2020": 6.11},
    {"name": "Houston",       "lon": -95.37, "lat": 29.76,  "pop2020": 6.38},
]

# ─── LOAD GHSL TIF ───────────────────────────────────────────
def load_ghsl(filepath):
    print(f"  Loading {filepath}...")
    with rasterio.open(filepath) as src:
        data = src.read(1).astype(float)
        nodata = src.nodata
        print(f"    Shape: {data.shape}, nodata: {nodata}, raw max: {data.max():.1f}")

    # GHSL nodata is typically -200 or a large negative
    if nodata is not None:
        data[data == nodata] = 0
    data[data < 0] = 0
    data[~np.isfinite(data)] = 0
    return data

def normalize_log(arr):
    """Log-normalize — compresses huge city/rural range."""
    arr = np.log1p(arr)
    # use 99.5th percentile to avoid single outlier pixels dominating
    positives = arr[arr > 0]
    if len(positives) == 0:
        return arr
    vmax = np.percentile(positives, 99.5)
    arr = np.clip(arr / vmax, 0, 1)
    return arr

def compute_growth(a, b):
    """
    Growth rate per cell normalized to 0–1.
    0.0 = strong decline, 0.5 = no change, 1.0 = strong growth.
    Amplified so even modest growth is clearly visible.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        # use relative change, only where there's meaningful population
        rate = np.where(a > 0.02, (b - a) / (a + 1e-4), 0.0)
    # amplify: multiply by 4 so a 25% change fills the full range
    rate = np.clip(rate * 4, -1, 1)
    return ((rate + 1) / 2).astype(float)

def downsample(arr, h, w):
    return resize(arr, (h, w), anti_aliasing=True)

def smooth(arr, sigma=1.2):
    return gaussian_filter(arr, sigma=sigma)

def encode_grid(arr):
    return [[round(float(v), 3) for v in row] for row in arr]

# ─── MAIN ────────────────────────────────────────────────────
print("=" * 55)
print("GHSL Population Processor")
print("=" * 55)

# check which files exist
available = {}
missing   = []
for year, fp in GHSL_FILES.items():
    if os.path.exists(fp):
        available[year] = fp
    else:
        missing.append(year)

print(f"\nFound:   {sorted(available.keys())}")
print(f"Missing: {missing}")
if missing:
    print("  → Missing years will be interpolated from neighbours\n")

if not available:
    raise RuntimeError("No GHSL files found! Check filenames match ghsl_YYYY.tif")

# ─── LOAD & PROCESS AVAILABLE YEARS ──────────────────────────
print("\nLoading and downsampling files...")
raw_downsampled = {}
for year in sorted(available.keys()):
    raw = load_ghsl(available[year])
    ds  = downsample(raw, OUTPUT_H, OUTPUT_W)
    sm  = smooth(ds, sigma=1.2)
    raw_downsampled[year] = sm
    print(f"  {year} ✓  raw max={sm.max():.1f}")

# ─── FILL MISSING YEARS BY INTERPOLATION ─────────────────────
all_years   = sorted(GHSL_FILES.keys())
avail_years = sorted(raw_downsampled.keys())

for year in all_years:
    if year in raw_downsampled:
        continue
    before = [y for y in avail_years if y < year]
    after  = [y for y in avail_years if y > year]
    if before and after:
        y0, y1 = before[-1], after[0]
        t = (year - y0) / (y1 - y0)
        raw_downsampled[year] = raw_downsampled[y0]*(1-t) + raw_downsampled[y1]*t
        print(f"  {year} interpolated from {y0}↔{y1}")
    elif before:
        raw_downsampled[year] = raw_downsampled[before[-1]].copy()
    elif after:
        raw_downsampled[year] = raw_downsampled[after[0]].copy()

# ─── GLOBAL NORMALIZATION — shared scale across ALL years ─────
# This is the key fix: 1975 will be genuinely dimmer than 2025
print("\nComputing global normalization scale...")
all_log = []
for year in all_years:
    log_arr = np.log1p(raw_downsampled[year])
    all_log.append(log_arr)

# use 99.5th percentile of the FINAL year as the global ceiling
# so growth is visible relative to a fixed reference
final_year_log = np.log1p(raw_downsampled[max(avail_years)])
positives = final_year_log[final_year_log > 0]
global_max = np.percentile(positives, 99.5)
print(f"  Global max (log scale): {global_max:.3f}")

processed = {}
for i, year in enumerate(all_years):
    log_arr = all_log[i]
    norm = np.clip(log_arr / global_max, 0, 1)
    processed[year] = norm
    covered = (norm > 0.05).sum() / norm.size * 100
    print(f"  {year}  mean={norm.mean():.4f}  >5%={covered:.1f}% of grid")

# ─── COMPUTE GROWTH RATES ────────────────────────────────────
print("\nComputing growth rates...")
growth = {}
for i in range(len(all_years) - 1):
    y0, y1 = all_years[i], all_years[i+1]
    growth[y0] = compute_growth(processed[y0], processed[y1])
    print(f"  {y0}→{y1} ✓")
growth[all_years[-1]] = growth[all_years[-2]]  # repeat last

# ─── WRITE OUTPUT ─────────────────────────────────────────────
print(f"\nEncoding and writing {OUTPUT_FILE}...")
output = {
    "meta": {
        "width":       OUTPUT_W,
        "height":      OUTPUT_H,
        "years":       all_years,
        "pop_totals":  POP_TOTALS,
        "source":      "GHSL WUP-POP, EU JRC",
        "description": "Log-normalized population density + growth rates",
    },
    "population": {str(y): encode_grid(processed[y]) for y in all_years},
    "growth":     {str(y): encode_grid(growth[y])     for y in all_years},
    "cities":     CITIES,
}

with open(OUTPUT_FILE, 'w') as f:
    json.dump(output, f, separators=(',', ':'))

size_mb = os.path.getsize(OUTPUT_FILE) / 1_000_000
print(f"\n✓ Done!")
print(f"  File:   {OUTPUT_FILE} ({size_mb:.1f} MB)")
print(f"  Grid:   {OUTPUT_W} × {OUTPUT_H}")
print(f"  Years:  {all_years}")
print(f"  Cities: {len(CITIES)}")
print(f"\nDrop population.json into your genArt folder and open population_flow.html")