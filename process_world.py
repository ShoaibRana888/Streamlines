import rasterio
import numpy as np
import json
from skimage.transform import resize

print("Loading ETOPO1...")
with rasterio.open('ETOPO1.tif') as src:
    elevation = src.read(1).astype(float)
    print(f"Raw size: {elevation.shape}")
    print(f"Elevation range: {elevation.min():.0f}m to {elevation.max():.0f}m")

# Separate ocean and land for better normalization
ocean_mask = elevation < 0
land_mask  = elevation >= 0

# Normalize land and ocean independently
# so both have full visual range (otherwise ocean detail gets crushed)
normalized = np.zeros_like(elevation)

if ocean_mask.any():
    o = elevation[ocean_mask]
    normalized[ocean_mask] = (o - o.min()) / (o.max() - o.min()) * 0.45  # ocean = 0.0–0.45

if land_mask.any():
    l = elevation[land_mask]
    normalized[land_mask]  = 0.5 + (l - l.min()) / (l.max() - l.min()) * 0.5  # land = 0.5–1.0

# Downsample to 512x512
print("Downsampling to 512x1024...")
downsampled = resize(normalized, (512, 1024), anti_aliasing=True)

grid = [[round(float(v), 4) for v in row] for row in downsampled]

with open('world.json', 'w') as f:
    json.dump(grid, f)

print("Done! Saved world.json")
print(f"Value range: {downsampled.min():.3f} to {downsampled.max():.3f}")
print("Ocean = 0.0–0.45, Land = 0.5–1.0")