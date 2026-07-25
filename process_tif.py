import rasterio
import numpy as np
import json

# Load the GeoTIFF
with rasterio.open('iceland.tif') as src:
    elevation = src.read(1).astype(float)

# Replace no-data values with 0
elevation[elevation < -1000] = 0

# Normalize to 0-1
elevation_min = elevation.min()
elevation_max = elevation.max()
normalized = (elevation - elevation_min) / (elevation_max - elevation_min)

# Downsample to 512x512
from skimage.transform import resize
downsampled = resize(normalized, (512, 512), anti_aliasing=True)

# Round to 4 decimal places to keep file size manageable
grid = downsampled.tolist()
grid = [[round(val, 4) for val in row] for row in grid]

# Export as JSON
with open('iceland.json', 'w') as f:
    json.dump(grid, f)

print(f"Done! Elevation range: {elevation_min:.0f}m to {elevation_max:.0f}m")
print(f"Grid size: {len(grid)}x{len(grid[0])}")