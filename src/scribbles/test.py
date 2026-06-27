import cupy as cp
import time
import numpy as np
import rasterio
from rasterio.windows import Window
import reproj

rng = cp.random.default_rng(seed=42)

OUTPUT_RASTER = "deforested_raster.tif"
# =============================
# MAIN
# =============================

def main(BLOCK_SIZE, PIXEL_RESOLUTION, THRESHOLD):
    start_time = time.time()
    
    # Get dimensions
    WIDTH, HEIGHT, DST_CRS, DST_TRANSFORM = reproj.main(PIXEL_RESOLUTION)
    
    profile = {
        "driver": "GTiff",
        "dtype": cp.uint8,
        "width": WIDTH,
        "height": HEIGHT,
        "count": 1,
        "crs": DST_CRS,
        "transform": DST_TRANSFORM,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": BLOCK_SIZE,
        "blockysize": BLOCK_SIZE,
        "bigtiff": "YES",
        "nodata": 1,
    }
    
    # Generate tasks (same as numpy version)
    tasks = []
    for y in range(0, HEIGHT, BLOCK_SIZE):
        for x in range(0, WIDTH, BLOCK_SIZE):
            cols = min(BLOCK_SIZE, WIDTH - x)
            rows = min(BLOCK_SIZE, HEIGHT - y)
            tasks.append((x, y, cols, rows))
    
    with rasterio.open(OUTPUT_RASTER, "w", **profile) as dst:
        for x, y, cols, rows in tasks:  # Fixed unpacking
            # Generate random block on GPU
            block = (rng.uniform(0, 1, (rows, cols)) <= THRESHOLD).astype(cp.uint8)
            # Transfer to CPU and write
            dst.write(cp.asnumpy(block), 1, window=Window(x, y, cols, rows))
    
    end_time = time.time()
    elapsed = end_time - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"Deforestation generation execution time: {minutes}m {seconds}s")

if __name__ == "__main__":
    main(8192, 30, 0.50)