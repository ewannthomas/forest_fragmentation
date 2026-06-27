"""
moving_window_ratio.py — 3×3 moving window ratio raster.

For each pixel, computes the ratio of pixels == 1 in its 3×3 neighbourhood
and writes that value to the output raster.

Usage
-----
    python moving_window_ratio.py <input.tif> <output.tif>

Dependencies
------------
    pip install cupy-cuda12x rasterio numpy
"""

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import cupy as cp
import cupyx.scipy.ndimage as cpnd


def main():
    t0 = time.time()

    dir_path = Path(__file__).parents[2]
    data_dir = dir_path.joinpath("data/hansen")

    input_path  = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("test_uf.tif")


    props = cp.cuda.runtime.getDeviceProperties(0)
    cp.get_default_memory_pool().free_all_blocks()
    print(f"GPU: {props['name'].decode()}", flush=True)

    with rasterio.open(input_path) as src:
        print(f"Input:  {input_path.name}  ({src.width}×{src.height} px)", flush=True)
        data    = src.read(1)
        profile = src.profile.copy()
        profile.update(dtype=rasterio.uint8, count=1, compress="lzw")

    # # 255 = nodata. Build valid mask first.
    # g_data  = cp.asarray(data, dtype=cp.uint8);  del data
    # nodata  = g_data == 255
 
    # # Binary mask: 1.0 where pixel == 1, 0.0 where pixel == 0 or nodata
    # g_masked = cp.where(nodata, cp.uint8(0.0), g_data)
    # del g_data

    # # uniform_filter on binary array = ratio of 1s in the 3×3 window
    # ratio = cpnd.uniform_filter(g_masked, size=3, mode='reflect')
    # del g_masked

    # # Restore nodata pixels to -9999 in output
    # ratio[nodata] = cp.float32(-9999.0)
    # del nodata

    # 255 = nodata, 1 = forest, 241 = non-forest
    g_data = cp.asarray(data, dtype=cp.uint8);  del data
    nodata = g_data == 255

    # Treat nodata as 0 for the filter, then restore after
    g_masked = cp.where(nodata, cp.float32(0.0), (g_data == 1).astype(cp.float32))
    del g_data

    ratio = cpnd.uniform_filter(g_masked, size=3, mode='reflect')
    del g_masked

    ratio[nodata] = cp.float32(-9999.0)
    del nodata

    profile.update(nodata=-9999.0, dtype=rasterio.float32)

    result = cp.asnumpy(ratio.astype(cp.float32))
    del ratio
    free = cp.cuda.runtime.memGetInfo()[0] / 1e9
    print(f"(gpu free: {free:.1f} GB)", flush=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(result, 1)

    elapsed = time.time() - t0
    print(f"Output: {output_path}")
    print(f"Done in {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":

    main()