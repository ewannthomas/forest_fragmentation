

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import cupy as cp
import cupyx.scipy.ndimage as cpnd

TILE_SIZE = 32768   # reduce if you still OOM
BLOCK_SIZE = 5
HALF      = BLOCK_SIZE // 2   # = 2 for BLOCK=5 — radius of centred window



def main():
    t0 = time.time()

    dir_path = Path(__file__).parents[2]
    data_dir = dir_path.joinpath("data/hansen")

    input_path  = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("test_overlapping_v1.tif")


    if not input_path.exists():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"GPU: {props['name'].decode()}", flush=True)

    with rasterio.open(input_path) as src:
        W, H = src.width, src.height
        print(f"Input:  {input_path.name}  ({W}×{H} px)", flush=True)

        profile = src.profile.copy()
        profile.update(
            dtype    = rasterio.float32,
            count    = 1,
            nodata   = -9999.0,
            compress = "lzw",
        )

        num_tx = (W + TILE_SIZE - 1) // TILE_SIZE
        num_ty = (H + TILE_SIZE - 1) // TILE_SIZE
        total  = num_tx * num_ty
        print(f"Tiles:  {total}  (grid={num_tx}×{num_ty}, tile={TILE_SIZE})", flush=True)

        with rasterio.open(output_path, "w", **profile) as dst:
            done = 0
            for ty in range(num_ty):
                for tx in range(num_tx):

                    # Core region — what we write out
                    cx0 = tx * TILE_SIZE;  cx1 = min(cx0 + TILE_SIZE, W)
                    cy0 = ty * TILE_SIZE;  cy1 = min(cy0 + TILE_SIZE, H)
                    out_w = cx1 - cx0
                    out_h = cy1 - cy0

                    # Extended read: HALF extra on all four sides
                    ex0 = max(0, cx0 - HALF);  ex1 = min(W, cx1 + HALF)
                    ey0 = max(0, cy0 - HALF);  ey1 = min(H, cy1 + HALF)
                    
                    data = src.read(1, window=Window(ex0, ey0, ex1-ex0, ey1-ey0))
                    
                    # data = src.read(1, window=Window(cx0, cy0, cx1-cx0, cy1-cy0))

                    g      = cp.asarray(data);  del data

                    nodata_mask = g == 255

                    # 1.0 where pixel==1, 0.0 everywhere else (including nodata)
                    g_mask = cp.where(nodata_mask, cp.float32(0.0), (g == 1).astype(cp.float32))
                    del g

                    ratio = cpnd.uniform_filter(g_mask, size=BLOCK_SIZE, mode='constant', cval=0.0)
                    del g_mask

                    # Stamp nodata back
                    ratio[nodata_mask] = cp.float32(-9999.0)
                    del nodata_mask

                    dst.write(cp.asnumpy(ratio), 1,
                              window=Window(cx0, cy0, out_w, out_h))
                    del ratio

                    done += 1
                    if done % 5 == 0 or done == total:
                        free = cp.cuda.runtime.memGetInfo()[0] / 1e9
                        print(f"  {done}/{total} tiles  (gpu free: {free:.1f} GB)", flush=True)

    elapsed = time.time() - t0
    print(f"Output: {output_path}")
    print(f"Done in {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":
    main()