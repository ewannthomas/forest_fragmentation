"""
spanning_cluster.py — Detect spanning clusters in non-overlapping windows.

For each BLOCK×BLOCK window:
  1. Run cucim CCL on the tile
  2. Extract top/bottom rows and left/right cols of each window
  3. Check if any label ID appears in both opposing edges → spanning
  4. Write 1 (spanning) or 0 (not spanning) to output raster

Usage:  python spanning_cluster.py
Deps:   pip install cupy-cuda12x cucim-cu12 rasterio numpy
"""

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
import cupy as cp
import cucim.skimage.measure as cucim_measure

BLOCK     = 5
TILE_SIZE = 16384


def check_windows_gpu(labels: cp.ndarray, n_out_h: int, n_out_w: int) -> cp.ndarray:

    # (n_out_h, BLOCK, n_out_w, BLOCK) → (n_out_h, n_out_w, BLOCK, BLOCK)
    blocks = labels.reshape(n_out_h, BLOCK, n_out_w, BLOCK).transpose(0, 2, 1, 3)

    # Edge strips — shape (n_out_h, n_out_w, BLOCK)
    top    = blocks[:, :, 0,  :]   # top row    of each window
    bottom = blocks[:, :, -1, :]   # bottom row

    # Result array
    result = cp.zeros((n_out_h, n_out_w), dtype=cp.uint8)

    # Check each window — loop only over window grid (small: e.g. 3276×3276)
    # but all pixel-level work stays on GPU via cp.isin
    # only vertical spanning clusters
    for wy in range(n_out_h):
        for wx in range(n_out_w):
            t = top[wy, wx];    t = t[t > 0]
            b = bottom[wy, wx]; b = b[b > 0]
            if t.size > 0 and b.size > 0 and cp.any(cp.isin(t, b)):
                result[wy, wx] = 1
                continue

    return result


def main():
    t0 = time.time()

    dir_path = Path(__file__).parents[2]
    data_dir = dir_path.joinpath("data/hansen")

    input_path  = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("test_non_overlapping_v2.tif")

    if not input_path.exists():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"GPU: {props['name'].decode()}", flush=True)

    with rasterio.open(input_path) as src:
        W, H      = src.width, src.height
        transform = src.transform
        print(f"Input:  {input_path.name}  ({W}×{H} px)", flush=True)

        out_W = (W + BLOCK - 1) // BLOCK
        out_H = (H + BLOCK - 1) // BLOCK
        print(f"Output: ({out_W}×{out_H} px)", flush=True)

        profile = src.profile.copy()
        profile.update(
            width     = out_W,
            height    = out_H,
            dtype     = rasterio.uint8,
            count     = 1,
            nodata    = 255,
            compress  = "lzw",
            transform = Affine(
                transform.a * BLOCK, transform.b, transform.c,
                transform.d, transform.e * BLOCK, transform.f
            ),
        )

        tile_in  = (TILE_SIZE // BLOCK) * BLOCK
        tile_out = tile_in // BLOCK

        num_tx = (W + tile_in - 1) // tile_in
        num_ty = (H + tile_in - 1) // tile_in
        total  = num_tx * num_ty
        print(f"Tiles:  {total}  (grid={num_tx}×{num_ty}, tile_in={tile_in})", flush=True)

        with rasterio.open(output_path, "w", **profile) as dst:
            done = 0
            for ty in range(num_ty):
                for tx in range(num_tx):

                    ix0 = tx * tile_in;  ix1 = min(ix0 + tile_in, W)
                    iy0 = ty * tile_in;  iy1 = min(iy0 + tile_in, H)
                    iw  = ix1 - ix0;     ih  = iy1 - iy0


                    ox0 = tx * tile_out; oy0 = ty * tile_out

                    data  = src.read(1, window=Window(ix0, iy0, iw, ih))
                    g     = cp.asarray(data, dtype=cp.int16);  del data

                    # Pad to multiple of BLOCK with 0
                    Hp    = ((ih + BLOCK - 1) // BLOCK) * BLOCK
                    Wp    = ((iw + BLOCK - 1) // BLOCK) * BLOCK
                    g_pad = cp.pad(g, ((0, Hp - ih), (0, Wp - iw)),
                                   mode='constant', constant_values=0)
                
                    del g

                    n_out_h = Hp // BLOCK
                    n_out_w = Wp // BLOCK

                    # Step 1: CCL on binary mask
                    binary = (g_pad == 1)
                    labels = cucim_measure.label(binary, connectivity=1).astype(cp.int32)
                    del binary, g_pad

                    # Steps 2-4: extract edges, check intersection, write result
                    result_gpu = check_windows_gpu(labels, n_out_h, n_out_w)
                    del labels

                    # Crop padding-induced extra windows
                    actual_h = (ih + BLOCK - 1) // BLOCK
                    actual_w = (iw + BLOCK - 1) // BLOCK
                    result_gpu = result_gpu[:actual_h, :actual_w]

                    dst.write(cp.asnumpy(result_gpu), 1,
                              window=Window(ox0, oy0, actual_w, actual_h))
                    del result_gpu

                    done += 1
                    if done % 5 == 0 or done == total:
                        free = cp.cuda.runtime.memGetInfo()[0] / 1e9
                        print(f"  {done}/{total} tiles  (gpu free: {free:.1f} GB)",
                              flush=True)

    elapsed = time.time() - t0
    print(f"Output: {output_path}")
    print(f"Done in {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":
    main()