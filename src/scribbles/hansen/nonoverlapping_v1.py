

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
import cupy as cp

BLOCK     = 5
TILE_SIZE = 32768   # in input pixels; reduce if OOM


def main():
    t0 = time.time()

    dir_path = Path(__file__).parents[2]
    data_dir = dir_path.joinpath("data/hansen")

    input_path  = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("test_nonoverlapping_v1.tif")

    if not input_path.exists():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"GPU: {props['name'].decode()}", flush=True)

    with rasterio.open(input_path) as src:
        W, H         = src.width, src.height
        transform    = src.transform
        print(f"Input:  {input_path.name}  ({W}×{H} px)", flush=True)

        # Output dimensions — ceil so all input pixels are covered
        out_W = (W + BLOCK - 1) // BLOCK
        out_H = (H + BLOCK - 1) // BLOCK
        print(f"Output: ({out_W}×{out_H} px)", flush=True)

        profile = src.profile.copy()
        profile.update(
            width     = out_W,
            height    = out_H,
            dtype     = rasterio.float32,
            count     = 1,
            nodata    = -9999.0,
            compress  = "lzw",
            transform = Affine(
                transform.a * BLOCK, transform.b, transform.c,
                transform.d, transform.e * BLOCK, transform.f
            ),
        )

        # Tile the INPUT in multiples of BLOCK so output tiles are clean integers
        # TILE_SIZE must be a multiple of BLOCK
        tile_in  = (TILE_SIZE // BLOCK) * BLOCK   # input pixels per tile (multiple of BLOCK)
        tile_out = tile_in // BLOCK                # output pixels per tile

        num_tx = (W + tile_in - 1) // tile_in
        num_ty = (H + tile_in - 1) // tile_in
        total  = num_tx * num_ty
        print(f"Tiles:  {total}  (grid={num_tx}×{num_ty}, tile_in={tile_in})", flush=True)

        with rasterio.open(output_path, "w", **profile) as dst:
            done = 0
            for ty in range(num_ty):
                for tx in range(num_tx):

                    # Input tile bounds
                    ix0 = tx * tile_in;   ix1 = min(ix0 + tile_in, W)
                    iy0 = ty * tile_in;   iy1 = min(iy0 + tile_in, H)
                    iw  = ix1 - ix0
                    ih  = iy1 - iy0

                    # Output tile bounds
                    ox0 = tx * tile_out;  ox1 = ox0 + (iw + BLOCK - 1) // BLOCK
                    oy0 = ty * tile_out;  oy1 = oy0 + (ih + BLOCK - 1) // BLOCK

                    # Read input tile
                    data = src.read(1, window=Window(ix0, iy0, iw, ih))
                    g    = cp.asarray(data, dtype=cp.float32);  del data

                    # Pad to multiple of BLOCK with zeros
                    Hp   = ((ih + BLOCK - 1) // BLOCK) * BLOCK
                    Wp   = ((iw + BLOCK - 1) // BLOCK) * BLOCK
                    g_pad = cp.pad(g, ((0, Hp - ih), (0, Wp - iw)),
                                   mode='constant', constant_values=0)
                    del g

                    # Fraction of pixels == 1 in each BLOCK×BLOCK window
                    binary = (g_pad == 1).astype(cp.float32)

                    del g_pad
                    coarse = binary.reshape(
                        Hp // BLOCK, BLOCK,
                        Wp // BLOCK, BLOCK
                    ).sum(axis=(1, 3)) / (BLOCK * BLOCK)
                    del binary

                    result = cp.asnumpy(coarse.astype(cp.float32))
                    del coarse

                    dst.write(result, 1,
                              window=Window(ox0, oy0, ox1 - ox0, oy1 - oy0))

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