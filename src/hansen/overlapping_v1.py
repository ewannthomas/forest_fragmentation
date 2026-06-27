import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import cupy as cp

TILE_SIZE = 20   # reduce if you still OOM
BLOCK = 5
HALF  = BLOCK // 2   # = 2 for BLOCK=5 — radius of centred window

_FRACTION_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__
void window_fraction(
    const unsigned char *padded_image, // padded input, width = padded_width
    float *output,                     // core-sized output, width = out_width
    int out_width,
    int out_height,
    int padded_width,
    int block_size)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x; // core column
    int i = blockIdx.y * blockDim.y + threadIdx.y; // core row

    if (i >= out_height || j >= out_width)
        return;

    //---------------------------------------------------------
    // Load BLOCK×BLOCK window directly from the padded array
    // and accumulate the count of 1-pixels as we go — no need
    // to store the window itself.
    //---------------------------------------------------------

    int count = 0;

    for (int dr = 0; dr < block_size; dr++)
    {
        for (int dc = 0; dc < block_size; dc++)
        {
            int yy = i + dr;
            int xx = j + dc;
            unsigned char value = padded_image[yy * padded_width + xx];
            count += (value == 1) ? 1 : 0;
        }
    }

    output[i * out_width + j] = (float)count / (float)(block_size * block_size);
}
""",
    "window_fraction",
)

_THREADS = 16


def check_fraction_gpu(binary_padded: cp.ndarray, out_h: int, out_w: int) -> cp.ndarray:
    padded_width = binary_padded.shape[1]
    result = cp.zeros((out_h, out_w), dtype=cp.float32)

    grid_x = (out_w + _THREADS - 1) // _THREADS
    grid_y = (out_h + _THREADS - 1) // _THREADS

    _FRACTION_KERNEL(
        (grid_x, grid_y),
        (_THREADS, _THREADS),
        (
            binary_padded,
            result,
            np.int32(out_w),       # out_width  — matches kernel param order
            np.int32(out_h),       # out_height — matches kernel param order
            np.int32(padded_width),
            np.int32(BLOCK),
        ),
    )
    cp.cuda.Stream.null.synchronize()
    return result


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
            nodata   = 255,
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

                    # Core output region
                    cx0 = tx * TILE_SIZE
                    cx1 = min(cx0 + TILE_SIZE, W)
                    cy0 = ty * TILE_SIZE
                    cy1 = min(cy0 + TILE_SIZE, H)
                    out_w = cx1 - cx0
                    out_h = cy1 - cy0

                    # Extended read: HALF extra on all four sides
                    ex0 = max(0, cx0 - HALF)
                    ex1 = min(W, cx1 + HALF)
                    ey0 = max(0, cy0 - HALF)
                    ey1 = min(H, cy1 + HALF)

                    data = src.read(1, window=Window(ex0, ey0, ex1 - ex0, ey1 - ey0))

                    g = cp.asarray(data, dtype=cp.int16)
                    del data

                    # Pad based on the ACTUAL shortfall between what was read
                    # and what's needed — not a "is this the edge tile" check.
                    # A position-only check misses tiles that are near (but not
                    # exactly at) the raster edge when TILE_SIZE doesn't evenly
                    # divide the raster width/height, causing out-of-bounds
                    # reads in the kernel for those tiles.
                    pad_top   = max(0, HALF - (cy0 - ey0))
                    pad_left  = max(0, HALF - (cx0 - ex0))
                    pad_bot   = max(0, HALF - (ey1 - cy1))
                    pad_right = max(0, HALF - (ex1 - cx1))

                    if pad_top or pad_bot or pad_left or pad_right:
                        g = cp.pad(
                            g,
                            ((pad_top, pad_bot), (pad_left, pad_right)),
                            mode="constant",
                            constant_values=0,
                        )


                    nodata_mask = g[HALF : HALF + out_h, HALF : HALF + out_w] == 255

                    binary = (g == 1).astype(cp.uint8)
                    del g

                    # Fraction-of-1s check
                    result = check_fraction_gpu(binary, out_h, out_w)
                    del binary

                    result[nodata_mask] = cp.float32(255)
                    del nodata_mask

                    dst.write(
                        cp.asnumpy(result), 1, window=Window(cx0, cy0, out_w, out_h)
                    )
                    del result

                    done += 1
                    if done % 5 == 0 or done == total:
                        free = cp.cuda.runtime.memGetInfo()[0] / 1e9
                        print(
                            f"  {done}/{total} tiles  (gpu free: {free:.1f} GB)",
                            flush=True,
                        )

    elapsed = time.time() - t0
    print(f"Output: {output_path}")
    print(f"Done in {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":
    main()