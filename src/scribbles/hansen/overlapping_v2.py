import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import cupy as cp
import cucim.skimage.measure as cucim_measure

BLOCK = 5
TILE_SIZE = 10
HALF = BLOCK // 2


_SPANNING_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__
void spanning_kernel(
    const int* __restrict__ labels,     // padded CCL array, width = W_pad
    unsigned char* __restrict__ result, // output, shape (out_h, out_w)
    int out_h,
    int out_w,
    int W_pad,
    int block_size,
    int half
) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int i = blockDim.y * blockIdx.y + threadIdx.y;

    if (i >= out_h || j >= out_w) return;

    // In the padded array, pixel (i,j) sits at (i+half, j+half).
    // Window top-left is at (i, j) in padded coords.
    int row_top = i;
    int row_bot = i + block_size - 1;
    int col0    = j;

    // Check each label in top row against every label in bottom row
    for (int k = 0; k < block_size; k++) {
        int top_label = labels[row_top * W_pad + col0 + k];
        if (top_label == 0) continue;

        for (int m = 0; m < block_size; m++) {
            if (labels[row_bot * W_pad + col0 + m] == top_label) {
                result[i * out_w + j] = 1;
                return;
            }
        }
    }
    // No vertical spanning cluster — result stays 0
}
""",
    "spanning_kernel",
)

_THREADS = 16


def check_spanning_gpu(labels: cp.ndarray, out_h: int, out_w: int, done) -> cp.ndarray:
    W_pad = labels.shape[1]
    result = cp.zeros((out_h, out_w), dtype=cp.uint8)

    grid_x = (out_w + _THREADS - 1) // _THREADS
    grid_y = (out_h + _THREADS - 1) // _THREADS

    _SPANNING_KERNEL(
        (grid_x, grid_y),
        (_THREADS, _THREADS),
        (
            labels,
            result,
            np.int32(out_h),
            np.int32(out_w),
            np.int32(W_pad),
            np.int32(BLOCK),
            np.int32(HALF),
        ),
    )
    cp.cuda.Stream.null.synchronize()
    if done == 4:
        print(result)
    return result


def main():
    t0 = time.time()

    dir_path = Path(__file__).parents[2]
    data_dir = dir_path.joinpath("data/hansen")

    input_path = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("new.tif")

    if not input_path.exists():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"GPU: {props['name'].decode()}", flush=True)

    with rasterio.open(input_path) as src:
        W, H = src.width, src.height
        print(f"Input:  {input_path.name}  ({W}×{H} px)", flush=True)

        profile = src.profile.copy()
        profile.update(dtype=rasterio.uint8, count=1, nodata=255, compress="lzw")

        num_tx = (W + TILE_SIZE - 1) // TILE_SIZE
        num_ty = (H + TILE_SIZE - 1) // TILE_SIZE
        total = num_tx * num_ty
        print(
            f"Tiles:  {total}  (grid={num_tx}×{num_ty}, tile={TILE_SIZE})", flush=True
        )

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

                    # Pad only where the tile actually touches the raster edge —
                    # interior tiles already have HALF real neighbour pixels
                    # from the extended read, so no padding is needed there.
                    pad_top = HALF if cy0 == 0 else 0
                    pad_left = HALF if cx0 == 0 else 0
                    pad_bot = HALF if cy1 == H else 0
                    pad_right = HALF if cx1 == W else 0

                    if pad_top or pad_bot or pad_left or pad_right:
                        g = cp.pad(
                            g,
                            ((pad_top, pad_bot), (pad_left, pad_right)),
                            mode="constant",
                            constant_values=0,
                        )

                    nodata_mask = g[HALF : HALF + out_h, HALF : HALF + out_w] == 255

                    if done == 4:
                        print(g)

                    # CCL on full padded region
                    labels = cucim_measure.label(g, connectivity=1).astype(cp.int32)
                    del g
                    if done == 4:
                        print(labels)

                    # Spanning check
                    result = check_spanning_gpu(labels, out_h, out_w, done)
                    del labels

                    result[nodata_mask] = cp.uint8(255)
                    del nodata_mask
                    if done == 4:
                        print(cx0, cx1, cy0, cy1)
                        print(result)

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
