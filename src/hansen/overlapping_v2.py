import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import cupy as cp

BLOCK = 5
TILE_SIZE = 10
HALF = BLOCK // 2


_SPANNING_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__
void spanning5x5(
    const unsigned char *padded_image, // padded input, width = padded_width
    unsigned char *output,             // core-sized output, width = out_width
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
    // Load BLOCK×BLOCK window directly from the padded array.
    // No bounds check — the padding already guarantees these
    // positions exist.
    //---------------------------------------------------------

    unsigned char window[25];

    for (int dr = 0; dr < block_size; dr++)
    {
        for (int dc = 0; dc < block_size; dc++)
        {
            int yy = i + dr;
            int xx = j + dc;
            unsigned char value = padded_image[yy * padded_width + xx];
            window[dr * block_size + dc] = (value == 1);
        }
    }

    //---------------------------------------------------------
    // Connected-component search (DFS, confined to window)
    //---------------------------------------------------------

    bool visited[25];

    #pragma unroll
    for (int k = 0; k < 25; k++)
        visited[k] = false;

    int stack[25];

    for (int start = 0; start < block_size * block_size; start++)
    {
        if (!window[start] || visited[start])
            continue;

        bool touchesTop = false;
        bool touchesBottom = false;

        int sp = 0;
        stack[sp++] = start;
        visited[start] = true;

        while (sp > 0)
        {
            int p = stack[--sp];
            int r = p / block_size;
            int c = p % block_size;

            if (r == 0)
                touchesTop = true;
            if (r == block_size - 1)
                touchesBottom = true;

            const int dr[4] = {-1, 1, 0, 0};
            const int dc[4] = {0, 0, -1, 1};

            for (int k = 0; k < 4; k++)
            {
                int rr = r + dr[k];
                int cc = c + dc[k];

                if (rr < 0 || rr >= block_size)
                    continue;
                if (cc < 0 || cc >= block_size)
                    continue;

                int q = rr * block_size + cc;
                if (!window[q] || visited[q])
                    continue;

                visited[q] = true;
                stack[sp++] = q;
            }
        }

        if (touchesTop && touchesBottom)
        {
            output[i * out_width + j] = 1;
            return;
        }
    }

    output[i * out_width + j] = 0;
}
""",
    "spanning5x5",
)

_THREADS = 16


def check_spanning_gpu(binary_padded: cp.ndarray, out_h: int, out_w: int) -> cp.ndarray:
    padded_width = binary_padded.shape[1]
    result = cp.zeros((out_h, out_w), dtype=cp.uint8)

    grid_x = (out_w + _THREADS - 1) // _THREADS
    grid_y = (out_h + _THREADS - 1) // _THREADS

    _SPANNING_KERNEL(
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

    input_path = data_dir.joinpath("test.tif")
    output_path = data_dir.joinpath("test_overlapping_v2.tif")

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

                    # if done == 4:
                    #     print(g)

                    # Binary mask for the DFS kernel — no CCL pre-pass needed,
                    # the kernel finds connected components itself, per window.
                    binary = (g == 1).astype(cp.uint8)
                    del g

                    # Spanning check
                    result = check_spanning_gpu(binary, out_h, out_w)
                    del binary

                    result[nodata_mask] = cp.uint8(255)
                    del nodata_mask
                    # if done == 4:
                    #     print(cx0, cx1, cy0, cy1)
                    #     print(result)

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