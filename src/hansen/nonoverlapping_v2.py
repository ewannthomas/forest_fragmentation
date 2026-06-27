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
TILE_SIZE = 10


_SPANNING_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__
void spanning_nonoverlap(
    const unsigned char *padded_image,
    unsigned char *output,
    int out_width,     // number of blocks horizontally
    int out_height,    // number of blocks vertically
    int padded_width,  // pixel width of padded_image
    int block_size)
{
    int bj = blockIdx.x * blockDim.x + threadIdx.x;  // block column index
    int bi = blockIdx.y * blockDim.y + threadIdx.y;  // block row index

    if (bi >= out_height || bj >= out_width)
        return;

    // Top-left pixel of this block in the padded array
    int y_start = bi * block_size;
    int x_start = bj * block_size;

    //---------------------------------------------------------
    // Load BLOCK×BLOCK window from the non-overlapping block
    //---------------------------------------------------------

    unsigned char window[25];

    for (int dr = 0; dr < block_size; dr++)
    {
        for (int dc = 0; dc < block_size; dc++)
        {
            int yy = y_start + dr;
            int xx = x_start + dc;
            unsigned char value = padded_image[yy * padded_width + xx];
            window[dr * block_size + dc] = (value == 1);
        }
    }

    //---------------------------------------------------------
    // DFS spanning check — identical to overlapping version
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

        bool touchesTop    = false;
        bool touchesBottom = false;

        int sp = 0;
        stack[sp++] = start;
        visited[start] = true;

        while (sp > 0)
        {
            int p = stack[--sp];
            int r = p / block_size;
            int c = p % block_size;

            if (r == 0)              touchesTop    = true;
            if (r == block_size - 1) touchesBottom = true;

            const int dr[4] = {-1, 1, 0, 0};
            const int dc[4] = { 0, 0,-1, 1};

            for (int k = 0; k < 4; k++)
            {
                int rr = r + dr[k];
                int cc = c + dc[k];

                if (rr < 0 || rr >= block_size) continue;
                if (cc < 0 || cc >= block_size) continue;

                int q = rr * block_size + cc;
                if (!window[q] || visited[q]) continue;

                visited[q] = true;
                stack[sp++] = q;
            }
        }

        if (touchesTop && touchesBottom)
        {
            output[bi * out_width + bj] = 1;
            return;
        }
    }

    output[bi * out_width + bj] = 0;
}
""",
    "spanning_nonoverlap",
)

_THREADS = 16


def check_spanning_gpu(binary_padded: cp.ndarray, out_h: int, out_w: int) -> cp.ndarray:
    padded_width = binary_padded.shape[1]
    result = cp.zeros((out_h, out_w), dtype=cp.uint8)

    # Launch grid at block resolution, not pixel resolution
    grid_x = (out_w + _THREADS - 1) // _THREADS
    grid_y = (out_h + _THREADS - 1) // _THREADS

    _SPANNING_KERNEL(
        (grid_x, grid_y),
        (_THREADS, _THREADS),
        (binary_padded, 
         result,
        np.int32(out_w), 
        np.int32(out_h),
        np.int32(padded_width),    
        np.int32(BLOCK))
    )
    cp.cuda.Stream.null.synchronize()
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
                    del g_pad

                    # Steps 2-4: extract edges, check intersection, write result
                    result_gpu = check_spanning_gpu(binary, n_out_h, n_out_w)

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