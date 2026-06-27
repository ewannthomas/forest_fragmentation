import numpy as np
import rasterio
from rasterio.windows import Window
from multiprocessing import Pool, current_process
import time
from pathlib import Path
import reproj
import psutil
import os
from itertools import islice

# def mem_report():
#     proc = psutil.Process(os.getpid())
#     print(f"RSS: {proc.memory_info().rss / 1e9:.2f} GB", flush=True)

def batched(iterable, n):
    it = iter(iterable)
    while batch := list(islice(it, n)):
        yield batch

# =============================
# PATH GENERTAOR
# =============================

# define output path relative to this script's location
def get_dir_paths(PIXEL_RESOLUTION, THRESHOLD):
    dir_path = Path(__file__).parents[3]
    holding_dir = dir_path.joinpath(f"data/fragA/{PIXEL_RESOLUTION}/{THRESHOLD}")

    # Ensure holding directory exists
    holding_dir.mkdir(parents=True, exist_ok=True)  
    output_raster = holding_dir.joinpath(f"deforested_{PIXEL_RESOLUTION}.tiff")
    return output_raster


# =============================
# BLOCK GENERATOR
# =============================

def generate_block(args):
    x, y, cols, rows, threshold, seed = args
    np.random.seed(seed)
    # At or Below threshold → 0 (forested)
    # Above threshold → 1 (deforested/nodata)
    block = (np.random.uniform(0, 1, (rows, cols)) <= threshold).astype(np.uint8)
    return block, x, y, cols, rows


# =============================
# MAIN
# =============================

def main(BLOCK_SIZE, NUM_WORKERS, PIXEL_RESOLUTION, THRESHOLD):

    # THRESHOLD <= 0.10    # 10% deforest (1), 90% forest (0)

    start_time = time.time()
    print("################################################################################")
    print(f"Generating deforested raster with threshold: {THRESHOLD}...")
    OUTPUT_RASTER = get_dir_paths(PIXEL_RESOLUTION, THRESHOLD)
    WIDTH, HEIGHT, DST_CRS, DST_TRANSFORM = reproj.main(PIXEL_RESOLUTION)


    # ---- Build transform directly in 6933 space ----

    profile = {
        "driver": "GTiff",
        "dtype": np.uint8,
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

    # ---- Generate tasks ----
    tasks = []
    seed = 0
    for y in range(0, HEIGHT, BLOCK_SIZE):
        for x in range(0, WIDTH, BLOCK_SIZE):
            cols = min(BLOCK_SIZE, WIDTH - x)
            rows = min(BLOCK_SIZE, HEIGHT - y)
            tasks.append((x, y, cols, rows, THRESHOLD, seed))
            seed += 1

    total_blocks = len(tasks)

    # ---- Generate blocks in parallel, write serially ----
    print(f"Total blocks: {total_blocks}")

    with rasterio.open(OUTPUT_RASTER, "w", **profile) as dst:
        with Pool(NUM_WORKERS) as pool:
            for batch in batched(tasks, NUM_WORKERS):  # only NUM_WORKERS blocks in flight at once
                results = pool.map(generate_block, batch)
                for block, x, y, cols, rows in results:
                    dst.write(block, 1, window=Window(x, y, cols, rows))
                    # if i % 10 == 0:
                    #     print(f"Block {i}/{total_blocks} ({100 * i // total_blocks}%)")
    
    end_time = time.time()
    elapsed = end_time - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print(f"Deforested TIFF: {OUTPUT_RASTER}")
    print(f"Deforestation generation execution time: {minutes}m {seconds}s")


if __name__ == "__main__":
    main()