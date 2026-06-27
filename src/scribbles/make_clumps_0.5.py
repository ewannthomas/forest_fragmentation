import numpy as np
import rasterio
import time
import json
from rasterio.windows import Window
from skimage.measure import label
from multiprocessing import Pool
from pathlib import Path
import psutil
import os

# define directory paths relative to this script's location
def get_dir_paths(pixel_resolution, threshold):
    dir_path = Path(__file__).parents[3]
    holding_dir = dir_path.joinpath(f"data/fragA/{pixel_resolution}/{threshold}/")
    input_raster = holding_dir.joinpath(f"deforested_{pixel_resolution}.tiff")

    temp_dir = holding_dir.joinpath(f"frag_tiles")
    temp_dir.mkdir(parents=True, exist_ok=True)

    results_dir = dir_path.joinpath(f"data/results/fragA/{pixel_resolution}")
    results_dir.mkdir(parents=True, exist_ok=True)

    output_json = results_dir.joinpath(f"df_{threshold}.json")

    return input_raster, temp_dir, output_json


# =============================
# HELPERS
# =============================

def mem_report(label=""):
    proc = psutil.Process(os.getpid())
    print(f"[MEM{' ' + label if label else ''}] RSS: {proc.memory_info().rss / 1e9:.2f} GB", flush=True)


# =============================
# UNION FIND
# Iterative find with path compression
# =============================

class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        root = x
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(x, x) != root:
            self.parent[x], x = root, self.parent.get(x, x)
        return root

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# =============================
# PHASE 1 — TILE PROCESSOR
# =============================

def process_tile(args):
    tile_id, x, y, pixel_resolution, tile_size, threshold, temp_dir = args
    temp_dir = Path(temp_dir)

    INPUT_RASTER, _, _ = get_dir_paths(pixel_resolution, threshold)


    with rasterio.open(INPUT_RASTER) as src:
        raster_width  = src.width
        raster_height = src.height

        # Read with 1 pixel overlap on all sides for boundary detection
        x0 = max(0, x - 1)
        y0 = max(0, y - 1)
        x1 = min(raster_width,  x + tile_size + 1)
        y1 = min(raster_height, y + tile_size + 1)

        window = Window(x0, y0, x1 - x0, y1 - y0)
        data   = src.read(1, window=window)

    # Core region within the padded chunk
    cx0 = x - x0
    cy0 = y - y0
    cx1 = cx0 + min(tile_size, raster_width  - x)
    cy1 = cy0 + min(tile_size, raster_height - y)

    # Forest mask — value 0 = forest
    mask_chunk   = (data == 0)
    local_labels = label(mask_chunk, connectivity=1).astype(np.int64)

    if local_labels.max() == 0:
        np.save(temp_dir / f"tile_{tile_id}.npy", np.array([-1], dtype=np.int64))
        return tile_id, 0

    ph, pw = local_labels.shape

    # Composite ID: tile_id in upper 32 bits, local label in lower 32 bits
    composite = np.where(
        local_labels > 0,
        (np.int64(tile_id) << 32) | local_labels,
        np.int64(0)
    )

    # Core region
    core_composite = composite[cy0:cy1, cx0:cx1]
    core_labels    = local_labels[cy0:cy1, cx0:cx1]

    # ---- AREA ----
    ids, counts = np.unique(
        core_composite[core_composite > 0],
        return_counts=True
    )

    # ---- PERIMETER via 4-connected boundary check (core only) ----
    is_forest   = core_labels > 0
    is_boundary = np.zeros(core_labels.shape, dtype=bool)

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny0, ny1 = cy0 + dy, cy1 + dy
        nx0, nx1 = cx0 + dx, cx1 + dx

        src_y0 = max(0, ny0); src_y1 = min(ph, ny1)
        src_x0 = max(0, nx0); src_x1 = min(pw, nx1)

        nb = np.zeros_like(core_labels)
        if src_y1 > src_y0 and src_x1 > src_x0:
            dst_y0 = src_y0 - ny0; dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = src_x0 - nx0; dst_x1 = dst_x0 + (src_x1 - src_x0)
            nb[dst_y0:dst_y1, dst_x0:dst_x1] = local_labels[src_y0:src_y1, src_x0:src_x1]

        is_boundary |= is_forest & (nb != core_labels)

    # Get perimeter composite IDs and counts
    core_boundary_composite = np.where(is_boundary & is_forest, core_composite, np.int64(0))
    b_ids, b_counts = np.unique(
        core_boundary_composite[core_boundary_composite > 0],
        return_counts=True
    )

    # ---- EDGES for stitching ----
    right_edge  = composite[cy0:cy1, cx1 - 1].copy()
    bottom_edge = composite[cy1 - 1, cx0:cx1].copy()
    left_edge   = composite[cy0:cy1, cx0].copy()
    top_edge    = composite[cy0,     cx0:cx1].copy()

    np.savez(
        temp_dir / f"tile_{tile_id}.npz",
        ids          = ids,
        areas        = counts,
        b_ids        = b_ids,
        b_counts     = b_counts,
        right_edge   = right_edge,
        bottom_edge  = bottom_edge,
        left_edge    = left_edge,
        top_edge     = top_edge,
        core_offsets = np.array([cx0, cy0, cx1, cy1], dtype=np.int32),
    )

    return tile_id, int(local_labels.max())


# =============================
# MAIN
# =============================

def main(TILE_SIZE, NUM_WORKERS, PIXEL_RESOLUTION, THRESHOLD):
    start_time = time.time()

    INPUT_RASTER, TEMP_DIR, OUTPUT_JSON = get_dir_paths(pixel_resolution=PIXEL_RESOLUTION, threshold=THRESHOLD)

    # ---- Build task list ----
    tasks = []
    tile_id = 0
    with rasterio.open(INPUT_RASTER) as src:
        raster_width  = src.width
        raster_height = src.height
        for y in range(0, raster_height, TILE_SIZE):
            for x in range(0, raster_width, TILE_SIZE):
                tasks.append((
                    tile_id, x, y,
                    PIXEL_RESOLUTION, TILE_SIZE, THRESHOLD,
                    str(TEMP_DIR)
                ))
                tile_id += 1

    num_tiles = len(tasks)
    print(f"Total tiles: {num_tiles}")
    # mem_report("start")

    # =============================
    # PHASE 1 — parallel tile processing
    # workers write npz to disk, return only (tile_id, max_local)
    # =============================
    print("\n--- Phase 1: Processing tiles ---")
    max_local = 0

    with Pool(NUM_WORKERS) as pool:
        for i, (tile_id, tile_max_local) in enumerate(
            pool.imap(process_tile, tasks, chunksize=1)
        ):
            if tile_max_local > max_local:
                max_local = tile_max_local
            if (i + 1) % 50 == 0:
                print(f"  Tiles processed: {i + 1}/{num_tiles}", flush=True)
                mem_report()

    print(f"Max local labels per tile: {max_local:,}")
    # mem_report("after phase 1")

    # =============================
    # PHASE 2 — allocate arrays, fill area + perimeter from temp files
    # =============================
    print("\n--- Phase 2: Allocating arrays and filling ---")

    max_local_safe = int(max_local * 1.2)  # 20% safety buffer

    area_arr  = np.zeros((num_tiles, max_local_safe + 1), dtype=np.int64)
    perim_arr = np.zeros((num_tiles, max_local_safe + 1), dtype=np.int64)
    edges     = np.zeros((num_tiles, 4, TILE_SIZE),        dtype=np.int64)

    print(f"area_arr:  {area_arr.shape}  {area_arr.nbytes / 1e9:.2f} GB")
    print(f"perim_arr: {perim_arr.shape}  {perim_arr.nbytes / 1e9:.2f} GB")
    print(f"edges:     {edges.shape}      {edges.nbytes / 1e9:.3f} GB")
    mem_report("after allocation")

    for tid in range(num_tiles):
        marker = TEMP_DIR / f"tile_{tid}.npy"
        path   = TEMP_DIR / f"tile_{tid}.npz"

        if marker.exists():
            marker.unlink()
            continue  # empty tile

        if not path.exists():
            continue

        data = np.load(path)

        # Fill area_arr
        for composite_id, area in zip(data["ids"], data["areas"]):
            local = int(composite_id) & 0xFFFFFFFF
            if local <= max_local_safe:
                area_arr[tid, local] += area

        # Fill perim_arr
        for composite_id, count in zip(data["b_ids"], data["b_counts"]):
            local = int(composite_id) & 0xFFFFFFFF
            if local <= max_local_safe:
                perim_arr[tid, local] += count

        # Fill edges
        re = data["right_edge"];  edges[tid, 0, :len(re)]  = re
        be = data["bottom_edge"]; edges[tid, 1, :len(be)]  = be
        le = data["left_edge"];   edges[tid, 2, :len(le)]  = le
        te = data["top_edge"];    edges[tid, 3, :len(te)]  = te

        path.unlink()  # no longer needed

    TEMP_DIR.rmdir()  # remove temp directory

    # mem_report("after phase 2")

    # =============================
    # PHASE 3 — stitch via UnionFind
    #           correct perimeter double-counting at tile boundaries
    # =============================
    print("\n--- Phase 3: Stitching and correcting perimeter ---")

    uf         = UnionFind()
    tile_index = {(t[1], t[2]): i for i, t in enumerate(tasks)}

    for tid, (_, x, y, _, _, _, _) in enumerate(tasks):
        # Only check right and bottom neighbours
        # so each shared boundary is visited exactly once
        right_tid  = tile_index.get((x + TILE_SIZE, y))
        bottom_tid = tile_index.get((x, y + TILE_SIZE))

        if right_tid is not None:
            for a, b in zip(edges[tid, 0], edges[right_tid, 2]):
                if a > 0 and b > 0:
                    uf.union(int(a), int(b))
                    # Both pixels are now interior — subtract from perimeter
                    a_tid   = int(a) >> 32;        a_local = int(a) & 0xFFFFFFFF
                    b_tid   = int(b) >> 32;        b_local = int(b) & 0xFFFFFFFF
                    if a_local <= max_local_safe:  perim_arr[a_tid, a_local] -= 1
                    if b_local <= max_local_safe:  perim_arr[b_tid, b_local] -= 1

        if bottom_tid is not None:
            for a, b in zip(edges[tid, 1], edges[bottom_tid, 3]):
                if a > 0 and b > 0:
                    uf.union(int(a), int(b))
                    # Both pixels are now interior — subtract from perimeter
                    a_tid   = int(a) >> 32;        a_local = int(a) & 0xFFFFFFFF
                    b_tid   = int(b) >> 32;        b_local = int(b) & 0xFFFFFFFF
                    if a_local <= max_local_safe:  perim_arr[a_tid, a_local] -= 1
                    if b_local <= max_local_safe:  perim_arr[b_tid, b_local] -= 1

    del edges
    print(f"  UnionFind parent size: {len(uf.parent):,}")
    mem_report("after phase 3")

    # also print how many non-zero entries in area_arr
    print(f"  Non-zero area_arr entries: {np.count_nonzero(area_arr):,}")
    mem_report("after count")
   # =============================
    # PHASE 4 — resolve roots, accumulate area + perimeter
    # =============================
    print("\n--- Phase 4: Resolving roots ---")
    print(f"  UnionFind parent size: {len(uf.parent):,}")

    # Only iterate over 690K uf.parent entries — not 885M
    for composite_id in uf.parent:
        root = uf.find(composite_id)
        if root == composite_id:
            continue  # already a root, nothing to do

        a_tid   = composite_id >> 32;  a_local = composite_id & 0xFFFFFFFF
        r_tid   = root >> 32;          r_local = root & 0xFFFFFFFF

        # merge non-root into root directly in area_arr and perim_arr
        area_arr[r_tid,  r_local] += area_arr[a_tid,  a_local]
        perim_arr[r_tid, r_local] += perim_arr[a_tid, a_local]

        # zero out the non-root entry
        area_arr[a_tid,  a_local] = 0
        perim_arr[a_tid, a_local] = 0

    del uf

    # Read final values directly using area mask
    mask         = area_arr > 0
    final_areas  = area_arr[mask]
    final_perims = perim_arr[mask]
    del area_arr, perim_arr, mask

    print(f"  Total clusters: {len(final_areas):,}")
    mem_report("after phase 4")
    
    # =============================
    # PHASE 5 — stats
    # =============================
    print("\n--- Phase 5: Computing stats ---")

    pixel_m2 = PIXEL_RESOLUTION ** 2
    pixel_m  = PIXEL_RESOLUTION

    total_fragments = int(len(final_areas))
    total_pixels    = int(final_areas.sum())
    min_px          = int(final_areas.min())
    max_px          = int(final_areas.max())
    mean_px         = float(final_areas.mean())

    # Exclude zero-perimeter edge cases
    valid_perim    = final_perims[final_perims > 0]
    total_perim_px = int(final_perims.sum())
    min_perim_px   = int(valid_perim.min()) if len(valid_perim) > 0 else 0
    max_perim_px   = int(final_perims.max())
    mean_perim_px  = float(valid_perim.mean()) if len(valid_perim) > 0 else 0.0

    stats = {
        "total_fragments": total_fragments,
        "pixels_per_clump": {
            "min":  min_px,
            "max":  max_px,
            "mean": round(mean_px, 2),
        },
        "area_m2": {
            "total": total_pixels * pixel_m2,
            "min":   min_px       * pixel_m2,
            "max":   max_px       * pixel_m2,
            "mean":  round(mean_px * pixel_m2, 2),
        },
        "perimeter_m": {
            "total": total_perim_px      * pixel_m,
            "min":   min_perim_px        * pixel_m,
            "max":   max_perim_px        * pixel_m,
            "mean":  round(mean_perim_px * pixel_m, 2),
        },
    }

    # print(json.dumps(stats, indent=4))

    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=4)

    print(f"\nStats written to: {OUTPUT_JSON}")
    # mem_report("final")

    elapsed = time.time() - start_time
    print(f"Total time: {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":
    main()