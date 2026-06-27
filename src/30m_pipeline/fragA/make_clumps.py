import numpy as np
import rasterio
import time
import json
import shutil
import gc
from rasterio.windows import Window
from skimage.measure import label
from multiprocessing import Pool
from pathlib import Path
import psutil
import os


# =============================
# PATHS
# =============================

def get_dir_paths(pixel_resolution, threshold):
    dir_path = Path(__file__).parents[3]
    holding_dir = dir_path.joinpath(f"data/fragA/{pixel_resolution}/{threshold}/")
    input_raster = holding_dir.joinpath(f"deforested_{pixel_resolution}.tiff")

    temp_dir = holding_dir.joinpath("frag_tiles")
    temp_dir.mkdir(parents=True, exist_ok=True)

    resolved_dir = holding_dir.joinpath("frag_resolved")
    resolved_dir.mkdir(parents=True, exist_ok=True)

    results_dir = dir_path.joinpath(f"data/results/fragA/{pixel_resolution}")
    results_dir.mkdir(parents=True, exist_ok=True)

    output_json = results_dir.joinpath(f"df_{threshold}.json")

    return input_raster, temp_dir, resolved_dir, output_json


# =============================
# HELPERS
# =============================

def mem_report(label=""):
    proc     = psutil.Process(os.getpid())
    main_rss = proc.memory_info().rss / 1e9

    children_rss = 0.0
    for c in proc.children(recursive=True):
        try:
            children_rss += c.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    children_rss /= 1e9

    total = main_rss + children_rss
    print(
        f"[MEM{' ' + label if label else ''}] "
        f"main={main_rss:.2f} GB  "
        f"workers={children_rss:.2f} GB  "
        f"total={total:.2f} GB",
        flush=True
    )

def timing(label, t0):
    elapsed = time.time() - t0
    print(f"[TIME] {label}: {int(elapsed // 60)}m {int(elapsed % 60)}s", flush=True)


def vec_lookup(arr, keys, vals):
    """
    Vectorised dict lookup via searchsorted.
    For each element in arr:
        if element found in keys → return corresponding val
        else → return element unchanged (it is its own root)
    keys must be sorted ascending.
    """
    idx   = np.searchsorted(keys, arr)
    idx   = np.clip(idx, 0, len(keys) - 1)
    found = keys[idx] == arr
    return np.where(found, vals[idx], arr)


def vec_find(ids, uf_keys, uf_vals):
    """
    Vectorised UnionFind root resolution.
    Iterates vec_lookup until all IDs reach their root.
    Converges in a small number of steps because path compression
    during uf.union already flattened most chains.
    IDs not in uf_keys are their own root — returned unchanged.
    """
    roots = ids.copy()
    for _ in range(64):  # 64 is a safe upper bound — will break early
        new_roots = vec_lookup(roots, uf_keys, uf_vals)
        if np.array_equal(new_roots, roots):
            break
        roots = new_roots
    return roots


# =============================
# UNION FIND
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

    INPUT_RASTER, _, _, _ = get_dir_paths(pixel_resolution, threshold)

    with rasterio.open(INPUT_RASTER) as src:
        raster_width  = src.width
        raster_height = src.height

        x0 = max(0, x - 1)
        y0 = max(0, y - 1)
        x1 = min(raster_width,  x + tile_size + 1)
        y1 = min(raster_height, y + tile_size + 1)

        window = Window(x0, y0, x1 - x0, y1 - y0)
        data   = src.read(1, window=window)

    cx0 = x - x0
    cy0 = y - y0
    cx1 = cx0 + min(tile_size, raster_width  - x)
    cy1 = cy0 + min(tile_size, raster_height - y)

    mask_chunk   = (data == 0)
    local_labels = label(mask_chunk, connectivity=1).astype(np.int64)

    if local_labels.max() == 0:
        np.save(temp_dir / f"tile_{tile_id}.npy", np.array([-1], dtype=np.int64))
        return tile_id, 0

    ph, pw = local_labels.shape

    composite = np.where(
        local_labels > 0,
        (np.int64(tile_id) << 32) | local_labels,
        np.int64(0)
    )

    core_composite = composite[cy0:cy1, cx0:cx1]
    # core_labels    = local_labels[cy0:cy1, cx0:cx1]

    # ---- AREA ----
    ids, counts = np.unique(
        core_composite[core_composite > 0],
        return_counts=True
    )

    # ---- PERIMETER ----
    # Use composite IDs (not local_labels) for neighbour comparison
    # This prevents false equality when two different tiles share the same local label value
    # is_forest    = core_composite > 0
    # perim_counts = np.zeros(len(ids), dtype=np.int64)

    is_forest    = core_composite > 0
    core_labels  = local_labels[cy0:cy1, cx0:cx1]
    max_local    = int(local_labels.max())
    perim_lookup = np.zeros(max_local + 1, dtype=np.int64)

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny0, ny1 = cy0 + dy, cy1 + dy
        nx0, nx1 = cx0 + dx, cx1 + dx

        src_y0 = max(0, ny0); src_y1 = min(ph, ny1)
        src_x0 = max(0, nx0); src_x1 = min(pw, nx1)

        nb = np.full_like(core_composite, fill_value=-1, dtype=np.int64)
        if src_y1 > src_y0 and src_x1 > src_x0:
            dst_y0 = src_y0 - ny0; dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = src_x0 - nx0; dst_x1 = dst_x0 + (src_x1 - src_x0)
            nb[dst_y0:dst_y1, dst_x0:dst_x1] = composite[src_y0:src_y1, src_x0:src_x1]

        # edge_mask      = is_forest & (nb != core_composite)
        # edge_composite = np.where(edge_mask, core_composite, np.int64(0))

        # if edge_composite.any():
        #     e_ids, e_counts = np.unique(
        #         edge_composite[edge_composite > 0],
        #         return_counts=True
        #     )
        #     pos     = np.searchsorted(ids, e_ids)
        #     matched = ids[pos] == e_ids
        #     perim_counts[pos[matched]] += e_counts[matched]

        edge_mask   = is_forest & (nb != core_composite)
        edge_labels = np.where(edge_mask, core_labels, 0)
        np.add.at(perim_lookup, edge_labels[edge_labels > 0], 1)

    perim_counts = perim_lookup[(ids & 0xFFFFFFFF).astype(np.int64)]
    

    # ---- EDGES ----
    right_edge  = composite[cy0:cy1, cx1 - 1].copy()
    bottom_edge = composite[cy1 - 1, cx0:cx1].copy()
    left_edge   = composite[cy0:cy1, cx0].copy()
    top_edge    = composite[cy0,     cx0:cx1].copy()


    np.savez(
        temp_dir / f"tile_{tile_id}.npz",
        ids         = ids,
        areas       = counts,
        perim_counts = perim_counts,
        right_edge  = right_edge,
        bottom_edge = bottom_edge,
        left_edge   = left_edge,
        top_edge    = top_edge,
    )

    return tile_id, int(local_labels.max())


# =============================
# PHASE 3 — TILE RESOLVER (PARALLEL WORKER)
# =============================

def resolve_tile(args):
    tid, temp_dir, resolved_dir, lookup_path = args
    temp_dir     = Path(temp_dir)
    resolved_dir = Path(resolved_dir)

    path   = temp_dir / f"tile_{tid}.npz"
    marker = temp_dir / f"tile_{tid}.npy"

    if marker.exists():
        marker.unlink()
        return

    if not path.exists():
        return

    # Load lookup arrays from shared file on disk — no pickle overhead
    lookup  = np.load(lookup_path)
    uf_keys = lookup["uf_keys"]
    uf_vals = lookup["uf_vals"]
    pc_keys = lookup["pc_keys"]
    pc_vals = lookup["pc_vals"]

    data     = np.load(path)
    ids      = data["ids"]
    areas    = data["areas"]
    perim_counts = data["perim_counts"]


    # ---- Perimeter array aligned to ids ----
    # ids are sorted
    perims = perim_counts.copy()


    # Apply perimeter corrections vectorised
    if len(pc_keys) > 0:
        pc_pos   = np.searchsorted(pc_keys, ids)
        pc_pos   = np.clip(pc_pos, 0, len(pc_keys) - 1)
        pc_found = pc_keys[pc_pos] == ids
        perims  -= np.where(pc_found, pc_vals[pc_pos], np.int64(0))

    # ---- Root resolution — vectorised ----
    roots = vec_find(ids, uf_keys, uf_vals)

    # ---- Collapse by root using bincount ----
    unique_roots, inverse = np.unique(roots, return_inverse=True)
    collapsed_areas  = np.bincount(inverse, weights=areas.astype(np.float64)).astype(np.int64)
    collapsed_perims = np.bincount(inverse, weights=perims.astype(np.float64)).astype(np.int64)

    np.savez(
        resolved_dir / f"resolved_{tid}.npz",
        roots  = unique_roots,
        areas  = collapsed_areas,
        perims = collapsed_perims,
    )

    path.unlink()


# =============================
# MAIN
# =============================

def main(TILE_SIZE, NUM_WORKERS, PIXEL_RESOLUTION, THRESHOLD):
    start_time = time.time()

    INPUT_RASTER, TEMP_DIR, RESOLVED_DIR, OUTPUT_JSON = get_dir_paths(
        pixel_resolution=PIXEL_RESOLUTION,
        threshold=THRESHOLD
    )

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

    # =============================
    # PHASE 1 — parallel tile processing
    # =============================
    print("\n--- Phase 1: Processing tiles ---")
    t0 = time.time()

    with Pool(NUM_WORKERS) as pool:
        for i, (tile_id, _) in enumerate(
            pool.imap(process_tile, tasks, chunksize=1)
        ):
            if (i + 1) % 50 == 0:
                print(f"  Tiles processed: {i + 1}/{num_tiles}", flush=True)
                mem_report()

    timing("Phase 1", t0)
    gc.collect()

    # =============================
    # PHASE 2 — stitching
    # load edges on demand, one tile at a time
    # build UnionFind on boundary composite IDs only
    # track perimeter corrections as numpy-ready arrays
    # =============================
    print("\n--- Phase 2: Stitching ---")
    t0 = time.time()

    uf         = UnionFind()
    tile_index = {(t[1], t[2]): i for i, t in enumerate(tasks)}

    # perim_corrections: composite_id -> pixels to subtract
    # only matched boundary pairs — small
    perim_corrections = {}

    for tid, (_, x, y, _, _, _, _) in enumerate(tasks):
        path = TEMP_DIR / f"tile_{tid}.npz"
        if not path.exists():
            continue

        data = np.load(path)

        right_tid = tile_index.get((x + TILE_SIZE, y))
        if right_tid is not None:
            nb_path = TEMP_DIR / f"tile_{right_tid}.npz"
            if nb_path.exists():
                nb_data  = np.load(nb_path)
                a_edge   = data["right_edge"]
                b_edge   = nb_data["left_edge"]
                mask     = (a_edge > 0) & (b_edge > 0)
                a_matched = a_edge[mask]
                b_matched = b_edge[mask]
                for a, b in zip(a_matched.tolist(), b_matched.tolist()):
                    uf.union(a, b)
                # accumulate corrections — each matched pixel loses 1 perimeter
                # for cid, cnt in zip(*np.unique(a_matched, return_counts=True)):
                #     perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)
                # for cid, cnt in zip(*np.unique(b_matched, return_counts=True)):
                #     perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)

                for cid, cnt in zip(*np.unique(np.concatenate([a_matched, b_matched]), return_counts=True)):
                    perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)

        bottom_tid = tile_index.get((x, y + TILE_SIZE))
        if bottom_tid is not None:
            nb_path = TEMP_DIR / f"tile_{bottom_tid}.npz"
            if nb_path.exists():
                nb_data  = np.load(nb_path)
                a_edge   = data["bottom_edge"]
                b_edge   = nb_data["top_edge"]
                mask     = (a_edge > 0) & (b_edge > 0)
                a_matched = a_edge[mask]
                b_matched = b_edge[mask]
                for a, b in zip(a_matched.tolist(), b_matched.tolist()):
                    uf.union(a, b)
                # for cid, cnt in zip(*np.unique(a_matched, return_counts=True)):
                #     perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)
                # for cid, cnt in zip(*np.unique(b_matched, return_counts=True)):
                #     perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)

                for cid, cnt in zip(*np.unique(np.concatenate([a_matched, b_matched]), return_counts=True)):
                    perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)

    print(f"  UnionFind parent size:    {len(uf.parent):,}")
    print(f"  Perimeter corrections:    {len(perim_corrections):,}")
    timing("Phase 2", t0)
    mem_report("after phase 2")

    # Build sorted lookup arrays for vectorised operations in phase 3
    # UnionFind parent lookup
    uf_keys = np.array(sorted(uf.parent.keys()), dtype=np.int64)
    uf_vals = np.array([uf.parent[k] for k in uf_keys], dtype=np.int64)

    # Perimeter corrections lookup
    pc_keys = np.array(sorted(perim_corrections.keys()), dtype=np.int64)
    pc_vals = np.array([perim_corrections[k] for k in pc_keys], dtype=np.int64)
    del perim_corrections

    # Boundary roots set — built by resolving all uf.parent keys to their roots
    # Used in phase 4 to distinguish boundary vs interior clusters
    boundary_roots = set(vec_find(uf_keys, uf_keys, uf_vals).tolist())
    print(f"  Unique boundary roots:    {len(boundary_roots):,}")
    del uf
    gc.collect()

    # =============================
    # PHASE 3 — parallel tile resolution
    # each tile is fully independent — no shared state
    # lookup arrays written to disk once, loaded by each worker
    # =============================
    print("\n--- Phase 3: Resolving and collapsing tiles ---")
    t0 = time.time()

    # Write lookup arrays to disk once — workers load independently
    lookup_path = str(TEMP_DIR / "lookup.npz")
    np.savez(lookup_path,
        uf_keys = uf_keys,
        uf_vals = uf_vals,
        pc_keys = pc_keys,
        pc_vals = pc_vals,
    )
    del uf_keys, uf_vals, pc_keys, pc_vals

    resolve_tasks = [
        (tid, str(TEMP_DIR), str(RESOLVED_DIR), lookup_path)
        for tid in range(num_tiles)
    ]

    with Pool(NUM_WORKERS) as pool:
        for i, _ in enumerate(
            pool.imap(resolve_tile, resolve_tasks, chunksize=1)
        ):
            if (i + 1) % 50 == 0:
                print(f"  Tiles resolved: {i + 1}/{num_tiles}", flush=True)
                mem_report()

    shutil.rmtree(TEMP_DIR)
    gc.collect()

    timing("Phase 3", t0)
    mem_report("after phase 3")

    # =============================
    # PHASE 4 — single pass over resolved batches
    # interior clusters → reduce immediately to scalar updates
    # boundary clusters → accumulate in small boundary_acc dict
    # =============================
    print("\n--- Phase 4: Accumulating stats ---")
    t0 = time.time()

    total_clusters = np.int64(0)
    total_area     = np.int64(0)
    total_perim    = np.int64(0)
    min_area       = np.iinfo(np.int64).max
    max_area       = np.int64(0)
    min_perim      = np.iinfo(np.int64).max
    max_perim      = np.int64(0)

    # boundary_acc: root -> [area, perim]
    # bounded by number of unique boundary roots — small
    boundary_acc = {}

    resolved_files = sorted(RESOLVED_DIR.glob("resolved_*.npz"))

    for rfile in resolved_files:
        data   = np.load(rfile)
        roots  = data["roots"]
        areas  = data["areas"]
        perims = data["perims"]

        # Split into interior and boundary vectorised
        is_boundary_mask = np.array([r in boundary_roots for r in roots.tolist()], dtype=bool)

        # Interior clusters — accumulate directly into scalars
        int_areas  = areas[~is_boundary_mask]
        int_perims = perims[~is_boundary_mask]

        if len(int_areas) > 0:
            total_clusters += len(int_areas)
            total_area     += int_areas.sum()
            total_perim    += int_perims.sum()
            min_area        = min(min_area,  int(int_areas.min()))
            max_area        = max(max_area,  int(int_areas.max()))
            min_perim       = min(min_perim, int(int_perims.min()))
            max_perim       = max(max_perim, int(int_perims.max()))

        # Boundary clusters — defer into boundary_acc
        bnd_roots  = roots[is_boundary_mask].tolist()
        bnd_areas  = areas[is_boundary_mask].tolist()
        bnd_perims = perims[is_boundary_mask].tolist()

        for root, area, perim in zip(bnd_roots, bnd_areas, bnd_perims):
            if root in boundary_acc:
                boundary_acc[root][0] += area
                boundary_acc[root][1] += perim
            else:
                boundary_acc[root] = [area, perim]

        rfile.unlink()

    # Flush boundary accumulator
    print(f"  Flushing {len(boundary_acc):,} boundary clusters...")
    if boundary_acc:
        bnd_areas  = np.array([v[0] for v in boundary_acc.values()], dtype=np.int64)
        bnd_perims = np.array([v[1] for v in boundary_acc.values()], dtype=np.int64)

        total_clusters += len(bnd_areas)
        total_area     += bnd_areas.sum()
        total_perim    += bnd_perims.sum()
        min_area        = min(min_area,  int(bnd_areas.min()))
        max_area        = max(max_area,  int(bnd_areas.max()))
        min_perim       = min(min_perim, int(bnd_perims.min()))
        max_perim       = max(max_perim, int(bnd_perims.max()))

    del boundary_acc, boundary_roots
    gc.collect()

    shutil.rmtree(RESOLVED_DIR)

    timing("Phase 4", t0)
    mem_report("after phase 4")

    # =============================
    # PHASE 5 — stats
    # =============================
    print("\n--- Phase 5: Computing stats ---")

    pixel_m2   = PIXEL_RESOLUTION ** 2
    pixel_m    = PIXEL_RESOLUTION
    mean_area  = float(total_area)  / float(total_clusters) if total_clusters > 0 else 0.0
    mean_perim = float(total_perim) / float(total_clusters) if total_clusters > 0 else 0.0

    stats = {
        "total_fragments": int(total_clusters),
        "pixels_per_clump": {
            "min":  int(min_area),
            "max":  int(max_area),
            "mean": round(mean_area, 2),
        },
        "area_m2": {
            "total": int(total_area)  * pixel_m2,
            "min":   int(min_area)    * pixel_m2,
            "max":   int(max_area)    * pixel_m2,
            "mean":  round(mean_area  * pixel_m2, 2),
        },
        "perimeter_m": {
            "total": int(total_perim) * pixel_m,
            "min":   int(min_perim)   * pixel_m,
            "max":   int(max_perim)   * pixel_m,
            "mean":  round(mean_perim * pixel_m, 2),
        },
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=4)

    print(json.dumps(stats, indent=4))
    print(f"\nStats written to: {OUTPUT_JSON}")
    mem_report("final")

    elapsed = time.time() - start_time
    print(f"Total time: {int(elapsed // 60)}m {int(elapsed % 60)}s")


if __name__ == "__main__":
    main()