"""
frag_gpu.py — GPU-accelerated forest fragmentation CCL pipeline.

Memory design
─────────────
Phase 1 : cucim CCL per tile on GPU.
          - ids / areas / perim_counts  → disk (.npz)   [can be 885M entries at 0.5 threshold]
          - edge strips (4 × tile_size px)               → GPU dict  [~2.25 GB for 8600 tiles]

Phase 2 : ECL-CC stitching entirely on GPU from in-memory edge strips.
          - Global mode  : all edge pairs in one GPU Union-Find pass.
          - Strip mode   : row-of-tiles at a time (fallback when GPU RAM < GPU_STRIP_THRESHOLD_GB).
          All remap / unique ops stay on GPU — never pulled to CPU.

Phase 3 : Stream tile .npz files one at a time, resolve on GPU, accumulate stats.
          Peak per-tile working set ~1.5 GB; lookup arrays live on GPU throughout.

Phase 4 : Flush boundary accumulator, compute final stats.

Dependencies
────────────
    pip install cupy-cuda12x cucim-cu12 nvidia-cuda-nvrtc-cu12 rasterio numpy tqdm psutil
"""

import sys
import os
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import psutil

import cupy as cp
import cucim.skimage.measure as cucim_measure

# ── Tunables ──────────────────────────────────────────────────────────────────
# If free GPU memory (GB) is below this at the start of Phase 2, use strip mode.
GPU_STRIP_THRESHOLD_GB = 6.0
# Number of tile-rows to stitch per strip in strip mode.
STRIP_ROWS = 10


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PATHS                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def get_dir_paths(pixel_resolution, threshold):
    dir_path     = Path(__file__).parents[3]
    holding_dir  = dir_path / f"data/fragA/{pixel_resolution}/{threshold}/"
    input_raster = Path("/home/bippw1/bipp/ncount/frag/data/fragA/30/deforested_30.tiff")

    temp_dir = holding_dir / "frag_tiles"
    temp_dir.mkdir(parents=True, exist_ok=True)

    resolved_dir = holding_dir / "frag_resolved"
    resolved_dir.mkdir(parents=True, exist_ok=True)

    results_dir = dir_path / f"data/results/fragA/{pixel_resolution}"
    results_dir.mkdir(parents=True, exist_ok=True)

    output_json = results_dir / f"df_{threshold}.json"
    return input_raster, temp_dir, resolved_dir, output_json


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  HELPERS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def gpu_free_gb() -> float:
    free, _ = cp.cuda.runtime.memGetInfo()
    return free / 1e9


def gpu_total_gb() -> float:
    _, total = cp.cuda.runtime.memGetInfo()
    return total / 1e9


def mem_report(label=""):
    proc     = psutil.Process(os.getpid())
    main_rss = proc.memory_info().rss / 1e9
    children_rss = sum(
        c.memory_info().rss for c in proc.children(recursive=True)
        if not isinstance(c, Exception)
    ) / 1e9
    total = main_rss + children_rss

    free_gb  = gpu_free_gb()
    total_gb = gpu_total_gb()
    used_gb  = total_gb - free_gb

    print(
        f"[MEM{' ' + label if label else ''}] "
        f"cpu_main={main_rss:.2f} GB  cpu_workers={children_rss:.2f} GB  "
        f"cpu_total={total:.2f} GB  |  "
        f"gpu={used_gb:.2f}/{total_gb:.1f} GB  (free={free_gb:.1f} GB)",
        flush=True,
    )


def timing(label, t0):
    elapsed = time.time() - t0
    print(f"[TIME] {label}: {int(elapsed // 60)}m {int(elapsed % 60)}s", flush=True)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ECL-CC UNION-FIND KERNELS                                               ║
# ║                                                                          ║
# ║  hook_kernel     — one thread per edge pair, atomic CAS hooking          ║
# ║  compress_kernel — one thread per node, full path compression            ║
# ║  Alternate until no hook fires, then one final compress pass.            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

_HOOK_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void hook_kernel(
    unsigned long long* __restrict__ parent,
    const unsigned long long* __restrict__ ea,
    const unsigned long long* __restrict__ eb,
    int n_edges,
    int* changed
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_edges) return;

    unsigned long long a = ea[i];
    unsigned long long b = eb[i];

    while (parent[a] != a) a = parent[a];
    while (parent[b] != b) b = parent[b];
    if (a == b) return;

    unsigned long long lo = (a < b) ? a : b;
    unsigned long long hi = (a < b) ? b : a;

    unsigned long long prev = atomicCAS(&parent[hi], hi, lo);
    if (prev == hi) *changed = 1;
}
""", "hook_kernel")

_COMPRESS_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void compress_kernel(
    unsigned long long* __restrict__ parent,
    int n_nodes
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_nodes) return;

    unsigned long long root = (unsigned long long)i;
    while (parent[root] != root) root = parent[root];

    unsigned long long cur = (unsigned long long)i;
    while (cur != root) {
        unsigned long long next = parent[cur];
        parent[cur]    = root;
        cur            = next;
    }
}
""", "compress_kernel")

_BLOCK = 256


def _run_ecl_cc(n_nodes: int, ea: cp.ndarray, eb: cp.ndarray) -> cp.ndarray:
    """
    Core ECL-CC loop on dense 0-based indices.
    Returns fully path-compressed parent array of shape (n_nodes,).
    """
    parent  = cp.arange(n_nodes, dtype=cp.uint64)
    changed = cp.zeros(1, dtype=cp.int32)

    edge_grid = (len(ea) + _BLOCK - 1) // _BLOCK
    node_grid = (n_nodes  + _BLOCK - 1) // _BLOCK

    for _ in range(64):
        changed[0] = 0
        _HOOK_KERNEL(
            (edge_grid,), (_BLOCK,),
            (parent, ea, eb, np.int32(len(ea)), changed),
        )
        _COMPRESS_KERNEL(
            (node_grid,), (_BLOCK,),
            (parent, np.int32(n_nodes)),
        )
        if int(changed[0]) == 0:
            break

    # Final compression pass
    _COMPRESS_KERNEL(
        (node_grid,), (_BLOCK,),
        (parent, np.int32(n_nodes)),
    )
    return parent


def _ecl_cc_from_pairs(
    ea_raw: cp.ndarray,
    eb_raw: cp.ndarray,
) -> tuple[cp.ndarray, cp.ndarray]:
    """
    Given raw composite-ID edge pairs (both already on GPU), run ECL-CC and
    return (uf_keys, uf_vals) as GPU int64 arrays — non-trivial entries only
    (label != root). uf_vals are fully compressed canonical roots.
    """
    all_ids  = cp.unique(cp.concatenate([ea_raw, eb_raw]))
    n_nodes  = int(len(all_ids))

    ea_dense = cp.searchsorted(all_ids, ea_raw).astype(cp.uint64)
    eb_dense = cp.searchsorted(all_ids, eb_raw).astype(cp.uint64)

    parent = _run_ecl_cc(n_nodes, ea_dense, eb_dense)
    del ea_dense, eb_dense

    roots_composite = all_ids[parent]
    is_non_trivial  = all_ids != roots_composite

    uf_keys = all_ids[is_non_trivial]
    uf_vals = roots_composite[is_non_trivial]
    del all_ids, parent, roots_composite

    return uf_keys, uf_vals


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 1 — GPU tile processor                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def process_tile_gpu(
    tile_id: int,
    x: int, y: int,
    raster_width: int, raster_height: int,
    tile_size: int,
    src,
    temp_dir: Path,
    edge_store: dict,
):
    """
    Process one tile entirely on GPU.

    Outputs
    -------
    disk        : temp_dir/tile_{tile_id}.npz  — ids, areas, perim_counts
    edge_store  : edge_store[tile_id]          — 4 GPU edge strip arrays
    """
    x0 = max(0, x - 1);  y0 = max(0, y - 1)
    x1 = min(raster_width,  x + tile_size + 1)
    y1 = min(raster_height, y + tile_size + 1)

    window = Window(x0, y0, x1 - x0, y1 - y0)
    data   = src.read(1, window=window)

    cx0 = x - x0;  cy0 = y - y0
    cx1 = cx0 + min(tile_size, raster_width  - x)
    cy1 = cy0 + min(tile_size, raster_height - y)

    g_data   = cp.asarray(data);  del data
    mask_gpu = (g_data == 0)

    if not mask_gpu.any():
        del g_data, mask_gpu
        np.save(temp_dir / f"tile_{tile_id}.npy", np.array([-1], dtype=np.int64))
        return tile_id, 0

    # ── cucim CCL ────────────────────────────────────────────────────────────
    local_labels_gpu = cucim_measure.label(mask_gpu, connectivity=1).astype(cp.int64)
    n_local = int(local_labels_gpu.max())

    if n_local == 0:
        del g_data, mask_gpu, local_labels_gpu
        np.save(temp_dir / f"tile_{tile_id}.npy", np.array([-1], dtype=np.int64))
        return tile_id, 0

    # ── Composite IDs ────────────────────────────────────────────────────────
    composite_gpu = cp.where(
        local_labels_gpu > 0,
        (cp.int64(tile_id) << cp.int64(32)) | local_labels_gpu,
        cp.int64(0),
    )
    del g_data, mask_gpu

    ph, pw      = local_labels_gpu.shape
    core_comp   = composite_gpu[cy0:cy1, cx0:cx1]
    core_labels = local_labels_gpu[cy0:cy1, cx0:cx1]

    # ── Area ─────────────────────────────────────────────────────────────────
    flat             = core_comp[core_comp > 0]
    ids_gpu, areas_gpu = cp.unique(flat, return_counts=True)
    del flat

    # ── Perimeter ─────────────────────────────────────────────────────────────
    # uint64: supported by cp.add.at; needed for 226B pixel global rasters
    perim_lookup = cp.zeros(n_local + 1, dtype=cp.uint64)
    is_forest    = core_comp > 0

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny0, ny1 = cy0 + dy, cy1 + dy
        nx0, nx1 = cx0 + dx, cx1 + dx

        src_y0 = max(0, ny0);  src_y1 = min(ph, ny1)
        src_x0 = max(0, nx0);  src_x1 = min(pw, nx1)

        nb = cp.full_like(core_comp, fill_value=-1, dtype=cp.int64)
        if src_y1 > src_y0 and src_x1 > src_x0:
            dst_y0 = src_y0 - ny0;  dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = src_x0 - nx0;  dst_x1 = dst_x0 + (src_x1 - src_x0)
            nb[dst_y0:dst_y1, dst_x0:dst_x1] = composite_gpu[src_y0:src_y1, src_x0:src_x1]

        edge_mask   = is_forest & (nb != core_comp)
        edge_labels = cp.where(edge_mask, core_labels, cp.int64(0))
        hit         = edge_labels[edge_labels > 0].astype(cp.int32)   # int32 index required
        cp.add.at(perim_lookup, hit, cp.uint64(1))
        del nb, edge_mask, edge_labels, hit

    local_ids_gpu    = (ids_gpu & cp.int64(0xFFFFFFFF)).astype(cp.int32)
    perim_counts_gpu = perim_lookup[local_ids_gpu].astype(cp.int64)    
    del perim_lookup, local_ids_gpu, is_forest

    # ── Edge strips → GPU memory ──────────────────────────────────────────────
    edge_store[tile_id] = {
        "right":  core_comp[:, -1].copy(),
        "bottom": core_comp[-1, :].copy(),
        "left":   core_comp[:, 0].copy(),
        "top":    core_comp[0, :].copy(),
    }

    # ── ids / areas / perims → disk ───────────────────────────────────────────
    np.savez(
        temp_dir / f"tile_{tile_id}.npz",
        ids          = cp.asnumpy(ids_gpu),
        areas        = cp.asnumpy(areas_gpu),
        perim_counts = cp.asnumpy(perim_counts_gpu),
    )

    del (composite_gpu, local_labels_gpu, core_comp, core_labels,
         ids_gpu, areas_gpu, perim_counts_gpu)

    return tile_id, n_local


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 2 HELPERS                                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _collect_edge_pairs_gpu(
    tile_ids: list[int],
    tasks: list,
    tile_index: dict,
    edge_store: dict,
    tile_size: int,
) -> tuple[cp.ndarray, cp.ndarray, dict]:
    """
    For the given tile_ids, collect all shared boundary pixel pairs into two
    GPU arrays (ea, eb) and build a CPU perimeter-corrections dict.
    Only right→left and bottom→top neighbours are checked (avoids double-count).
    """
    ea_parts: list[cp.ndarray] = []
    eb_parts: list[cp.ndarray] = []
    perim_corrections: dict[int, int] = {}

    for tid in tile_ids:
        if tid not in edge_store:
            continue

        _, x, y, *_ = tasks[tid]

        right_tid  = tile_index.get((x + tile_size, y))
        bottom_tid = tile_index.get((x, y + tile_size))

        for nb_tid, a_key, b_key in [
            (right_tid,  "right",  "left"),
            (bottom_tid, "bottom", "top"),
        ]:
            if nb_tid is None or nb_tid not in edge_store:
                continue

            a_edge = edge_store[tid][a_key]
            b_edge = edge_store[nb_tid][b_key]
            mask   = (a_edge > 0) & (b_edge > 0)
            if not mask.any():
                continue

            ea_parts.append(a_edge[mask])
            eb_parts.append(b_edge[mask])

            # Perimeter corrections — unique on GPU, transfer small result to CPU
            matched          = cp.concatenate([a_edge[mask], b_edge[mask]])
            u_ids, u_cnts   = cp.unique(matched, return_counts=True)
            for cid, cnt in zip(cp.asnumpy(u_ids).tolist(), cp.asnumpy(u_cnts).tolist()):
                perim_corrections[int(cid)] = perim_corrections.get(int(cid), 0) + int(cnt)
            del matched, u_ids, u_cnts

    if not ea_parts:
        empty = cp.array([], dtype=cp.int64)
        return empty, empty, perim_corrections

    return cp.concatenate(ea_parts), cp.concatenate(eb_parts), perim_corrections


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 2 — GPU ECL-CC stitching                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def stitch_gpu(
    tasks: list,
    tile_index: dict,
    edge_store: dict,
    tile_size: int,
    num_tile_cols: int,
    num_tile_rows: int,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """
    Returns (g_uf_keys, g_uf_vals, g_pc_keys, g_pc_vals) all on GPU.

    Chooses automatically between:
      Global mode — single ECL-CC pass over all tiles at once.
      Strip mode  — STRIP_ROWS tile-rows at a time, results merged in a
                    second ECL-CC pass (used when GPU free RAM < GPU_STRIP_THRESHOLD_GB).
    """
    free_gb   = gpu_free_gb()
    num_tiles = len(tasks)
    print(f"  GPU free before stitching: {free_gb:.1f} GB", flush=True)

    all_tile_ids = [t[0] for t in tasks]

    perim_corrections: dict[int, int] = {}

    if free_gb >= GPU_STRIP_THRESHOLD_GB:
        # ── Global mode ───────────────────────────────────────────────────────
        print("  Mode: GLOBAL (single ECL-CC pass)", flush=True)

        ea_gpu, eb_gpu, perim_corrections = _collect_edge_pairs_gpu(
            all_tile_ids, tasks, tile_index, edge_store, tile_size
        )

        if len(ea_gpu) == 0:
            empty = cp.array([], dtype=cp.int64)
            return empty, empty, empty, empty

        print(f"  Total boundary edge pairs: {len(ea_gpu):,}", flush=True)

        t0 = time.time()
        uf_keys_gpu, uf_vals_gpu = _ecl_cc_from_pairs(ea_gpu, eb_gpu)
        del ea_gpu, eb_gpu
        timing("  ECL-CC kernel", t0)

    else:
        # ── Strip mode ────────────────────────────────────────────────────────
        # Collect all edge pairs strip-by-strip to avoid one giant allocation,
        # then run a single ECL-CC pass on the combined (but never simultaneously
        # resident) pair list.  We build the combined list incrementally on GPU
        # by concatenating strip results, syncing and freeing after each strip.
        print(
            f"  Mode: STRIP ({STRIP_ROWS} tile-rows/pass, "
            f"gpu free={free_gb:.1f} GB < threshold={GPU_STRIP_THRESHOLD_GB} GB)",
            flush=True,
        )

        combined_ea: list[cp.ndarray] = []
        combined_eb: list[cp.ndarray] = []

        for row_start in range(0, num_tile_rows, STRIP_ROWS):
            row_end   = min(row_start + STRIP_ROWS, num_tile_rows)
            strip_ids = [
                r * num_tile_cols + c
                for r in range(row_start, row_end)
                for c in range(num_tile_cols)
                if r * num_tile_cols + c < num_tiles
            ]

            ea_s, eb_s, pc_s = _collect_edge_pairs_gpu(
                strip_ids, tasks, tile_index, edge_store, tile_size
            )

            if len(ea_s) > 0:
                combined_ea.append(ea_s)
                combined_eb.append(eb_s)

            for k, v in pc_s.items():
                perim_corrections[k] = perim_corrections.get(k, 0) + v

            del ea_s, eb_s, pc_s
            cp.cuda.Stream.null.synchronize()
            print(
                f"    Strip rows {row_start}–{row_end - 1} done  "
                f"(gpu free: {gpu_free_gb():.1f} GB)",
                flush=True,
            )

        if not combined_ea:
            empty = cp.array([], dtype=cp.int64)
            return empty, empty, empty, empty

        ea_gpu = cp.concatenate(combined_ea);  del combined_ea
        eb_gpu = cp.concatenate(combined_eb);  del combined_eb

        print(f"  Total boundary edge pairs (all strips): {len(ea_gpu):,}", flush=True)

        t0 = time.time()
        uf_keys_gpu, uf_vals_gpu = _ecl_cc_from_pairs(ea_gpu, eb_gpu)
        del ea_gpu, eb_gpu
        timing("  ECL-CC kernel", t0)

    # ── Perimeter corrections → GPU arrays ───────────────────────────────────
    if perim_corrections:
        pc_keys_np = np.array(sorted(perim_corrections.keys()), dtype=np.int64)
        pc_vals_np = np.array([perim_corrections[k] for k in pc_keys_np], dtype=np.int64)
        g_pc_keys  = cp.asarray(pc_keys_np)
        g_pc_vals  = cp.asarray(pc_vals_np)
    else:
        g_pc_keys = cp.array([], dtype=cp.int64)
        g_pc_vals = cp.array([], dtype=cp.int64)

    del perim_corrections

    print(f"  Non-trivial UF entries:  {len(uf_keys_gpu):,}", flush=True)
    print(f"  Perimeter corrections:   {len(g_pc_keys):,}",  flush=True)

    return uf_keys_gpu, uf_vals_gpu, g_pc_keys, g_pc_vals


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PHASE 3 — GPU tile resolution (streaming from disk)                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def resolve_tile_gpu(
    tid: int,
    temp_dir: Path,
    resolved_dir: Path,
    g_uf_keys: cp.ndarray,
    g_uf_vals: cp.ndarray,
    g_pc_keys: cp.ndarray,
    g_pc_vals: cp.ndarray,
):
    marker = temp_dir / f"tile_{tid}.npy"
    path   = temp_dir / f"tile_{tid}.npz"

    if marker.exists():
        marker.unlink()
        return

    if not path.exists():
        return

    data      = np.load(path)
    ids_gpu   = cp.asarray(data["ids"])
    areas_gpu = cp.asarray(data["areas"])
    perim_gpu = cp.asarray(data["perim_counts"]).copy()

    # ── Perimeter corrections ─────────────────────────────────────────────────
    if len(g_pc_keys) > 0:
        pos      = cp.searchsorted(g_pc_keys, ids_gpu)
        pos      = cp.clip(pos, 0, len(g_pc_keys) - 1)
        found    = g_pc_keys[pos] == ids_gpu
        perim_gpu -= cp.where(found, g_pc_vals[pos], cp.int64(0))

    # ── Root resolution ───────────────────────────────────────────────────────
    # ECL-CC output is fully compressed — one searchsorted pass resolves
    # boundary labels; interior labels are not in uf_keys and map to themselves.
    roots_gpu = ids_gpu.copy()
    for _ in range(64):
        pos       = cp.searchsorted(g_uf_keys, roots_gpu)
        pos       = cp.clip(pos, 0, len(g_uf_keys) - 1)
        found     = g_uf_keys[pos] == roots_gpu
        new_roots = cp.where(found, g_uf_vals[pos], roots_gpu)
        if (new_roots == roots_gpu).all():
            break
        roots_gpu = new_roots

    # ── Collapse by root ──────────────────────────────────────────────────────
    unique_roots, inverse = cp.unique(roots_gpu, return_inverse=True)
    n_unique = int(len(unique_roots))

    collapsed_areas  = cp.zeros(n_unique, dtype=cp.uint64)
    collapsed_perims = cp.zeros(n_unique, dtype=cp.uint64)
    cp.add.at(collapsed_areas,  inverse, areas_gpu.astype(cp.uint64))
    cp.add.at(collapsed_perims, inverse, perim_gpu.astype(cp.uint64))

    np.savez(
        resolved_dir / f"resolved_{tid}.npz",
        roots  = cp.asnumpy(unique_roots),
        areas  = cp.asnumpy(collapsed_areas.astype(cp.int64)),
        perims = cp.asnumpy(collapsed_perims.astype(cp.int64)),
    )

    del (ids_gpu, areas_gpu, perim_gpu, roots_gpu,
         unique_roots, inverse, collapsed_areas, collapsed_perims)
    path.unlink()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main(TILE_SIZE, PIXEL_RESOLUTION, THRESHOLD):
    start_time = time.time()

    INPUT_RASTER, TEMP_DIR, RESOLVED_DIR, OUTPUT_JSON = get_dir_paths(
        PIXEL_RESOLUTION, THRESHOLD
    )

    # ── Warm up GPU ───────────────────────────────────────────────────────────
    _ = cp.zeros(1)
    cp.cuda.Stream.null.synchronize()
    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"GPU: {props['name'].decode()}", flush=True)
    mem_report("startup")

    # ── Build task list ───────────────────────────────────────────────────────
    tasks         = []
    tile_index    = {}
    tile_id       = 0

    with rasterio.open(INPUT_RASTER) as src:
        raster_width  = src.width
        raster_height = src.height

    num_tile_cols = (raster_width  + TILE_SIZE - 1) // TILE_SIZE
    num_tile_rows = (raster_height + TILE_SIZE - 1) // TILE_SIZE

    for y in range(0, raster_height, TILE_SIZE):
        for x in range(0, raster_width, TILE_SIZE):
            tasks.append((tile_id, x, y, PIXEL_RESOLUTION, TILE_SIZE, THRESHOLD, str(TEMP_DIR)))
            tile_index[(x, y)] = tile_id
            tile_id += 1

    num_tiles = len(tasks)
    print(
        f"Total tiles: {num_tiles}  "
        f"({raster_width}×{raster_height} px, tile={TILE_SIZE}, "
        f"grid={num_tile_cols}×{num_tile_rows})",
        flush=True,
    )

    # Edge strips held in GPU memory across Phases 1 & 2 then freed
    edge_store: dict = {}

    # ╔══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 1 — GPU tile CCL                                             ║
    # ╚══════════════════════════════════════════════════════════════════════╝
    print("\n--- Phase 1: GPU tile processing ---")
    t0 = time.time()

    with rasterio.open(INPUT_RASTER) as src:
        for i, task in enumerate(tasks):
            tid, x, y, *_ = task
            process_tile_gpu(
                tile_id      = tid,
                x=x, y=y,
                raster_width = raster_width,
                raster_height = raster_height,
                tile_size    = TILE_SIZE,
                src          = src,
                temp_dir     = TEMP_DIR,
                edge_store   = edge_store,
            )
            if (i + 1) % 100 == 0:
                cp.cuda.Stream.null.synchronize()
                print(f"  Tiles processed: {i + 1}/{num_tiles}", flush=True)
                mem_report()

    cp.cuda.Stream.null.synchronize()
    timing("Phase 1", t0)
    mem_report("after phase 1")

    # ╔══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 2 — GPU ECL-CC stitching                                     ║
    # ╚══════════════════════════════════════════════════════════════════════╝
    print("\n--- Phase 2: GPU ECL-CC stitching ---")
    t0 = time.time()

    g_uf_keys, g_uf_vals, g_pc_keys, g_pc_vals = stitch_gpu(
        tasks         = tasks,
        tile_index    = tile_index,
        edge_store    = edge_store,
        tile_size     = TILE_SIZE,
        num_tile_cols = num_tile_cols,
        num_tile_rows = num_tile_rows,
    )

    # Edge strips no longer needed — free device memory before Phase 3
    edge_store.clear()
    gc.collect()
    cp.cuda.Stream.null.synchronize()

    timing("Phase 2", t0)
    mem_report("after phase 2")

    # Build sorted boundary-roots GPU array for Phase 4 interior/boundary split
    if len(g_uf_keys) > 0:
        self_root_mask    = g_uf_keys == g_uf_vals
        boundary_roots_gpu = cp.unique(cp.concatenate([
            g_uf_vals,
            g_uf_keys[self_root_mask],
        ]))
        boundary_roots_np = cp.asnumpy(boundary_roots_gpu)
        del boundary_roots_gpu, self_root_mask
    else:
        boundary_roots_np = np.array([], dtype=np.int64)

    print(f"  Unique boundary roots: {len(boundary_roots_np):,}", flush=True)

    # ╔══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 3 — GPU tile resolution (streaming)                          ║
    # ╚══════════════════════════════════════════════════════════════════════╝
    print("\n--- Phase 3: GPU tile resolution ---")
    t0 = time.time()

    for i, task in enumerate(tasks):
        tid = task[0]
        resolve_tile_gpu(
            tid          = tid,
            temp_dir     = TEMP_DIR,
            resolved_dir = RESOLVED_DIR,
            g_uf_keys    = g_uf_keys,
            g_uf_vals    = g_uf_vals,
            g_pc_keys    = g_pc_keys,
            g_pc_vals    = g_pc_vals,
        )
        if (i + 1) % 100 == 0:
            print(f"  Tiles resolved: {i + 1}/{num_tiles}", flush=True)
            mem_report()

    del g_uf_keys, g_uf_vals, g_pc_keys, g_pc_vals
    cp.cuda.Stream.null.synchronize()
    shutil.rmtree(TEMP_DIR)
    gc.collect()

    timing("Phase 3", t0)
    mem_report("after phase 3")

    # ╔══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 4 — GPU stats accumulation                                   ║
    # ╚══════════════════════════════════════════════════════════════════════╝
    print("\n--- Phase 4: Stats accumulation ---")
    t0 = time.time()

    total_clusters = np.int64(0)
    total_area     = np.int64(0)
    total_perim    = np.int64(0)
    min_area       = np.iinfo(np.int64).max
    max_area       = np.int64(0)
    min_perim      = np.iinfo(np.int64).max
    max_perim      = np.int64(0)

    boundary_acc: dict[int, list] = {}

    g_br = cp.asarray(np.sort(boundary_roots_np)) if len(boundary_roots_np) > 0 \
           else cp.array([], dtype=cp.int64)
    del boundary_roots_np

    for rfile in sorted(RESOLVED_DIR.glob("resolved_*.npz")):
        data   = np.load(rfile)
        g_roots  = cp.asarray(data["roots"])
        g_areas  = cp.asarray(data["areas"])
        g_perims = cp.asarray(data["perims"])

        # Boundary mask via sorted GPU lookup
        if len(g_br) > 0:
            pos    = cp.searchsorted(g_br, g_roots)
            pos    = cp.clip(pos, 0, len(g_br) - 1)
            is_bnd = g_br[pos] == g_roots
        else:
            is_bnd = cp.zeros(len(g_roots), dtype=bool)

        is_int = ~is_bnd

        # Interior — reduce on GPU
        int_areas  = g_areas[is_int]
        int_perims = g_perims[is_int]
        n_int      = int(int_areas.shape[0])

        if n_int > 0:
            total_clusters += n_int
            total_area     += int(cp.sum(int_areas))
            total_perim    += int(cp.sum(int_perims))
            min_area        = min(min_area,  int(cp.min(int_areas)))
            max_area        = max(max_area,  int(cp.max(int_areas)))
            min_perim       = min(min_perim, int(cp.min(int_perims)))
            max_perim       = max(max_perim, int(cp.max(int_perims)))

        # Boundary — defer to small CPU accumulator
        for root, area, perim in zip(
            cp.asnumpy(g_roots[is_bnd]).tolist(),
            cp.asnumpy(g_areas[is_bnd]).tolist(),
            cp.asnumpy(g_perims[is_bnd]).tolist(),
        ):
            if root in boundary_acc:
                boundary_acc[root][0] += area
                boundary_acc[root][1] += perim
            else:
                boundary_acc[root] = [area, perim]

        del g_roots, g_areas, g_perims, is_bnd, is_int, int_areas, int_perims
        rfile.unlink()

    del g_br

    # Flush boundary accumulator on GPU
    print(f"  Flushing {len(boundary_acc):,} boundary clusters...", flush=True)
    if boundary_acc:
        g_ba = cp.asarray(np.array([v[0] for v in boundary_acc.values()], dtype=np.int64))
        g_bp = cp.asarray(np.array([v[1] for v in boundary_acc.values()], dtype=np.int64))
        total_clusters += len(boundary_acc)
        total_area     += int(cp.sum(g_ba))
        total_perim    += int(cp.sum(g_bp))
        min_area        = min(min_area,  int(cp.min(g_ba)))
        max_area        = max(max_area,  int(cp.max(g_ba)))
        min_perim       = min(min_perim, int(cp.min(g_bp)))
        max_perim       = max(max_perim, int(cp.max(g_bp)))
        del g_ba, g_bp

    del boundary_acc
    gc.collect()
    shutil.rmtree(RESOLVED_DIR)

    timing("Phase 4", t0)
    mem_report("after phase 4")

    # ╔══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 5 — output                                                   ║
    # ╚══════════════════════════════════════════════════════════════════════╝
    print("\n--- Phase 5: Stats ---")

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
    print(f"\nTotal time: {int(elapsed // 60)}m {int(elapsed % 60)}s")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ENTRY POINT                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    main(8192, 30, 0.5)