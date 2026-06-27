import numpy as np
from osgeo import gdal
import pyarrow as pa
import pyarrow.parquet as pq
import sys

RASTER_PATH = sys.argv[1]
PARQUET_PATH = sys.argv[2]

ds = gdal.Open(RASTER_PATH)
band = ds.GetRasterBand(1)
xsize, ysize = ds.RasterXSize, ds.RasterYSize
block_x, block_y = band.GetBlockSize()
NODATA = int(band.GetNoDataValue()) if band.GetNoDataValue() is not None else None

# Get max clump ID
_, max_id, _, _ = band.ComputeStatistics(False)
max_id = int(max_id)

pixel_counts = np.zeros(max_id + 1, dtype=np.int64)
boundary_counts = np.zeros(max_id + 1, dtype=np.int64)

total_blocks = ((ysize + block_y - 1) // block_y) * ((xsize + block_x - 1) // block_x)
processed = 0

for y in range(0, ysize, block_y):
    y0 = max(0, y - 1)
    y1 = min(ysize, y + block_y + 1)

    for x in range(0, xsize, block_x):
        x0 = max(0, x - 1)
        x1 = min(xsize, x + block_x + 1)

        chunk = band.ReadAsArray(x0, y0, x1 - x0, y1 - y0).astype(np.int64)

        # Core region excluding overlap
        cy0 = y - y0
        cy1 = cy0 + min(block_y, ysize - y)
        cx0 = x - x0
        cx1 = cx0 + min(block_x, xsize - x)
        core = chunk[cy0:cy1, cx0:cx1]

        # Pixel counts
        valid = core[core != NODATA] if NODATA is not None else core.ravel()
        np.add.at(pixel_counts, valid, 1)

        # Boundary detection via 3x3 kernel
        center = chunk[1:-1, 1:-1]
        is_boundary = np.zeros(center.shape, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                if dy == 1 and dx == 1:
                    continue
                nb = chunk[dy:dy+center.shape[0], dx:dx+center.shape[1]]
                is_boundary |= (nb != center)

        core_b = is_boundary[cy0-1:cy1-1, cx0-1:cx1-1]
        core_ids = center[cy0-1:cy1-1, cx0-1:cx1-1]
        valid_b = core_ids[(core_b) & (core_ids != NODATA)]
        np.add.at(boundary_counts, valid_b, 1)

        processed += 1
        # if processed % 100 == 0:
        #     print(f"{processed}/{total_blocks} blocks ({100*processed//total_blocks}%)")

# Write Parquet
# Write Parquet in chunks to avoid memory spike
valid_ids = np.nonzero(pixel_counts)[0]
print(f"Writing {len(valid_ids)} clumps to Parquet...")

chunk_size = 1_000_000
writer = None

for i in range(0, len(valid_ids), chunk_size):
    id_chunk = valid_ids[i:i+chunk_size]
    batch = pa.table({
        'clump_id': pa.array(id_chunk.astype(np.int64)),
        'pixel_count': pa.array(pixel_counts[id_chunk].astype(np.int64)),
        'boundary_pixels': pa.array(boundary_counts[id_chunk].astype(np.int64)),
    })
    if writer is None:
        writer = pq.ParquetWriter(PARQUET_PATH, batch.schema, compression='snappy')
    writer.write_table(batch)
    # print(f"Written {min(i+chunk_size, len(valid_ids))}/{len(valid_ids)} clumps")

if writer:
    writer.close()
print("Written Parquet to memory.")