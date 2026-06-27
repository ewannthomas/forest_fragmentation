import pyarrow.parquet as pq
import pyarrow.compute as pc
import json
import sys


# PARQUET_PATH = "/home/bippw1/bipp/ncount/frag/data/qgis_dump/fragA/30/0.01/clumped_30.parquet"
# OUTFILE="/home/bippw1/bipp/ncount/frag/data/results/fragA/30/test.json"

PARQUET_PATH = sys.argv[1]
OUTFILE = sys.argv[2]
PIXEL_SIZE = int(sys.argv[3])

# 1. Read the columns from the Parquet file
table = pq.read_table(PARQUET_PATH, columns=['pixel_count', 'boundary_pixels'])
pixel_counts = table['pixel_count']
bound_pixels = table['boundary_pixels']

# 2. Vectorized Calculations
# Area (m2) = pixels * 900
area_m2 = pc.multiply(pixel_counts, (PIXEL_SIZE**2))
# Perimeter (m) = external edges * 30
perimeter_m = pc.multiply(bound_pixels, PIXEL_SIZE)

# 3. Compile Stats into a structured Dictionary
stats = {
    "total_fragments": len(table),
    "pixels_per_clump": {
        "min": int(pc.min(pixel_counts).as_py()),
        "max": int(pc.max(pixel_counts).as_py()),
        "mean": round(pc.mean(pixel_counts).as_py(), 2)
    },
    "area_m2": {
        "total": round(pc.sum(area_m2).as_py(), 2),
        "mean": round(pc.mean(area_m2).as_py(), 2),
        "min": round(pc.min(area_m2).as_py(), 2),
        "max": round(pc.max(area_m2).as_py(), 2)
    },
    "perimeter_m": {
        "total": round(pc.sum(perimeter_m).as_py(), 2),
        "mean": round(pc.mean(perimeter_m).as_py(), 2),
        "min": round(pc.min(perimeter_m).as_py(), 2),
        "max": round(pc.max(perimeter_m).as_py(), 2)
    }
}

# 4. Save to JSON
with open(OUTFILE, 'w') as f:
    json.dump(stats, f, indent=4)

print(f"Fragment stats saved to {OUTFILE}")
