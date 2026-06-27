import pyarrow.parquet as pq
import pyarrow.compute as pc
import json
from pathlib import Path



# define directory paths relative to this script's location
def get_dir_paths(PIXEL_RESOLUTION, THRESHOLD):
    dir_path = Path(__file__).parents[3]

    holding_dir = dir_path.joinpath(f"data/fragA/{PIXEL_RESOLUTION}/{THRESHOLD}")
    results_dir = dir_path.joinpath(f"data/results/fragA/{PIXEL_RESOLUTION}")
    results_dir.mkdir(parents=True, exist_ok=True)

    input_parquet = holding_dir.joinpath(f"clusters_{PIXEL_RESOLUTION}.parquet")
    
    output_json = results_dir.joinpath(f"df_{THRESHOLD}.json")
    return input_parquet, output_json


def main(PIXEL_RESOLUTION, THRESHOLD):

    PARQUET_PATH, OUTFILE = get_dir_paths(PIXEL_RESOLUTION, THRESHOLD)

    # 1. Read the columns from the Parquet file
    table = pq.read_table(PARQUET_PATH, columns=['area_pixels', 'boundary_pixels'])
    pixel_counts = table['area_pixels']
    bound_pixels = table['boundary_pixels']

    # 2. Vectorized Calculations
    # Area (m2) = pixels * 900
    area_m2 = pc.multiply(pixel_counts, (PIXEL_RESOLUTION**2))
    # Perimeter (m) = external edges * 30
    perimeter_m = pc.multiply(bound_pixels, PIXEL_RESOLUTION)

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

if __name__ == "__main__":
    main()