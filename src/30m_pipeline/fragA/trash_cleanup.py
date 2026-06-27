

from pathlib import Path


def get_dir_paths(PIXEL_RESOLUTION, THRESHOLD):
    dir_path = Path(__file__).parents[3]
    holding_dir = dir_path.joinpath(f"data/fragA/{PIXEL_RESOLUTION}/{THRESHOLD}")
    results_dir = dir_path.joinpath(f"data/results/fragA/{PIXEL_RESOLUTION}")
    temp_dir = holding_dir.joinpath(f"frag_tiles")
    output_json = results_dir.joinpath(f"df_{THRESHOLD}.json")

    return holding_dir, temp_dir, output_json

def main(PIXEL_RESOLUTION, THRESHOLD):

    holding_dir, temp_dir, output_json = get_dir_paths(PIXEL_RESOLUTION, THRESHOLD)

    if output_json.exists():
        print("Cleaning up holding directory for threshold:", THRESHOLD)
        print("_________________________________________________________________________________")
        # Remove all files in the holding directory
        for file in holding_dir.glob("*"):
            file.unlink()
        # temp_dir.rmdir()  # Remove the temp directory if it exists
        # Remove the holding directory itself
        holding_dir.rmdir()
