import sys
import json
import argparse
from qgis.core import QgsApplication
from osgeo import gdal
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--INPUT", help="Input raster path")
parser.add_argument("--OUTPUT", help="Output JSON path", default=None)
parser.add_argument("--find-border", action="store_true", default=False)
parser.add_argument("--BORDER_PERCENT", type=float, default=None)
args = parser.parse_args()

QgsApplication.setPrefixPath("/usr", True)
app = QgsApplication([], False)
app.initQgis()

def raster_value_counts(raster_path, output_path, find_border, border_percent):
    ds = gdal.Open(raster_path)
    band = ds.GetRasterBand(1)
    
    flat = band.ReadAsArray().flatten()
    values, counts = np.unique(flat, return_counts=True)
    total = counts.sum()

    value_list = [
        {
            "value": int(v),
            "count": int(c),
            "percent": round(float(c / total * 100), 2)
        }
        for v, c in zip(values, counts)
    ]

    result = {
        "total_pixels": int(total),
        "values": value_list
    }

    if output_path is not None:
        # Always write JSON first
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)

    # Print table to stderr so it doesn't pollute shell capture
    print(f"{'Value':>10} {'Count':>12} {'%':>8}", file=sys.stderr)
    print("-" * 34, file=sys.stderr)
    for item in result["values"]:
        print(f"{item['value']:>10} {item['count']:>12,} {item['percent']:>7.12f}%", file=sys.stderr)
    print("-" * 34, file=sys.stderr)
    print(f"{'Total':>10} {result['total_pixels']:>12,} {'100.00%':>8}", file=sys.stderr)

    if find_border:
        border = next((v for v in value_list if v["value"] == 99), None)
        all_border_pixels = border["count"] if border else 0

        if all_border_pixels == 0:
            raise ValueError("No border pixels found in the raster")

        if border_percent is None:
            raise ValueError("BORDER_PERCENT must be provided when find-border is True")

        pixels_to_switch = round(total * border_percent)
        border_remaining = all_border_pixels - pixels_to_switch

        if border_remaining <= 0:
            raise ValueError("Border percent requirement is higher than actual border pixels")

        ratio = pixels_to_switch / all_border_pixels
        print(f"To achieve {border_percent*100}% border pixels, switch {pixels_to_switch} pixels", file=sys.stderr)
        print(f"Setting Uniform Random threshold at: {ratio}", file=sys.stderr)

        return ratio

result = raster_value_counts(args.INPUT, args.OUTPUT, args.find_border, args.BORDER_PERCENT)
if result is not None:
    print(result)  # only this goes to stdout for shell capture

app.exitQgis()