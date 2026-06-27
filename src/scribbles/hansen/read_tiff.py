import rasterio
import numpy as np
from pathlib import Path
import geopandas as gpd
from rasterio.mask import mask
import gc

dir_path = Path(__file__).parents[2]

input_paths = list(dir_path.joinpath("data/hansen").glob("*.tif"))

# Load shapefile ONCE
ocean_mask = gpd.read_file(dir_path.joinpath("data/ocean/ocean.shp"))
geometries = ocean_mask.geometry.values


for file in input_paths:
    with rasterio.open(file) as src:
        out_image, out_transform = mask(src, geometries, crop=True, invert=True, nodata=255)
        out_meta = src.meta.copy()

    data = out_image[0]  # shape (H, W), dtype uint8

    mask_nodata = (data == 255)
    mask_low    = (data < 50) & (~mask_nodata)
    mask_forest = (~mask_nodata) & (~mask_low)   # data >= 50

    result = np.empty(data.shape, dtype=np.int8)
    result[mask_nodata] = -1
    result[mask_low]    =  0
    result[mask_forest] =  1

    out_meta.update({
        "height":    out_image.shape[1],
        "width":     out_image.shape[2],
        "transform": out_transform,
        "dtype":     np.int8,
        "nodata":    -1,
        "count":     1,
        "compress":  "lzw",        # or "deflate" / "zstd"
        "predictor": 2,            # horizontal differencing — huge win for continuous rasters
        "tiled":     True,         # tile-based storage instead of strips
        "blockxsize": 512,
        "blockysize": 512,
    })
    output_path = dir_path.joinpath(f"data/hansen/{file.stem}_processed.tif")

    with rasterio.open(output_path, "w", **out_meta) as dst:
        dst.write(result, 1)

    gc.collect()