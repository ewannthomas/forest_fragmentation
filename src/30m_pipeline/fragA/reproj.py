from pyproj import Transformer
import math
from rasterio.crs import CRS as RasterioCRS
from rasterio.transform import from_bounds

def main(PIXEL_RESOLUTION):
    # Define the bounds in EPSG:4326 (lon/lat):
    min_lon, min_lat = 60, 0
    max_lon, max_lat = 100, 40
    res_meters = PIXEL_RESOLUTION

    """
    Converts EPSG:4326 bounds to EPSG:6933 and calculates 
    raster grid width/height based on target resolution.
    """
    # Initialize transformer (4326 to 6933)
    # always_xy=True ensures we handle (lon, lat) consistently
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)

    # Transform the four corners
    x1, y1 = transformer.transform(min_lon, min_lat) # Bottom-Left
    x2, y2 = transformer.transform(max_lon, max_lat) # Top-Right


    # Calculate width and height in pixels
    # We use math.ceil to ensure we cover the entire area
    width = math.ceil((x2 - x1) / res_meters) 
    height = math.ceil((y2 - y1) / res_meters)

    dst_crs = RasterioCRS.from_epsg(6933)

    dst_transform = from_bounds(x1, y1, x2, y2, width, height)


    print(f"Calculated grid dimensions for {PIXEL_RESOLUTION}m resolution:")
    print(f"Width (pixels): {width}")
    print(f"Height (pixels): {height}")
    print(f"Bounds in EPSG:6933: ({x1}, {y1}, {x2}, {y2})")
    
    # 1157836×489483
    #566 billion pixels for 30m resolution
    return width, height, dst_crs, dst_transform

if __name__ == "__main__":
    main()
