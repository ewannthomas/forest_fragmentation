from qgis.processing import alg
from osgeo import gdal
import numpy as np

@alg(name='convertvaluetorandom', label='Convert specific pixel value to uniform random distribution',
     group='rastercreation', group_label='Raster creation')
@alg.input(type=alg.RASTER_LAYER, name='INPUT', label='Raster input')
@alg.input(type=alg.NUMBER, name='TARGET_VALUE', label='Pixel value to convert (required)')
@alg.input(type=alg.RASTER_LAYER_DEST, name='OUTPUT', label='Raster output')
def convertvaluetorandom(instance, parameters, context, feedback, inputs):
    """
    Convert all pixels with a specific value to random uniform(0,1)
    """
    file_path = instance.parameterAsRasterLayer(parameters, 'INPUT', context).source()
    
    # Check if TARGET_VALUE was provided
    if 'TARGET_VALUE' not in parameters or parameters['TARGET_VALUE'] is None:
        raise ValueError("TARGET_VALUE is required. Please specify a pixel value to convert.")
    
    target_value = instance.parameterAsDouble(parameters, 'TARGET_VALUE', context)
    out_path = instance.parameterAsOutputLayer(parameters, 'OUTPUT', context)

    if feedback.isCanceled():
        return {}

    ds_in = gdal.Open(file_path)
    band = ds_in.GetRasterBand(1)
    arr = band.ReadAsArray()
    nodata = band.GetNoDataValue()
    
    feedback.pushInfo(f"Original dtype: {arr.dtype}")
    feedback.pushInfo(f"NoData value: {nodata}")
    feedback.pushInfo(f"Target value to replace: {target_value}")
    
    # Convert to float32
    arr = arr.astype(np.float32)
    
    # Find pixels matching target value
    target_mask = np.isclose(arr, target_value)
    N = target_mask.sum()
    
    feedback.pushInfo(f"Pixels matching target value: {N}")
    
    if N == 0:
        feedback.pushWarning(f"No pixels found with value {target_value}")
    
    # Assign random values only to target pixels
    arr[target_mask] = np.random.uniform(0, 1, N)
    
    # Create output as float32
    driver = gdal.GetDriverByName('GTiff')
    ds_out = driver.Create(out_path, ds_in.RasterXSize, ds_in.RasterYSize, 1, gdal.GDT_Float32)
    ds_out.SetGeoTransform(ds_in.GetGeoTransform())
    ds_out.SetProjection(ds_in.GetProjection())
    ds_out.GetRasterBand(1).WriteArray(arr)
    if nodata is not None:
        ds_out.GetRasterBand(1).SetNoDataValue(nodata)
    ds_out.FlushCache()
    ds_out = None
    ds_in = None

    return {'OUTPUT': out_path}