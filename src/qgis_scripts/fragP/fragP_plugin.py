from qgis.processing import alg
from osgeo import gdal
import numpy as np

@alg(name='fragpuniformrandraster', label='Create a uniform raster after ignoring NoData pixels',
     group='rastercreation', group_label='Raster creation')
@alg.input(type=alg.RASTER_LAYER, name='INPUT', label='Raster input')
@alg.input(type=alg.RASTER_LAYER_DEST, name='OUTPUT', label='Raster output')
def fragpuniformrandraster(instance, parameters, context, feedback, inputs):
    """
    Algorithm to ignore NoData pixels while computing Random Uniform Distribution
    """
    file_path = instance.parameterAsRasterLayer(parameters, 'INPUT', context).source()
    out_path = instance.parameterAsOutputLayer(parameters, 'OUTPUT', context)

    if feedback.isCanceled():
        return {}

    ds_in = gdal.Open(file_path)
    arr = ds_in.GetRasterBand(1).ReadAsArray()
    valid_mask = ~np.isnan(arr)
    N = valid_mask.sum()
    out_array = np.full(arr.shape, np.nan, dtype=np.float32)
    out_array[valid_mask] = np.random.uniform(0, 1, N)

    ds_out = gdal.GetDriverByName('GTiff').CreateCopy(out_path, ds_in, strict=0)
    ds_out.GetRasterBand(1).WriteArray(out_array)
    ds_out.GetRasterBand(1).SetNoDataValue(float('nan'))
    ds_out.FlushCache()
    ds_out = None
    ds_in = None

    feedback.pushInfo(f"Done! Valid pixels: {N}")
    return None