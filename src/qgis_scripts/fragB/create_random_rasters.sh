#!/bin/bash

PIXEL_RESOLUTION=$1
RAND_RAST=$2
MASK_RAST=$3

# Your inputs in Degrees (WGS84)
W_LONG=60.0
E_LONG=100.0
S_LAT=0.0
N_LAT=40.0

# 1. Transform the Bottom-Left corner (West, South)
read -r XMIN YMIN <<< $(echo "$W_LONG $S_LAT" | gdaltransform -s_srs EPSG:4326 -t_srs EPSG:6933 | awk '{print $1, $2}')

# 2. Transform the Top-Right corner (East, North)
read -r XMAX YMAX <<< $(echo "$E_LONG $N_LAT" | gdaltransform -s_srs EPSG:4326 -t_srs EPSG:6933 | awk '{print $1, $2}')

# 3. Construct the clean Extent string for QGIS
# Note: native:createrandom... usually wants xmin, xmax, ymin, ymax
EXTENT_6933="$XMIN,$XMAX,$YMIN,$YMAX [EPSG:6933]"

if [ ! -f "$RAND_RAST" ]; then
    qgis_process run native:createrandomuniformrasterlayer \
        --EXTENT="$EXTENT_6933" \
        --TARGET_CRS="EPSG:6933" \
        --PIXEL_SIZE=$PIXEL_RESOLUTION \
        --LOWER_BOUND=0 \
        --UPPER_BOUND=1 \
        --OUTPUT_TYPE=5 \
        --OUTPUT=$RAND_RAST
fi
    
# if [ ! -f "$MASK_RAST" ]; then
#     qgis_process run native:createrandomuniformrasterlayer \
#         --EXTENT="$EXTENT_6933" \
#         --TARGET_CRS="EPSG:6933" \
#         --PIXEL_SIZE=$PIXEL_RESOLUTION \
#         --LOWER_BOUND=0 \
#         --UPPER_BOUND=1 \
#         --OUTPUT_TYPE=5 \
#         --OUTPUT="$MASK_RAST"
# fi