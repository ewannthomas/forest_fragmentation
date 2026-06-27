#!/bin/bash

PIXEL_RESOLUTION=$1
RAND_RAST=$2
MASK_VECT=$3
GRID_VECT=$4
GRID_VECT_SUBSET=$5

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

# Creating constant pixel raster
if [ ! -f "$RAND_RAST" ]; then
    qgis_process run native:createconstantrasterlayer \
        --EXTENT="$EXTENT_6933" \
        --TARGET_CRS="EPSG:6933" \
        --PIXEL_SIZE=$PIXEL_RESOLUTION \
        --NUMBER=99 \
        --OUTPUT_TYPE=5 \
        --OUTPUT="$RAND_RAST"
fi

# Creating Extent Vector Layer to use as Mask for GRID
if [ ! -f "$MASK_VECT" ]; then
    qgis_process run native:extenttolayer \
        --INPUT="$EXTENT_6933" \
        --OUTPUT="$MASK_VECT"
fi

# Creating GRID with 10,000 ha area
# HSPACING AND VSPACING parameters are constant irrespective of pixel resoltuion. 
# Current protected forest area set at 10,000 hectares
if [ ! -f "$GRID_VECT" ]; then
    qgis_process run native:creategrid \
        --TYPE=2 \
        --EXTENT="$EXTENT_6933" \
        --HSPACING=14142 \
        --VSPACING=7071 \
        --HOVERLAY=0 \
        --VOVERLAY=0 \
        --CRS='EPSG:6933' \
        --OUTPUT="$GRID_VECT"
fi

# Extracting GRIDS within EXTENT layer
if [ ! -f "$GRID_VECT_SUBSET" ]; then
    qgis_process run native:clip \
        --INPUT="$GRID_VECT" \
        --OVERLAY="$MASK_VECT" \
        --OUTPUT="$GRID_VECT_SUBSET"
fi
