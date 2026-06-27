#!/bin/bash

# PARAMETERS
RANDOM_PERCENT=$1     # percentage of random deforestation
PROTECTED_FOREST=$2     # percentage of protected forest
PIXEL_RESOLUTION=$3

# Defining directories
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../../.." && pwd )"
SRC_DIR="$PROJECT_ROOT/src/qgis_scripts/fragP"
SETUP_DIR="$SRC_DIR/setup_dir.sh"
CREATE_RANDOM_RATSERS="$SRC_DIR/create_random_rasters.sh"
RUN_PROCESS="$SRC_DIR/run_process.sh"
# this script was developed for FRAG B but extended here to check the pixel frequencies
ESTIMATE_FRACTIONS="$PROJECT_ROOT/src/qgis_scripts/fragB/estimate_pixels_fractions.py"

# ---- SETUP ENV AND DIRECTORIES ----
read -r DB_DIR \
        RAND_RAST \
        MASK_VECT \
        GRID_VECT \
        GRID_VECT_SUBSET \
        RANDOM_VECT \
        RAND_MASKED \
        MASK_UPDATED_RAST \
        BINARY_RAST \
        FILLED_RAST \
        TRANS_RAST \
        CLUMP_RAST \
        CLUMP_TAB \
        OUTFILE <<< \
"$("$SETUP_DIR" "$PROJECT_ROOT" "$PROTECTED_FOREST" "$RANDOM_PERCENT" "$PIXEL_RESOLUTION")"


echo "Random percent: $RANDOM_PERCENT"
echo "Protected forest percent: $PROTECTED_FOREST"


# ---- CREATE RANDOM AND MASK RASTERS ----
"$CREATE_RANDOM_RATSERS" "$PIXEL_RESOLUTION" "$RAND_RAST" "$MASK_VECT" "$GRID_VECT" "$GRID_VECT_SUBSET"


# ---- CREATE PROCESSING RASTERS ----
"$RUN_PROCESS" \
    "$PROTECTED_FOREST" \
    "$RANDOM_PERCENT" \
    "$RAND_RAST" \
    "$GRID_VECT_SUBSET" \
    "$RANDOM_VECT" \
    "$RAND_MASKED" \
    "$MASK_UPDATED_RAST" \
    "$BINARY_RAST" \
    "$FILLED_RAST" \
    "$TRANS_RAST" \
    "$CLUMP_RAST" \
    "$CLUMP_TAB" \
    "$OUTFILE" \
    "$ESTIMATE_FRACTIONS"

# # rm -r $DB_DIR