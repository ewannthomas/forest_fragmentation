#!/bin/bash

# PARAMETERS
PERCENT_DEFOREST=$1     # percentage of forest cover
PERCENT_BORDER_DEFOREST=$2     # percentage of border forest
PIXEL_RESOLUTION=$3

# Defining directories
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../../.." && pwd )"
SRC_DIR="$PROJECT_ROOT/src/qgis_scripts/fragB"
SETUP_DIR="$SRC_DIR/setup_dir.sh"
CREATE_RANDOM_RATSERS="$SRC_DIR/create_random_rasters.sh"
RUN_PROCESS="$SRC_DIR/run_process.sh"
CALCULATE_PERCENTAGES="$SRC_DIR/calculate_percentages.py"
ESTIMATE_FRACTIONS="$SRC_DIR/estimate_pixels_fractions.py"


# ---- SETUP ENV AND DIRECTORIES ----
read -r DB_DIR \
        PERCENT_RANDOM_DEFOREST_CALCULATED \
        PERCENT_BORDER_DEFOREST_CALCULATED \
        RAND_RAST \
        BINARY_RAST \
        TRANS_RAST \
        GROW_RAST \
        FILLED_RAST \
        GROW_RAND \
        BORD_RAST \
        BORD_TRANS_RAST \
        CLUMP_RAST \
        CLUMP_TAB \
        OUTFILE \
        BINARY_LOGFILE \
        GROWN_LOGFILE \
        BORDER_LOGFILE \
        <<< \
"$("$SETUP_DIR" "$PROJECT_ROOT" "$PERCENT_DEFOREST" "$PERCENT_BORDER_DEFOREST" "$PIXEL_RESOLUTION" "$CALCULATE_PERCENTAGES")"

# ---- CREATE RANDOM AND MASK RASTERS ----
"$CREATE_RANDOM_RATSERS" "$PIXEL_RESOLUTION" "$RAND_RAST" "$MASK_RAST"


# ---- CREATE PROCESSING RASTERS ----
"$RUN_PROCESS" \
    "$ESTIMATE_FRACTIONS" \
    "$PERCENT_RANDOM_DEFOREST_CALCULATED" \
    "$PERCENT_BORDER_DEFOREST_CALCULATED" \
    "$RAND_RAST" \
    "$BINARY_RAST" \
    "$TRANS_RAST" \
    "$GROW_RAST" \
    "$FILLED_RAST" \
    "$GROW_RAND" \
    "$BORD_RAST" \
    "$BORD_TRANS_RAST" \
    "$CLUMP_RAST" \
    "$CLUMP_TAB" \
    "$OUTFILE" \
    "$BINARY_LOGFILE" \
    "$GROWN_LOGFILE" \
    "$BORDER_LOGFILE"

# rm -r $DB_DIR