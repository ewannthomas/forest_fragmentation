#!/bin/bash

PROJECT_ROOT=$1
PERCENT_DEFOREST=$2     # percentage of deforestation to simulate (e.g., 0.1 for 10%)
PIXEL_RESOLUTION=$3
JOB_SLOT=$4

# defining directories
DATA_DIR="$PROJECT_ROOT/data"
DB_DIR="$DATA_DIR/qgis_dump/fragA/$PIXEL_RESOLUTION"
RESULTS_DIR="$DATA_DIR/results/fragA/$PIXEL_RESOLUTION"
LOG_DIR="$PROJECT_ROOT/logs/fragA/$PIXEL_RESOLUTION/$(date +%Y-%m-%d)" # Human readable date

# --- CREATE DIRECTORIES ---
# Create the nested DB directory structure for intermediate TIFFs
TARGET_DB_DIR="$DB_DIR/$PERCENT_DEFOREST"
mkdir -p "$TARGET_DB_DIR"

# Define the output file path (stays in RESULTS)
mkdir -p $RESULTS_DIR
OUTFILE="$RESULTS_DIR/f_${PERCENT_DEFOREST}.json"

# CREATE LOG FOLDER AND FILE
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/job_${JOB_SLOT}_p${PERCENT_DEFOREST}.log"

# -------- DEFINE RANDOM AND MASK RASTER PATHS ---------
RAND_RAST="$DB_DIR/rand_$PIXEL_RESOLUTION.tiff"

# --- DEFINE RASTER PATHS (Now in TARGET_DB_DIR) ---
TRANS_RAST="$TARGET_DB_DIR/translated_$PIXEL_RESOLUTION.tiff"
CLUMP_RAST="$TARGET_DB_DIR/clumped_$PIXEL_RESOLUTION.tiff"
CLUMP_TAB="$TARGET_DB_DIR/clumped_$PIXEL_RESOLUTION.parquet"


# --- DEFINE PROCESS SCRIPTS ---
ESTIMATE__CLUMP_PIXELS="$PROJECT_ROOT/src/qgis_scripts/fragA/estimate_clump_pixels.py"
CALCULATE__CLUMP_AREA="$PROJECT_ROOT/src/qgis_scripts/fragA/calculate_clump_area.py"



echo $TARGET_DB_DIR \
    $RAND_RAST \
    $TRANS_RAST \
    $CLUMP_RAST \
    $CLUMP_TAB \
    $OUTFILE \
    $ESTIMATE__CLUMP_PIXELS \
    $CALCULATE__CLUMP_AREA \
    $LOG_FILE
