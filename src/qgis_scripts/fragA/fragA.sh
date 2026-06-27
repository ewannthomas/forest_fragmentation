#!/bin/bash
PIXEL_RESOLUTION=$1

PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../../.." && pwd )"
SRC_DIR="$PROJECT_ROOT/src/qgis_scripts/fragA"
SETUP_DIR="$SRC_DIR/setup_dir.sh"
CREATE_RANDOM_RASTERS="$SRC_DIR/create_random_rasters.sh"
RUN_PROCESS="$SRC_DIR/run_process.sh"

# ---- CREATE RANDOM RASTER ----
read -r RAND_RAST <<< "$("$CREATE_RANDOM_RASTERS" "$PROJECT_ROOT" "$PIXEL_RESOLUTION")"

# ---- CREATE ISOLATED QGIS PROFILES ----
# We create the folder structure QGIS expects for custom config paths
for i in $(seq 1 10); do
    PROF_DIR="/tmp/qgis_profile_$i"
    if [ -d "$PROF_DIR" ]; then
        mkdir -p "$PROF_DIR"
        # Copy the default profile as a template
        cp -r ~/.local/share/QGIS/QGIS3/profiles/default/. "$PROF_DIR/"
    fi
done

# ---- PARALLEL PROCESSING ----
# Using {%} to pass the job slot (1-10) to the worker
time parallel -j 1 --delay 1 --eta \
    "$RUN_PROCESS" \
    "$PROJECT_ROOT" \
    "$SETUP_DIR" \
    {1} \
    "$PIXEL_RESOLUTION" \
    {%} \
    ::: $(seq -f "%.2f" 0.07 0.01 0.07)
