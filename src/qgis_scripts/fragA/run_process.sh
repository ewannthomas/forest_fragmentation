#!/bin/bash
PROJECT_ROOT=$1
SETUP_DIR=$2
PERCENT_DEFOREST=$3
PIXEL_RESOLUTION=$4
JOB_SLOT=$5


# ---- ENVIRONMENT SETUP ----
export QGIS_CUSTOM_CONFIG_PATH="/tmp/qgis_profile_$JOB_SLOT"
export QT_QPA_PLATFORM=offscreen  # Required for headless QGIS
export GISBASE="/usr/lib/grass78"

# ---- ENABLE GRASS PROVIDER ----
# This was the missing link to make 'grass:r.clump' visible
qgis_process plugins enable grassprovider > /dev/null 2>&1

# ---- SETUP DATA PATHS ----
read -r TARGET_DB_DIR \
        RAND_RAST \
        TRANS_RAST \
        CLUMP_RAST \
        CLUMP_TAB \
        OUTFILE \
        ESTIMATE__CLUMP_PIXELS \
        CALCULATE__CLUMP_AREA \
        LOG_FILE \
        <<< \
"$("$SETUP_DIR" "$PROJECT_ROOT" "$PERCENT_DEFOREST" "$PIXEL_RESOLUTION" "$JOB_SLOT")"

exec > "$LOG_FILE" 2>&1
echo "--- Job $JOB_SLOT Started: $(date) ---"

# --- 3. HELPER FUNCTION: Wait for stable output ---
wait_for_file_stable() {
    local file_path="$1"
    local max_retries=500
    local stable_count=0
    local prev_size=-1
    local curr_size=0

    echo "Monitoring write status of $file_path..."

    while [ $stable_count -lt 3 ]; do
        if [ ! -f "$file_path" ]; then
            sleep 2
            continue
        fi

        curr_size=$(stat -c%s "$file_path")
        if [ "$curr_size" -eq "$prev_size" ]; then
            ((stable_count++))
        else
            stable_count=0
            prev_size=$curr_size
            echo "File is growing ($curr_size bytes)..."
        fi

        ((max_retries--))
        if [ $max_retries -le 0 ]; then
            echo "TIMEOUT: $file_path never stabilized."
            return 1
        fi
        sleep 2
    done
    return 0
}



# ---- 1. BINARY RASTER (GDAL) ----
qgis_process run gdal:rastercalculator \
    --INPUT_A="$RAND_RAST" \
    --BAND_A=1 \
    --FORMULA="numpy.where(A<=$PERCENT_DEFOREST,1,0)" \
    --NO_DATA=1 \
    --RTYPE=1 \
    --OUTPUT="$TRANS_RAST" \
    --CREATION_OPTIONS="BIGTIFF=YES|COMPRESS=LZW|PREDICTOR=2|TILED=YES|NUM_THREADS=8|BLOCKXSIZE=512|BLOCKYSIZE=512" \
    > /dev/null 2>&1

# ---- 2. GRASS CLUMPING ----
# Now that the plugin is enabled, this algorithm will be found
qgis_process run grass:r.clump \
    --input="$TRANS_RAST" \
    --threshold=0 \
    --title="clumped" \
    -d=false \
    --output="$CLUMP_RAST"



# The Gatekeeper
if ! wait_for_file_stable "$CLUMP_RAST"; then
    echo "ERROR: File $CLUMP_RAST failed to stabilize."
    exit 1
fi


python3 "$ESTIMATE__CLUMP_PIXELS" "$CLUMP_RAST" "$CLUMP_TAB"
python3 "$CALCULATE__CLUMP_AREA" "$CLUMP_TAB" "$OUTFILE" "$PIXEL_RESOLUTION"



# ---- CLEANUP JOB DATA ----
# Only remove the heavy data folder if the JSON result is valid and not empty
# if [ -s "$OUTFILE" ]; then
#     echo "Job $JOB_SLOT: Success. Deleting heavy rasters in $TARGET_DB_DIR"
#     rm -r "$TARGET_DB_DIR"
# else
#     # If the file is missing or 0 bytes, we keep the folder so you can debug
#     echo "Job $JOB_SLOT: ERROR. $OUTFILE is missing/empty. Keeping data for debug."
#     exit 1
# fi