#!/bin/bash

# --- POSITIONAL ARGUMENT RECEIVERS ---

ESTIMATE_FRACTIONS=$1
PERCENT_RANDOM_DEFOREST_CALCULATED=$2
PERCENT_BORDER_DEFOREST_CALCULATED=$3                        

echo "PERC_RANDOM_DEF: $PERCENT_RANDOM_DEFOREST_CALCULATED"
echo "PERC_BORDER_DEF: $PERCENT_BORDER_DEFOREST_CALCULATED"
# Input Rasters
RAND_RAST=$4
# MASK_RAST=$4

# Intermediate Processed Rasters
BINARY_RAST=$5
TRANS_RAST=$6
GROW_RAST=$7
FILLED_RAST=$8
GROW_RAND=$9
BORD_RAST=${10}
BORD_TRANS_RAST=${11}
CLUMP_RAST=${12}
CLUMP_TAB=${13}

# Final Result Output
OUTFILE=${14}

# LOG FILES
BINARY_LOGFILE=${15}
GROWN_LOGFILE=${16}
BORDER_LOGFILE=${17}

# ----- CREATING BINARY RASTER ------
# 1 => Deforested
# 0 => Forest
# Apply thresholding to create binary raster
# all pixels with value less than or equal to random deforestation percentage are classified as deforested (1) and the rest as forest (0)
qgis_process run native:rastercalc \
    --LAYERS="$RAND_RAST" \
    --EXPRESSION="(\"$(basename "$RAND_RAST" .tiff)@1\"<=$PERCENT_RANDOM_DEFOREST_CALCULATED) * 1" \
    --OUTPUT="$BINARY_RAST"

python3 "$ESTIMATE_FRACTIONS" \
    --INPUT="$BINARY_RAST" \
    --OUTPUT="$BINARY_LOGFILE"

qgis_process run grass7:r.null \
    --map="$BINARY_RAST" \
    --setnull="0" \
    --output="$TRANS_RAST"

qgis_process run grass7:r.grow \
    --input="$TRANS_RAST" \
    --radius=1.5 \
    --old=1 \
    --new=99 \
    --output="$GROW_RAST"

BORDER_THRESHOLD=$(python3 "$ESTIMATE_FRACTIONS" \
    --INPUT="$GROW_RAST" \
    --OUTPUT="$GROWN_LOGFILE" \
    --find-border \
    --BORDER_PERCENT=$PERCENT_BORDER_DEFOREST_CALCULATED
)

qgis_process run native:fillnodata \
    --INPUT="$GROW_RAST" \
    --BAND=1 \
    --FILL_VALUE=0 \
    --OUTPUT="$FILLED_RAST"

# creating a raster that takes masked raster and updates a uniform distribution between 0 and 1
qgis_process run script:convertvaluetorandom \
    --INPUT="$FILLED_RAST" \
    --TARGET_VALUE=99 \
    --OUTPUT="$GROW_RAND"

#if less than or equal to border threshold, assign to 0 (forest), else 1 (deforested)
qgis_process run gdal:rastercalculator \
    --INPUT_A="$GROW_RAND" \
    --BAND_A=1 \
    --FORMULA="numpy.where((A == 0) | (A == 1), A, numpy.where(A <= $BORDER_THRESHOLD, 1, 0))" \
    --RTYPE=1 \
    --OUTPUT="$BORD_RAST"

python3 "$ESTIMATE_FRACTIONS" \
    --INPUT="$BORD_RAST" \
    --OUTPUT="$BORDER_LOGFILE"

qgis_process run grass7:r.null \
    --map="$BORD_RAST" \
    --setnull="1" \
    --output="$BORD_TRANS_RAST"

qgis_process run grass7:r.clump \
    --input="$BORD_TRANS_RAST" \
    --title="clumped" \
    -d=false \
    --output="$CLUMP_RAST"

qgis_process run native:rasterlayerzonalstats \
    --INPUT=$CLUMP_RAST \
    --BAND=1 \
    --ZONES=$CLUMP_RAST \
    --ZONES_BAND=1 \
    --OUTPUT_TABLE=$CLUMP_TAB

qgis_process run native:basicstatisticsforfields \
    --INPUT_LAYER=$CLUMP_TAB \
    --FIELD_NAME=m2 \
    --OUTPUT=$OUTFILE

