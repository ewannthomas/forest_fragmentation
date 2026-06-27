#!/bin/bash

# --- POSITIONAL ARGUMENT RECEIVERS ---

PROTECTED_FOREST=$1
RANDOM_PERCENT=$2

RAND_RAST=$3
GRID_VECT_SUBSET=$4
RANDOM_VECT=$5

RAND_MASKED=$6
MASK_UPDATED_RAST=$7
BINARY_RAST=$8
FILLED_RAST=$9
TRANS_RAST=${10}
CLUMP_RAST=${11}
CLUMP_TAB=${12}

OUTFILE=${13}

ESTIMATE_FRACTIONS=${14}

# Extracting random grid polygons
PERCENT_PROTECTED_FOREST=$(printf "%.2f" $(echo "$PROTECTED_FOREST * 100" | bc -l))

qgis_process run native:randomextract \
    --INPUT="$GRID_VECT_SUBSET" \
    --METHOD=1 \
    --NUMBER=$PERCENT_PROTECTED_FOREST \
    --OUTPUT="$RANDOM_VECT"

# Masking the pixels where protected forest grids exist
qgis_process run grass:r.mask.vect \
    ---i=true \
    --vector="$RANDOM_VECT" \
    --input="$RAND_RAST" \
    --output="$RAND_MASKED"


# creating a raster that takes masked raster and updates a uniform distribution between 0 and 1 using a custom script. This raster will be used to create binary raster based on the threshold of protected forest percentage.
qgis_process run script:fragpuniformrandraster \
    --INPUT="$RAND_MASKED" \
    --OUTPUT="$MASK_UPDATED_RAST"

# 1 => Deforested
# 0 => Forest
# Apply thresholding to create binary raster
qgis_process run native:rastercalc \
    --LAYERS="$MASK_UPDATED_RAST" \
    --EXPRESSION="(\"$(basename "$MASK_UPDATED_RAST" .tiff)@1\" <= $RANDOM_PERCENT) * 1" \
    --OUTPUT="$BINARY_RAST"


python3 "$ESTIMATE_FRACTIONS" \
    --INPUT="$BINARY_RAST"


qgis_process run native:fillnodata \
    --INPUT="$BINARY_RAST" \
    --BAND=1 \
    --FILL_VALUE=0 \
    --OUTPUT="$FILLED_RAST"

python3 "$ESTIMATE_FRACTIONS" \
    --INPUT="$FILLED_RAST"

qgis_process run grass7:r.null \
    --map="$FILLED_RAST" \
    --setnull="1" \
    --output="$TRANS_RAST"

qgis_process run grass7:r.clump \
    --input="$TRANS_RAST" \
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



