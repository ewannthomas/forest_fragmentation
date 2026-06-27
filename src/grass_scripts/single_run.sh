#!/bin/bash
# Usage: ./single_run.sh arg1<float>


#defining directories
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." && pwd )"
GRASSDB="$PROJECT_ROOT/grassdb"
DATA_DIR="$PROJECT_ROOT/data/temp"
RESULTS_DIR="$DATA_DIR/results"

PERCENT=$1
MAPSET="p_$(echo $PERCENT | sed 's/\.//')"
OUTFILE="$RESULTS_DIR/$MAPSET.csv"
LOCATION="$GRASSDB/ea_6933"


#initiating grass location
time grass -c "$LOCATION/$MAPSET" --exec bash -c "

    g.region raster=temp_30m@map_main

    r.mapcalc 'temp_calc = if(temp_30m@map_main<$PERCENT, 1, 0)' --overwrite

    r.neighbors input=temp_calc output=temp_neighbor method=maximum size=3 --overwrite

    r.null map=temp_neighbor setnull=0 --overwrite

    r.clump input=temp_neighbor output=temp_clumped --overwrite

    r.stats -c -p input=temp_clumped separator=',' nsteps=2 null_value='#' > $OUTFILE 
    "\
&& rm -rf "$LOCATION/$MAPSET"