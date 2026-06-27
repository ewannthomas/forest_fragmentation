#!/bin/bash
# Usage: ./setup_env.sh 

#defining directories
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." && pwd )"
GRASSDB="$PROJECT_ROOT/grassdb"
DATA_DIR="$PROJECT_ROOT/data/temp"

SOURCE_RASTER="$DATA_DIR/temp.tiff"

LOCATION="$GRASSDB/ea_6934"

#initiating grass location
if [ ! -d "$LOCATION/PERMANENT" ]; then
      grass -c EPSG:6933 "$LOCATION" --exec bash -c "

      g.mapset -c mapset=map_main
    
      r.in.gdal input=$SOURCE_RASTER output=temp_30m --overwrite

      exit
      "
fi


