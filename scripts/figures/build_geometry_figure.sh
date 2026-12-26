#!/bin/bash
# Build the geometry figure: Blender panel a (4 threads), SVG with text labels, PDF export with Inkscape.
# Usage: bash build_geometry_figure.sh PROJECT_ROOT BLENDER INKSCAPE OUT_PDF [RES_PERCENT SAMPLES RENDER(1|0)]
set -e
R=$1; BL=$2; INK=$3; OUT=$4; RES=${5:-100}; SPP=${6:-64}; RND=${7:-1}
S=$(cd "$(dirname "$0")" && pwd); D=$R/modern/analysis/figure1_2026-11-26; W=$R/modern/analysis/geometry_2026-11-27
[ "$RND" = 1 ] && taskset -c 0-3 nice -n 10 $BL -b --factory-startup -t 4 --python $S/geometry_scene.py -- $D $W/final $RES $SPP
python3 -I $S/geometry_figure.py $D $W/final $R/modern/runs $W/fig_geometry.svg
$INK $W/fig_geometry.svg --export-type=pdf --export-filename=$OUT --export-pdf-version=1.5
echo "built $OUT"
