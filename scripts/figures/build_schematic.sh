#!/bin/bash
# Build the schematic figure: data, 3D panels (Blender, 4 threads), SVG with text labels, PDF export with Inkscape.
# Usage: bash build_schematic.sh PROJECT_ROOT BLENDER INKSCAPE OUT_PDF [RES_PERCENT SAMPLES PANELS]
set -e
R=$1; BL=$2; INK=$3; OUT=$4; RES=${5:-100}; SPP=${6:-128}; PAN=${7:-mabc}
S=$(cd "$(dirname "$0")" && pwd); W=$R/modern/analysis/schematic_2026-11-27
# trajectories of panel c followed 2 time units past their first approach to an attractor (geometry_tree_map.jl tree 100 1e-5 8.0 2.0)
python3 -I $S/schematic_data.py $R $W/schematic_data.json $R/modern/analysis/figure1_tail_2026-11-30/tree.csv
taskset -c 0-3 nice -n 10 $BL -b --factory-startup -t 4 --python $S/schematic_scene.py -- $W/schematic_data.json $W/final $RES $SPP $PAN
python3 -I $S/schematic_figure.py $W/final $W/schematic_data.json $W/fig1_schematic.svg
$INK $W/fig1_schematic.svg --export-type=pdf --export-filename=$OUT --export-pdf-version=1.5
echo "built $OUT"
