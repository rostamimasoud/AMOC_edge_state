#!/bin/bash
# kappa fits with bootstrap for box scales 1 and 2; usage: kappa_scan2.sh <core> <tag> [<tag> ...]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_DEPOT_PATH=$HOME/julia_depot_legacy GKSwstype=100
P=$HOME/Documents/amoc_edge_resilience/legacy; export EDGETRACK_SRC=$P/amoc-edgetrack/src
core=$1; shift
for tag in "$@"; do
  s=$(python3 -c "print(int('$tag')/1000)"); d=$P/runs/edge_s$tag
  for sc in 1.0 2.0; do
    ( cd $d; taskset -c $core nice -n 10 $HOME/julia/julia-1.8.5/bin/julia --project=$P/amoc-edgetrack $P/drivers/escape_rate_driver.jl $s $d/edgetrack_L84stommel_sig$tag.h5 300000 10000 s${tag}_b$sc $sc > kappa2_b$sc.log 2>&1 )
  done
done
