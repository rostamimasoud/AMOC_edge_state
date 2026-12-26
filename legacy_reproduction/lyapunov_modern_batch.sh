#!/bin/bash
# saddle Lyapunov spectrum from the 2000-iteration edge tracks of the modern script; usage: lyapunov_modern_batch.sh <core> <tag> [<tag> ...]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_DEPOT_PATH=$HOME/julia_depot_legacy GKSwstype=100
R=$HOME/Documents/amoc_edge_resilience; P=$R/legacy; export EDGETRACK_SRC=$P/amoc-edgetrack/src
core=$1; shift
for tag in "$@"; do
  s=$(python3 -c "print(int('$tag')/1000)")
  ( cd $R/modern/runs; taskset -c $core nice -n 10 $HOME/julia/julia-1.8.5/bin/julia --project=$P/amoc-edgetrack $P/drivers/lyapunov_saddle_modern.jl $s $R/modern/runs/edge_s${tag}_n2000.f32 $R/modern/runs/lyapunov_saddle_s${tag}_n2000.h5 > lyapunov_s${tag}_n2000.log 2>&1 )
done
