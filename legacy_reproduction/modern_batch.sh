#!/bin/bash
# edge tracking with the current packages (2000 iterations) and escape-rate fits for a list of sigma0 tags on one core
# usage: modern_batch.sh <core> <tag> [<tag> ...]    tag 0900 = sigma0 0.9
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=$HOME/Documents/amoc_edge_resilience; core=$1; shift; export NITER=2000
for tag in "$@"; do
  s=$(python3 -c "print(int('$tag')/1000)")
  ( cd $R/code; taskset -c $core nice -n 10 $HOME/julia/julia-1.11.9/bin/julia --project=. scripts/edge_tracking_m1.jl $s $NITER ../modern/runs/edge_s${tag}_n$NITER.jld2 > ../modern/runs/edge_s${tag}_n$NITER.log 2>&1 )
  bash $R/legacy/drivers/kappa_modern.sh $core $tag
done
