#!/bin/bash
# escape-rate fits (driver 2: five boxes from one integration, block bootstrap, thirds of the track) for the edge files of the modern script
# usage: [NITER=2000] kappa_modern.sh <core> <tag> [<tag> ...]     (tag 0900 = sigma0 0.9; the old driver 1 was used for the 600-iteration runs of 24 Nov 2026)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_DEPOT_PATH=$HOME/julia_depot_legacy GKSwstype=100
R=$HOME/Documents/amoc_edge_resilience; P=$R/legacy; export EDGETRACK_SRC=$P/amoc-edgetrack/src EDGE_ROW_DT=7.5e-5
core=$1; shift; NITER=${NITER:-600}
for tag in "$@"; do
  s=$(python3 -c "print(int('$tag')/1000)"); kd=$R/modern/runs/kappa_s${tag}_n$NITER; mkdir -p $kd
  elog=$R/modern/runs/edge_s${tag}_n$NITER.log
  # validity of the track first: success true and, for the paper protocol, at least 40 time units
  len=$(sed -n 's/.*track length \([0-9.]*\) time units.*/\1/p' $elog)
  if ! grep -q "edge tracking: success true" $elog; then echo "VOID: the edge tracking did not report success" > $kd/kappa2.log; continue; fi
  if [ "$NITER" -ge 2000 ] && ! python3 -c "import sys; sys.exit(0 if float('${len:-0}')>=40 else 1)"; then echo "VOID: track length ${len:-unknown} time units, less than 40" > $kd/kappa2.log; continue; fi
  ( cd $kd; taskset -c $core nice -n 10 $HOME/julia/julia-1.8.5/bin/julia --project=$P/amoc-edgetrack $P/drivers/escape_rate_driver2.jl $s $R/modern/runs/edge_s${tag}_n$NITER.f32 30000 1000 m${tag} 3.0 > kappa2.log 2>&1 )
done
