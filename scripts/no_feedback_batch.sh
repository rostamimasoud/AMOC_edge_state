#!/bin/bash
# Control without feedback (rule results/decision_rule_no_feedback_2026-11-27.txt).
#   repro: reproduction of stored F1 = 0.1 numbers at sigma0 = 0.900 with the new F1 argument (three cores in parallel)
#   run <core> <tag> [<tag> ...]: F1 = 0 edge track (NITER bisections, default 2000), escape-rate fit and on-attractor spectrum
#   per tag; SKIP_SPECTRUM=1 leaves the spectrum out (amendment 2 of the rule)
# usage: no_feedback_batch.sh <code folder> repro | run <core> <tag> [...]
# One core per process; never at the same time as other heavy runs (at most 4 cores in all).
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
C=$1; mode=$2; shift 2
R=$HOME/Documents/amoc_edge_resilience; P=$R/legacy; RUNS=$R/modern/runs; A=$R/modern/analysis/no_feedback_2026-11-27
J11=$HOME/julia/julia-1.11.9/bin/julia; J18=$HOME/julia/julia-1.8.5/bin/julia
mkdir -p $A
legacy() { ( export JULIA_DEPOT_PATH=$HOME/julia_depot_legacy EDGETRACK_SRC=$P/amoc-edgetrack/src EDGE_ROW_DT=7.5e-5 GKSwstype=100
             "$@" ) ; }
if [ "$mode" = repro ]; then
  D=$A/repro; mkdir -p $D/kappa
  ( cd $D/kappa; legacy taskset -c 0 nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/escape_rate_driver2.jl 0.9 $RUNS/edge_s0900_n2000.f32 30000 1000 m0900 3.0 0.1 > kappa2.log 2>&1 ) &
  legacy taskset -c 1 nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/lyapunov_on_attractor.jl 0.9 $D/lyapunov_on_s0900.txt 0.1 > $D/lyapunov.log 2>&1 &
  ( cd $C; taskset -c 2 nice -n 10 $J11 --project=. scripts/edge_tracking_m1.jl 0.9 10 $D/edge_s0900_n10.jld2 7.5e-5 0.1 > $D/edge.log 2>&1 ) &
  wait; echo "repro done $(date +%H:%M)"
elif [ "$mode" = run ]; then
  core=$1; shift
  for tag in "$@"; do
    s=$(python3 -I -c "print(int('$tag')/1000)"); base=s${tag}_f0; N=${NITER:-2000}
    ( cd $C; taskset -c $core nice -n 10 $J11 --project=. scripts/edge_tracking_m1.jl $s $N $RUNS/edge_${base}_n$N.jld2 7.5e-5 0.0 > $RUNS/edge_${base}_n$N.log 2>&1 )
    kd=$RUNS/kappa_${base}_n$N; mkdir -p $kd; elog=$RUNS/edge_${base}_n$N.log
    len=$(sed -n 's/.*track length \([0-9.]*\) time units.*/\1/p' $elog)
    if ! grep -q "edge tracking: success true" $elog; then echo "VOID: the edge tracking did not report success" > $kd/kappa2.log
    elif ! python3 -I -c "import sys; sys.exit(0 if float('${len:-0}')>=40 else 1)"; then echo "VOID: track length ${len:-unknown} time units, less than 40" > $kd/kappa2.log
    else ( cd $kd; legacy taskset -c $core nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/escape_rate_driver2.jl $s $RUNS/edge_${base}_n$N.f32 30000 1000 m${tag} 3.0 0.0 > kappa2.log 2>&1 ); fi
    [ "${SKIP_SPECTRUM:-0}" = 1 ] || legacy taskset -c $core nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/lyapunov_on_attractor.jl $s $RUNS/lyapunov_on_${base}.txt 0.0 > $RUNS/lyapunov_on_${base}.log 2>&1
    echo "done $tag $(date +%H:%M)" >> $A/progress.txt
  done
fi
