#!/bin/bash
# Estimator check V0 of results/decision_rule_step2_predictions_2026-11-30.txt (section 1.10).
#   pulse: attractor statistics and pulse estimates (scripts/v0_pulse.jl, 3 threads on cores 0-2)
#   test: short run of the escape driver at 0.900 (KAPPA_TSIM = V0_TSIM = 2) on core 3, to test the fit path
#   escape: the five escape runs, one core each (cores 0-3; the run without feedback after the run at 0.900 on core 0)
# usage: v0_batch.sh <code folder> pulse | test | escape
# At most 4 cores in all; never at the same time as other heavy runs.
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
C=$1; mode=$2
R=$HOME/Documents/amoc_edge_resilience; P=$R/legacy; RUNS=$R/modern/runs; A=$R/modern/analysis/v0_2026-11-30
J11=$HOME/julia/julia-1.11.9/bin/julia; J18=$HOME/julia/julia-1.8.5/bin/julia
mkdir -p $A
legacy() { ( export JULIA_DEPOT_PATH=$HOME/julia_depot_legacy EDGETRACK_SRC=$P/amoc-edgetrack/src EDGE_ROW_DT=7.5e-5 GKSwstype=100
             "$@" ) ; }
esc() {   # <core> <sigma0> <edge file> <F1> <tag>
  local D=$A/escape_$5; mkdir -p $D
  ( cd $D; legacy taskset -c $1 nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/escape_rate_v0.jl $2 $RUNS/$3 30000 1000 $5 3.0 $4 $A/attractors_$5.txt > escape.log 2>&1 )
  echo "escape $5 done $(date +%H:%M)" >> $A/progress.txt
}
if [ "$mode" = pulse ]; then
  ( cd $C; taskset -c 0-2 nice -n 10 $J11 --project=. -t 3 scripts/v0_pulse.jl $A $RUNS 0.900:0.0:pulse 0.920:0.0:pulse 0.900:0.1:pulse 0.920:0.1:stats 0.923:0.1:stats 0.926:0.1:stats > $A/pulse.log 2>&1 )
elif [ "$mode" = test ]; then
  D=$A/test; mkdir -p $D
  ( cd $D; export KAPPA_TSIM=2 V0_TSIM=2; legacy taskset -c 3 nice -n 10 $J18 --project=$P/amoc-edgetrack $C/legacy_reproduction/escape_rate_v0.jl 0.9 $RUNS/edge_s0900_n2000.f32 30000 1000 test 3.0 0.1 $A/attractors_s0900_f01.txt > test.log 2>&1 )
elif [ "$mode" = escape ]; then
  ( esc 0 0.9 edge_s0900_n2000.f32 0.1 s0900_f01; esc 0 0.92 edge_s0920_f0_n2600.f32 0.0 s0920_f0 ) &
  esc 1 0.92 edge_s0920_n2000.f32 0.1 s0920_f01 &
  esc 2 0.923 edge_s0923_n2000.f32 0.1 s0923_f01 &
  esc 3 0.926 edge_s0926_n2000.f32 0.1 s0926_f01 &
  wait; echo "all escape runs done $(date +%H:%M)" >> $A/progress.txt
fi
