#!/bin/bash
# Design runs of gate G2-B on the skew product (26 Nov 2026). Four single-thread jobs on cores 0 to 3. Run from the code folder.
# Output folder: first argument.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 JULIA_NUM_THREADS=1
J=${JULIA:-$HOME/julia/julia-1.11.9/bin/julia}; D=$1; mkdir -p $D
R="$J --project=. scripts/g2b_design.jl"
taskset -c 0 nice -n 10 $R $D/d0.txt 10 100000 30 8 0 3,1.01,0 3,1.01,1 3,1.01,10 > $D/log0.txt 2>&1 &
taskset -c 1 nice -n 10 $R $D/d1_depth16.txt 10 100000 30 16 0 3,1.01,0 3,1.01,1 > $D/log1.txt 2>&1 &
taskset -c 2 nice -n 10 $R $D/d2.txt 10 100000 30 8 0 3,1.1,0 3,1.1,1 3,1.1,10 3,1.3,0 3,1.3,1 3,1.3,10 > $D/log2.txt 2>&1 &
taskset -c 3 nice -n 10 $R $D/d3.txt 10 100000 30 8 0 3,1.6,0 3,1.6,1 3,1.6,10 20,1.05,0 20,1.05,1 20,1.05,10 > $D/log3.txt 2>&1 &
wait
echo "batch done $(date)" >> $D/log0.txt
