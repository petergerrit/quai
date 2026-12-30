#!/bin/bash
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 04:00:00
#SBATCH -J qco_switch
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%j.log
# eight alignments of the pure Sigma(168) code, five threads each
cd /project/quai/hlamm/quai/hank || exit 1
export OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 PYTHONPATH=.
for s in 0 1 2 3 4 5 6 7; do
  /project/quai/hlamm/env/bin/python -u -m swiftbot.experiments.switch_path S168_4_3_d3_pure $s 13500 > /lustre2/quai/hlamm/logs/switch_$s.log 2>&1 &
done
wait; date
