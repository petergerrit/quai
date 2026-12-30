#!/bin/bash
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 08:00:00
#SBATCH -J qco_switchf
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%j.log
# four of the walks again with steps of at most 0.05, ten threads each
cd /project/quai/hlamm/quai/hank || exit 1
export OPENBLAS_NUM_THREADS=10 OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 PYTHONPATH=.
for s in 0 5 6 7; do
  /project/quai/hlamm/env/bin/python -u -m swiftbot.experiments.switch_path S168_4_3_d3_pure $s 27600 0.05 > /lustre2/quai/hlamm/logs/switch_fine_$s.log 2>&1 &
done
wait; date
