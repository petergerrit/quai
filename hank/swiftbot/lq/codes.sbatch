#!/bin/bash
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 05:00:00
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%A_%a.log
# sbatch codes.sbatch GROUP A B DISTANCE SIZE STARTS
cd /project/quai/hlamm/quai/hank || exit 1
export OMP_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20
date; hostname
/project/quai/hlamm/env/bin/python -m swiftbot.experiments.find_code "$@"
date
