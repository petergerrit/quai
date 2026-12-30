#!/bin/bash
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 05:00:00
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%A_%a.log
# sbatch -J NAME --array=0-13 exact.sbatch SETS OUT
cd /project/quai/hlamm/quai/hank || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
date; hostname
/project/quai/hlamm/env/bin/python -m swiftbot.experiments.exact_counts "$s" "$2" --pairs "${PAIRS:-5e11}" --targets "${TARGETS:-60}"
date
