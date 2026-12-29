#!/bin/bash
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 08:00:00
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%A_%a.log
# sbatch -J NAME [--array=0-3] job.sbatch MANIFEST OUT
# Resubmitting the same command resumes: finished items are skipped.
cd /project/quai/hlamm/quai/hank || exit 1
date; hostname
/project/quai/hlamm/env/bin/python -m swiftbot.lq.run work "$1" "$2" --cores 40 \
  --shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
date
