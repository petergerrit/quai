#!/bin/bash
#SBATCH -J gate_counts
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 08:00:00
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%j.log
# Minimal gate counts to eps = 1e-4, four gate sets at a time; finished ones are skipped.
cd /project/quai/hlamm/quai/hank || exit 1
export O=/lustre2/quai/hlamm/prod/gate_counts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date; hostname
one() { [ -e "$O/${1//\//_}.npz" ] || /project/quai/hlamm/env/bin/python -m swiftbot.experiments.gate_counts \
        "$1" "$O" --workers 10 --max-level 26000000 --max-tree 7000000 || echo "FAILED $1"; }
export -f one
printf '%s\n' T T60 T24 haar01538 'P(2pi/9)' T12 'P(2pi/9)^k' 'P(pi/8)' 'P(pi/18)' 'P(pi/9)' 'P(2pi/5)' 'BI+T12' 'P(pi/8)^k' |
  xargs -d '\n' -P 4 -I{} bash -c 'one "$1"' _ {}
date
