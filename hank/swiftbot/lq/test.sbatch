#!/bin/bash
#SBATCH -J qco_test
#SBATCH -A quai.lq1_cpu
#SBATCH -q opp
#SBATCH -p lq1_cpu
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -t 00:30:00
#SBATCH -o /lustre2/quai/hlamm/logs/%x_%j.log
# One-off validation of a node: tests, known values, old kernel above dimension
# 512, stop/resume, then timing. Each part prints its own exit status.
cd /project/quai/hlamm/quai/hank || exit 1
PY=/project/quai/hlamm/env/bin/python
O=/lustre2/quai/hlamm/test_$SLURM_JOB_ID; mkdir -p "$O"
par() { local n=$1; shift; OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n "$@"; }
say() { echo "== $1: exit $2 at $(( SECONDS )) s"; }
hostname; date

T=swiftbot/tests; NEW="$T/test_qco_reduced.py"; S3="$T/test_s3_efficiency.py"
par 4 $PY -m pytest -q -p no:cacheprovider $NEW > $O/new.txt 2>&1 & a=$!
par 4 $PY -m pytest -q -p no:cacheprovider $T --ignore=$NEW --ignore=$S3 > $O/rest.txt 2>&1 & b=$!
par 4 $PY -m pytest -q -p no:cacheprovider $S3 > $O/s3.txt 2>&1 & c=$!
par 8 $PY -m swiftbot.lq.check oldkernel > $O/old.txt 2>&1 & d=$!
$PY -m swiftbot.lq.run plan $O/m.jsonl {S108,S216,S648,S1080}:d3_main:5 \
    {clifford2,s60,s7f}:d4_main:2 clifford:d2_structured:20
# stop after ~9 s, then finish
$PY -m swiftbot.lq.run work $O/m.jsonl $O/out --cores 18 --mem-gb 60 --hours 0.0025; say "stopped run (3 expected)" $?
$PY -m swiftbot.lq.run status $O/m.jsonl $O/out
$PY -m swiftbot.lq.run work $O/m.jsonl $O/out --cores 18 --mem-gb 60; say "resumed run" $?
$PY -m swiftbot.lq.run status $O/m.jsonl $O/out
$PY -m swiftbot.lq.check refs $O/out; say "known values" $?
$PY -m swiftbot.lq.check same $O/out swiftbot/lq/reference; say "same as workstation" $?
wait $a; say "new tests" $?; wait $b; say "other tests" $?; wait $c; say "s3 tests" $?
wait $d; say "old kernel above 512" $?
tail -n 2 $O/{new,rest,s3,old}.txt

echo "== packing: S1080 dimension 1331, node filled"
for n in 1 2 4; do
  s=$SECONDS
  for i in $(seq $((40 / n))); do par $n timeout 240 $PY -m swiftbot.lq.check bench S1080 d3_main 10,10 & done > $O/pack$n.txt 2>&1
  wait; echo "threads $n: $((40 / n)) copies in $((SECONDS - s)) s"; tail -n 1 $O/pack$n.txt
done
echo "== large representations, 10 threads each, side by side"
left=$(( 1740 - SECONDS ))
for x in "S1080 d3_main 12,12" "S1080 d3_main 15,15" "clifford2 d4_main 5,0,5" "s60 d4_main 5,0,5"; do
  par 10 timeout $left $PY -m swiftbot.lq.check bench $x || echo "TIMEOUT or error: $x" &
done; wait
date
