#!/bin/bash
# one job at a time, four threads, lowest priority. Stop with: touch ~/quai_codes/STOP
cd ~/quai_codes/hank || exit 1
export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p ../logs
run() { [ -e ../STOP ] && exit; n=$1; shift; echo "$(date +%T) start $n" >> ../logs/queue.log
  nice -n 19 timeout 6h ../venv2/bin/python -m "$@" > ../logs/$n.log 2>&1; echo "$(date +%T) end $n exit $?" >> ../logs/queue.log; }
E1=swiftbot.experiments.code_errors; E2=swiftbot.experiments.symmetric_codes; E3=swiftbot.experiments.find_code
for c in S168_1_6_d3 S168_2_5_d3 S168_4_3_d3; do run err_$c $E1 $c; done
run sym_S168_2_5 $E2 S168 2 5 40
run sym_S168_1_6 $E2 S168 1 6 40
run sym_S168_4_3 $E2 S168 4 3 40
for m in "4 3" "1 6" "7 0"; do run cliff_${m/ /_} $E3 S648 $m 3 200 20; done
run sym_S1080_3_5 $E2 S1080 3 5 40
run err_S1080_3_5_d3 $E1 S1080_3_5_d3
run sym_sp43_5_4 $E2 sp43 5 4 20
echo "$(date +%T) queue finished" >> ../logs/queue.log
