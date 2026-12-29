#!/bin/bash
# Queue after the first neuron run (it owns the GPU): SWE-bench with the new router, the gate-first round,
# then SWE-bench at a smaller budget. Tests need no GPU and run next to the following GPU job.
tests() {
  for s in 0 1 2 3 4 5 6 7; do nohup python -u chroot_eval.py "$1" --shard $s > eval_$1_$s.log 2>&1 < /dev/null & done
}
while pgrep -f "python -u neurons_muse[.]py" >/dev/null; do sleep 20; done
python -u swe_gen3.py bayes60 > swe3.log 2>&1 || echo SWE3_FAIL >> swe3.log
tests bayes60
python -u neurons2_muse.py > neurons2.log 2>&1 || echo NEURONS2_FAIL >> neurons2.log
python -u swe_gen3.py bayes45 > swe4.log 2>&1 || echo SWE4_FAIL >> swe4.log
tests bayes45
echo QUEUE_DONE >> swe4.log
