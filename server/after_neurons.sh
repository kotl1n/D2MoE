#!/bin/bash
# waits for the first neuron run (it owns the GPU), then runs the gate-first round
while pgrep -f "python -u neurons_muse[.]py" >/dev/null; do sleep 20; done
python -u neurons2_muse.py > neurons2.log 2>&1 || echo NEURONS2_FAIL >> neurons2.log
