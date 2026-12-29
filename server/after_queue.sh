#!/bin/bash
# starts the larger benchmarks once the main queue has finished (it owns the GPU until then)
while pgrep -f "bash after_neurons[.]sh" >/dev/null; do sleep 30; done
python -u bigbench_muse.py > bigbench.log 2>&1 || echo BIGBENCH_FAIL >> bigbench.log
