#!/bin/bash
# Waits for the SWE pipeline (it owns the GPU), then builds and benchmarks the 6-expert variant.
while pgrep -f 'bash run_sandbox[.]sh' >/dev/null; do sleep 30; done
python -u recal_k6.py > k6.log 2>&1 || echo K6_FAIL >> k6.log
