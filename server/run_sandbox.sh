#!/bin/bash
# Runs in /marimo/moe on a fresh sandbox. All generation first, tests last (they need neither GPU nor model).
python dl.py || exit 1
python swe_gen.py dense || echo SWE_FAIL dense
python recal_raw.py build || exit 1
python swe_gen.py experts || echo SWE_FAIL experts
python swe_gen.py neurons || echo SWE_FAIL neurons
python -u chroot_eval.py gold dense experts neurons || echo SWE_FAIL tests
echo SWE_ALL_DONE
