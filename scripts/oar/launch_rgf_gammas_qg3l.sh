#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.001 0.01 0.1 1 10 100

do
    ./scripts/oar/run_va_qg3l.sh --config=config/enatl60.toml -v --prefix=QG3L-Gamma --presets=presets/QG3L/rgf.json --basis-ext-gamma=$gamma "$@"
done