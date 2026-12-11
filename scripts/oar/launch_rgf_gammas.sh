#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.001 0.01 0.1 1 10 100

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml -v --prefix=eNATL60-Gamma --presets=presets/eNATL60/rgf.json --basis-ext-gamma=$gamma "$@"
done