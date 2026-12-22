#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.0001 0.001 0.01 0.1 1

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml -v --prefix=eNATL60-Gamma-ICBC --presets=presets/eNATL60/rg0_icbc.json --basis-ic-gamma=$gamma --basis-bc-gamma=$gamma "$@"
done