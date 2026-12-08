#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.1 1 10 100 1000

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=false --dyn-lap-reg=true --dyn-lap-gamma=$gamma "$@"
done