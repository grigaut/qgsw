#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 1 10 100 1000 10000

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-BKG -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=false --basis-dyn-bkg-reg=true --basis-dyn-gamma=$gamma "$@"
done