#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.01 0.1 1 10 100

do
    ./scripts/oar/run_va_qg3l.sh --config=config/enatl60.toml --prefix=QG3L-Gamma-QG -v --presets=presets/QG3L/rgsi.json --dyn-qg-reg=true --dyn-lap-reg=false --basis-dyn-bkg-reg=false --dyn-qg-gamma=$gamma "$@"
done

for gamma in 0.01 0.1 1 10 100

do
    ./scripts/oar/run_va_qg3l.sh --config=config/enatl60.toml --prefix=QG3L-Gamma-LAP -v --presets=presets/QG3L/rgsi.json --dyn-qg-reg=false --dyn-lap-reg=true --basis-dyn-bkg-reg=false --dyn-lap-gamma=$gamma "$@"
done

for gamma in 0.1 1 10 100 1000

do
    ./scripts/oar/run_va_qg3l.sh --config=config/enatl60.toml --prefix=QG3L-Gamma-BKG -v --presets=presets/QG3L/rgsi.json --dyn-qg-reg=false --dyn-lap-reg=false --basis-dyn-bkg-reg=true --basis-dyn-gamma=$gamma "$@"
done