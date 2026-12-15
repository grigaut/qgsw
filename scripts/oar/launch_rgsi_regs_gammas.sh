#!/bin/bash
SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR

for gamma in 0.000001 0.00001 0.0001 0.001 0.01

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-QG -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=true --dyn-lap-reg=false --basis-dyn-bkg-reg=false --dyn-qg-gamma=$gamma "$@"
done

for gamma in 0.000001 0.00001 0.0001 0.001 0.01

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-LAP -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=false --dyn-lap-reg=true --basis-dyn-bkg-reg=false --dyn-lap-gamma=$gamma "$@"
done

for gamma in 0.1 1 10 100 1000

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-BKG -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=false --dyn-lap-reg=false --basis-dyn-bkg-reg=true --basis-dyn-gamma=$gamma "$@"
done