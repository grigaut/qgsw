SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $SRCDIR
# QG3L

./scripts/oar/launch_rgsi_regs_gammas_qg3l.sh --z2 --z3 -v --contiguous

./scripts/oar/launch_rgf_gammas_qg3l.sh --z2 --z3 -v --contiguous

./scripts/oar/launch_rgsi_regs_gammas_qg3l.sh --z2 --z3 -v --contiguous --perturbed-params

./scripts/oar/launch_rgf_gammas_qg3l.sh --z2 --z3 -v --contiguous --perturbed-params

# eNATL60

for gamma in 0.000001 0.00001 0.0001 0.001 0.01

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-QG -v --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=true --dyn-lap-reg=false --basis-dyn-bkg-reg=false --dyn-qg-gamma=$gamma --winter -v
done