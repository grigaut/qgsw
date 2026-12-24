SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd $SRCDIR
# eNATL60

for gamma in 0.000001 0.00001 0.0001 0.001 0.01

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-QG --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=true --dyn-lap-reg=false --basis-dyn-bkg-reg=false --dyn-qg-gamma=$gamma --winter --summer
done

for gamma in 0.000001 0.00001 0.0001 0.001 0.01

do
    ./scripts/oar/run_va_enatl60.sh --config=config/enatl60.toml --prefix=eNATL60-Gamma-QG --presets=presets/eNATL60/rgsi.json --dyn-qg-reg=true --dyn-lap-reg=false --basis-dyn-bkg-reg=false --dyn-qg-gamma=$gamma --winter --summer --sparse-obs
done

# IC/BC

./scripts/oar/launch_rgsi_gammas_icbc.sh --summer --winter
./scripts/oar/launch_rgf_gammas_icbc.sh --summer --winter

# QG3L

./scripts/oar/launch_rgsi_regs_gammas_qg3l.sh --z2 --z3 --contiguous --long

./scripts/oar/launch_rgf_gammas_qg3l.sh --z2 --z3 --contiguous --long

./scripts/oar/launch_rgsi_regs_gammas_qg3l.sh --z2 --z3 --contiguous --perturbed-params --long

./scripts/oar/launch_rgsi_regs_gammas_qg3l.sh --z2 --z3 --contiguous --perturbed-params --long --alpha-no-optim

./scripts/oar/launch_rgf_gammas_qg3l.sh --z2 --z3 --contiguous --perturbed-params --long


./scripts/oar/run_va_qg3l.sh --config=config/variational_analysis.toml -v --presets=presets/QG3L/rg0.json --z2 --z3 --contiguous --long
./scripts/oar/run_va_qg3l.sh --config=config/variational_analysis.toml -v --presets=presets/QG3L/rg0.json --z2 --z3 --contiguous --long --perturbed-params