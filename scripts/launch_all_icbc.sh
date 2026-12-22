SRCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd $SRCDIR

# IC/BC

./scripts/oar/launch_rgsi_gammas_icbc.sh --summer --winter -v
./scripts/oar/launch_rgf_gammas_icbc.sh --summer --winter -v

