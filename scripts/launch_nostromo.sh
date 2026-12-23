./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 32 96 256 384 --track-id=1
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 112 176 64 192 --track-id=2

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgf.json -vv -i 32 96 256 384 --track-id=3
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgf.json -vv -i 112 176 64 192 --track-id=4

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 32 96 256 384 --perturbed-params --track-id=5
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 112 176 64 192 --perturbed-params --track-id=6

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 32 96 256 384 --perturbed-params --alpha-no-optim --track-id=7
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgsi.json -vv -i 112 176 64 192 --perturbed-params --alpha-no-optim --track-id=8

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgf.json -vv -i 32 96 256 384 --perturbed-params --track-id=9
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rgf.json -vv -i 112 176 64 192 --perturbed-params --track-id=10

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rg0.json -vv -i 32 96 256 384 --track-id=11
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rg0.json -vv -i 112 176 64 192 --track-id=12

./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rg0.json -vv -i 32 96 256 384 --perturbed-params --track-id=13
./scripts/bash/run_va_qg3l.sh --config=confgi/enatl60.toml --presets=presets/QG3L/rg0.json -vv -i 112 176 64 192 --perturbed-params --track-id=14
