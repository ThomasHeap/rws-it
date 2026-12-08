#!/usr/bin/env bash
# Train every method over several seeds, then aggregate.
#
#   scripts/run_seeds.sh                      # rws_it, rebel, dpo  x  seeds 0 1 2
#   scripts/run_seeds.sh rws_it rebel         # a subset of methods
#   SEEDS="0 1 2 3 4" scripts/run_seeds.sh
#   LAUNCH="uv run accelerate launch --num_processes 2" scripts/run_seeds.sh
#   EXTRA="num_epochs=2 eval_steps=100" scripts/run_seeds.sh    # extra overrides for every run
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-"0 1 2"}
LAUNCH=${LAUNCH:-"uv run python"}
EXTRA=${EXTRA:-""}
METHODS=("$@")
if [ ${#METHODS[@]} -eq 0 ]; then
    METHODS=(rws_it rebel dpo)
fi

for method in "${METHODS[@]}"; do
    for seed in $SEEDS; do
        echo "=== ${method}, seed ${seed} ==="
        # shellcheck disable=SC2086
        $LAUNCH train.py "configs/${method}.yaml" -o "seed=${seed}" "output_dir=outputs/${method}/seed_${seed}" $EXTRA
    done
done

uv run python scripts/aggregate.py outputs
