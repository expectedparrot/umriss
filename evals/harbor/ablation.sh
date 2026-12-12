#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
harbor=${HARBOR_BIN:-../evals/.venv/bin/harbor}
export PYTHONPATH="$PWD/evals/harbor"
export EVAL_PI_MODEL=openai/gpt-6.1-sol
task=${1:-independent}
case "$task" in independent|holdout|joints) ;; *) exit 2 ;; esac
case "${2:-local}" in
    local) agent=local_pi:LocalPi; pairs="1 2" ;;
    oracle) agent=oracle; pairs=1 ;;
    *) exit 2 ;;
esac
out=".umriss/harbor/ablation-$task-${2:-local}-$(date +%Y%m%d-%H%M%S)"
mkdir -p .umriss/harbor
mkdir "$out"
echo "$out"
printf '%s\n' "$EVAL_PI_MODEL" > "$out/model.txt"
for pair in $pairs; do
    folder="$out/pair-$pair"
    mkdir "$folder"
    for arm in a b; do
        rev=002cf3d
        if [[ "$pair$arm" == 1a || "$pair$arm" == 2b ]]; then rev=8bfe651; fi
        cp -R "evals/harbor/$task" "$folder/$arm"
        # Pi runs on the host. No network is needed inside the study container.
        cat > "$folder/$arm/environment/docker-compose.yaml" <<'YAML'
services:
  main:
    image: ${PREBUILT_IMAGE_NAME}
    network_mode: none
    command: ["sh", "-c", "sleep infinity"]
YAML
        sed -i.bak "s/umriss-eval:8bfe651/umriss-eval:$rev/" "$folder/$arm/task.toml"
        mv "$folder/$arm/task.toml.bak" "$out/original-$pair$arm.toml"
        docker image inspect "umriss-eval:$rev" --format "{{.Id}}" > "$out/image-$pair$arm.txt"
    done
    "$harbor" run -p "$folder" -o "$out" --no-force-build -n 2 --job-name "run-$pair" \
        --artifact /study/submission -a "$agent"
    for arm in a b; do
        rewards=("$out/run-$pair/$arm"__*/verifier/reward.json)
        test -s "${rewards[0]}" || { echo "Missing reward for pair $pair arm $arm" >&2; exit 1; }
    done
done
