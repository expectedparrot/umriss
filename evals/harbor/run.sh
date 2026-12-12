#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
harbor=${HARBOR_BIN:-../evals/.venv/bin/harbor}
agent=${1:-local}
task=${2:-survey}
case "$task" in survey|independent|holdout|joints) ;; *) exit 2 ;; esac
args=(-a "$agent")
case "$agent" in
    local)
        export PYTHONPATH="$PWD/evals/harbor"
        args=(-a local_pi:LocalPi)
        ;;
    pi)
        # Harbor needs a provider variable even though the local Ollama server is unauthenticated.
        export OLLAMA_LOCAL_PLACEHOLDER=ollama
        args+=(-m openai/qwen3.5:9b-mlx --base-url http://host.docker.internal:11434/v1
               --api-key-name OLLAMA_LOCAL_PLACEHOLDER
               --ak skip_install=true --ak model_api=openai-completions
               --ak context_window=32768 --ak max_turns=30 --ak thinking=off)
        ;;
    oracle) ;;
    *) echo "Usage: $0 [local|pi|oracle] [survey|independent|holdout|joints]" >&2; exit 2 ;;
esac
exec "$harbor" run -p "evals/harbor/$task" -o .umriss/harbor --no-force-build -n 1 \
    --job-name "$task-$agent-$(date +%Y%m%d-%H%M%S)" --artifact /study/submission "${args[@]}"
