#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
revision=${1:-8bfe651}
case "$revision" in 8bfe651|002cf3d) ;; *) exit 2 ;; esac
context=$(mktemp -d)
git archive "$revision" umriss | tar -x -C "$context"
docker build -f evals/harbor/survey/environment/Dockerfile -t "umriss-eval:$revision" "$context"
