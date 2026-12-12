#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for rev in 002cf3d 8bfe651; do
    bash evals/harbor/survey/build.sh "$rev"
    docker run --rm --network none -u node "umriss-eval:$rev" bash -ec '
        umriss guide >/dev/null
        if [[ $1 == 002cf3d ]]; then
            test ! -e /opt/umriss/skills
            if umriss skills list >/dev/null || umriss --help | grep -q skills; then exit 1; fi
        else
            umriss skills show battery >/dev/null
        fi
    ' _ "$rev"
done
