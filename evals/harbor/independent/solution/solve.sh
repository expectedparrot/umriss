#!/bin/bash
set -eu
mkdir -p submission
umriss init
umriss battery create --battery-id commute --wave W1 --battery Commute --topic Travel --context "City residents"
for row in 'bus Bus 0.60 0.40' 'bike Bicycle 0.35 0.65' 'walk Walking 0.75 0.25'; do
    read -r id label yes no <<< "$row"
    umriss question add --battery commute --item "$id" --question-stem "Did you travel this way last week?" --item-text "$label" --option Yes --option No --option-code 1 --option-code 2 --scale-type nominal
    umriss marginal add --battery commute --item "$id" --proportion "$yes" --proportion "$no"
done
umriss battery compile --battery commute --path submission/metadata.json
umriss battery inspect submission/metadata.json
cat > submission/design.yaml <<'YAML'
schema_version: 1
preset: pattern-coverage
size: 12
seed: 42
coverage: {mode: complete, allocation: balanced}
components:
  - type: option_coverage
    items: all
    minimum_per_option: 1
    coherence: item_specific
    intensity: {values: [moderate], allocation: balanced}
  - type: option_coverage
    items: all
    minimum_per_option: 1
    coherence: item_specific
    intensity: {values: [strong], allocation: balanced}
YAML
umriss support build --metadata submission/metadata.json --design submission/design.yaml --tag commute --out submission
umriss next --tag commute --metadata submission/metadata.json --prompt-dir submission > submission/next.json
