---
name: support-design
description: Design a synthetic panel or support bank with diverse profiles, option coverage and joint response patterns.
---

# Plan coverage before generating profiles

Start with inspected metadata. Reserve evaluation items before selecting anchors. Keep target shares out of generation prompts.

1. Read `umriss guide designs`. Use `umriss design create --help` to choose a preset. Use pattern coverage when combinations across items matter.
2. Run `umriss design validate` and review the resolved design. Check whether the budget covers every required option and anchor pattern.
3. Run `umriss support build`. Compare the coverage table with the plan and read the rendered prompts. Look for contradictory anchors and accidental disclosure of population totals.
4. Preserve the design, prompt HTML, prompts and tag together. Run `umriss next --tag TAG --metadata METADATA.json` and consult `umriss skills show edsl-execution` before inference.

After parsing, inspect measured diversity. Two distinct prompt descriptions can produce identical response vectors.
