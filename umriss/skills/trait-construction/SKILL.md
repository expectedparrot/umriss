---
name: trait-construction
description: Construct numeric traits and codebooks through iterative measurement of unweighted response coverage.
---

# Develop and freeze trait profiles

Check `umriss twins --help` first. If `design-traits` is absent, stop before the steps below. For profile coverage with a declarative design, use `umriss skills show support-design`.

Read `umriss guide trait-construction`. Set a coverage goal and measurement budget. Reserve evaluation items before drafting the codebook.

1. Use `umriss twins design-traits` to prepare the brief. Define the meaning of low and high values for each trait and give profiles stable identifiers.
2. Build measurement prompts with `umriss twins build-traits`. Review `umriss skills show edsl-execution` before inference. Parse registered responses with `umriss twins parse-traits`.
3. Compare measured answer spread and cross-item patterns with the intended coverage. Feed previous designs and measurements into the next brief. Record why each batch was added.
4. Freeze the bank at the coverage goal or budget limit. Record gaps before applying population shares with `umriss twins fit-traits`.
