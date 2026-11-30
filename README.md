# umriss

Run `umriss guide` for the workflow. Use `umriss next --tag TAG --metadata METADATA.json` to get the next step for a specific battery.

## Copy and paste into a coding agent

```text
Set up umriss and help me build an auditable digital-twin population from
reported survey marginals in this repository.

Install the current umriss main branch and its temporarily required EDSL
probabilistic-response branch:

uv tool install --upgrade --force \
  --with-executables-from "edsl @ git+https://github.com/expectedparrot/edsl.git@feature/probabilistic-response-contract" \
  "umriss @ git+https://github.com/expectedparrot/umriss.git@main"

Verify that `umriss` and `ep` resolve inside the directory reported by
`uv tool dir --bin`. Do not use an older executable. Then run:

umriss --help
ep --help
umriss guide

Treat the CLI as the workflow source of truth. After each stage, run:

umriss next --tag <tag> --metadata <metadata.json>

Follow the returned recommendation. Umriss prepares `.jobs.ep` objects but
does not execute model calls. Before external or paid inference, show me the
jobs, model, call count, and returned EDSL command and wait for my approval.
After execution, register the result with `umriss support register-results`.

Never display or commit API keys. Preserve generated prompts, jobs, result
registrations, support banks, fit diagnostics, validation outputs, and reports
as the run's audit trail. Continue until the workflow is complete or my input
or approval is required.
```

![Umriss artwork: a population of distinct parrots inside brackets](docs/assets/umriss-art.png)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
[![EDSL](https://img.shields.io/badge/built%20on-EDSL-brightgreen.svg)](https://github.com/expectedparrot/edsl)

`umriss` is an agent-facing Python CLI for constructing auditable synthetic
populations from reported survey marginals. It creates a broad bank of
synthetic response profiles, measures each profile's item-level response
probabilities, and estimates nonnegative mixture weights whose implied
marginals approximate the reported targets.

The result is a calibrated synthetic population, not a reconstruction of the
original respondents. Support design, model elicitation, and regularization are
consequential assumptions and remain visible in the run's audit trail.

The [worked browser tutorial](https://expectedparrot.github.io/umriss/) follows
a real five-item Pew Research Center example from aggregate targets through
support construction, uniformity diagnostics, leave-one-out validation,
weighting, EDSL `AgentList` export, and downstream probabilistic surveys.

## How it works

The inputs are survey questions, their answer options, and aggregate response
shares for a population. A **marginal** is the distribution of answers to one
question: for example, the fraction choosing each level of agreement. Umriss
uses these tables to estimate how much weight to assign to each member of a
synthetic population.

```mermaid
flowchart LR
    Q[Questions and support design] --> P[Synthetic profiles and probabilities]
    P --> D[Coverage and fidelity checks]
    D --> F[Fit population weights]
    T[Aggregate targets] --> F
    F --> V[Held-out marginal validation]
    F --> S[Weighted agents and downstream surveys]
    V --> R[Evidence bundle and final report]
    S --> R
```

### Build a bank of possible response profiles

A declared support design specifies which response tendencies to explore.
Depending on the design, these can be contrasting positions, combinations of
answers, or complete response blueprints. Each generated profile is a
**support point**: a possible member of the synthetic population, with a persona
narrative and a probability vector for every survey item.

The language model supplies these narratives and probabilities. Population
target shares stay out of individual generation prompts. This separates the
construction of possible profiles from the later estimation of how common
each profile should be. Target-informed repair can influence the allocation
of additional blueprints; that intervention is recorded explicitly.

Umriss writes prompts and EDSL Jobs packages. EDSL executes the model calls
externally, and umriss registers and strictly parses the returned Results.
Missing calls remain visible and can be retried by stable job ID. Invalid
probability vectors are rejected instead of silently repaired.

### Check whether the bank can represent a population

Before fitting weights, umriss measures the bank's equal-weight marginals,
duplicates, and coverage of joint response patterns. The uniformity check
asks whether the bank broadly covers the answer space before calibration;
it does not assume that the real population answers uniformly.

Blueprint fidelity checks compare the measured probabilities with the
intended responses. When coverage is inadequate, repair commands prepare
additional profiles, record progress across rounds, and can recommend stopping
when improvement stalls. Repair assessments compare the original and candidate
banks on both coverage and held-out prediction. Adding profiles alone does
not establish that a repair helped.

### Fit weights to the aggregate targets

For each answer option, the predicted population share is a weighted average
of the profiles' response probabilities:

```text
predicted share = sum(profile weight × profile probability of that answer)
```

Weights are nonnegative and sum to one. For illustration, two profiles with
“Yes” probabilities of 0.8 and 0.2, assigned weights of 0.75 and 0.25, imply a
“Yes” share of 0.65. With many questions, the same set of weights must account
for all the fitted marginals together.

The standard marginal fitter balances squared error against an entropy penalty
for moving away from base weights, which default to equal weights. This
regularization discourages concentrating the population on a few profiles.
Diagnostics report fit error, optimizer convergence, the largest weight, and
effective support—the equivalent number of equally weighted profiles.

Some targets cannot be reproduced by any mixture of the available profiles.
Feasibility diagnostics make that limitation explicit. The system also supports
declared marginal and joint constraints, with observed targets and
model-synthetic targets retaining distinct provenance.

### Test predictions and reuse the population

Leave-one-out validation withholds one question's aggregate distribution,
fits weights to the remaining questions, and predicts the omitted marginal.
The profiles still contain probabilities for the omitted question; its target
shares are excluded from that fit. Repeating this procedure tests whether
relationships encoded in the bank help predict unused aggregate information.
With only one target marginal, use an all-target fit and an external benchmark
instead. Any design selection based on validation results must also be reported.

The fitted profiles can be exported as an EDSL `AgentList` for additional
surveys. Their weights must be applied when aggregating results; exporting a
weight trait does not make EDSL automatically sample agents by weight. In a
probabilistic survey, the model returns an answer distribution and code resolves
a sampled answer. Weighted distributions and weighted realized answers can then
be inspected separately.

Finally, `report-data build` gathers computed facts, diagnostics, plot
inventories, source hashes, and claim boundaries into an evidence bundle. A
research agent uses that bundle to write the final narrative report. Matching
published marginals does not identify the original respondents or a unique
joint distribution, and downstream simulations remain model-generated evidence.

## Install

Until EDSL's probabilistic-response contract is merged into its main branch,
install umriss with the required feature branch:

```bash
uv tool install --upgrade --force \
  --with-executables-from "edsl @ git+https://github.com/expectedparrot/edsl.git@feature/probabilistic-response-contract" \
  "umriss @ git+https://github.com/expectedparrot/umriss.git@main"
```

Verify the executables and inspect the authoritative workflow:

```bash
command -v umriss
command -v ep
umriss guide
```

For repository development:

```bash
uv sync --extra edsl --extra dev
uv run pytest -q
uv run ruff check umriss tests
```

## Start a run

Inspect the battery, then ask umriss for the next valid action:

```bash
umriss battery inspect examples/pew_w154/pew_w154_metadata.json
```

```bash
umriss next \
  --tag pew_w154_diff1 \
  --metadata examples/pew_w154/pew_w154_metadata.json
```

Run `umriss next` after every stage. The returned JSON envelope identifies the
recommended command and preserves the boundary between preparing EDSL jobs and
executing them externally.

## What the workflow produces

A complete run preserves:

- battery metadata and a resolved, versioned support design;
- prompt JSONL, readable prompt HTML, support plans, and coverage audits;
- git-backed EDSL Jobs and registered Results;
- retry coverage, missing-job IDs, and source-attributed merged Results when
  external calls are incomplete;
- strictly parsed, item-complete persona narratives and probability banks;
- pre-fit uniformity and diversity diagnostics;
- fitted weights, implied marginals, and leave-one-out predictions;
- comparison tables, plots, reports, and reusable weighted AgentLists.
- model-panel priors with strict `(job, model, service)` completeness,
  declared consensus rules, and provenance-bearing observed or synthetic
  targets;
- stable-persona enrichment with new categorical or checkbox items, direct
  persona-level joint tables, and generalized marginal/joint calibration.
- complete response blueprints, post-generation fidelity gates, retry-only
  blueprint IDs, convex-hull feasibility witnesses, independent-marginal
  repair, and minimax-direction geometry repair;
- fit acceptance gates for minimum effective support, maximum individual
  weight, and optimizer convergence.

Umriss does not silently normalize invalid probability vectors, truncate
declared coverage, execute model jobs, or describe generated profiles as
recovered respondents.

## Principal command groups

| Command group | Role |
|---|---|
| `umriss battery` and `umriss question` | Record and inspect survey wording, options, scale semantics, and targets |
| `umriss design` and `umriss support` | Declare support geometry, build prompts, register results, parse banks, and test coverage |
| `umriss fit` and `umriss validate` | Estimate weights and evaluate omitted marginals |
| `umriss baseline` and `umriss compare` | Construct auditable alternatives and compare their predictions |
| `umriss twins` | Export weighted EDSL agents and evaluate downstream surveys |
| `umriss prior` | Elicit and strictly parse multi-model marginal or joint priors |
| `umriss targets` | Audit, merge, and fit observed or model-synthetic moments |
| `umriss plot` and `umriss report-data build` | Produce figures and an auditable evidence bundle for a research-agent-authored final report |
| `umriss guide` and `umriss next` | Explain the lifecycle and return the next state-aware action |

Use `<command> --help` for exact arguments, choices, and defaults. Do not rely
on copied option inventories in prose.

## Identification warning

Reported marginals do not identify a unique joint distribution. Many synthetic
populations can reproduce the same one-way tables. Umriss makes one
construction explicit and tests whether weights fitted to some marginals
predict omitted marginals; it does not make the identification problem
disappear.

Target marginals must not enter support-generation prompts. Support uniformity
must be measured before fitting. Design searches, simulated moment conditions,
custom prompts, repair decisions, and excluded results must remain documented.

For high-dimensional batteries, `--preset balanced-blueprints` assigns every
support point a complete intended response vector. After parsing, run
`umriss support validate-blueprints` before calibration. If accepted targets
still lie outside the measured support geometry, `umriss targets feasibility`
reports the minimum achievable error and `umriss support augment-targets`
builds a declared repair batch. Target-informed allocation affects how many
blueprints receive each cell; population marginals are never placed in an
individual model prompt.

## Documentation

- [Worked tutorial](https://expectedparrot.github.io/umriss/)
- [Local tutorial source](docs/index.html)
- [Agent operating contract](AGENTS.md)
- [CLI specification](CLI_SPEC.md)
- [MIT license](LICENSE)
