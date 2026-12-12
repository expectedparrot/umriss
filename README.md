# Umriss

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
[![EDSL](https://img.shields.io/badge/built%20on-EDSL-brightgreen.svg)](https://github.com/expectedparrot/edsl)

Umriss builds synthetic populations from published survey percentages. Give
your coding agent the questions and response shares. It can prepare candidate
profiles, fit their weights to the published totals, and test predictions on
questions you hold out.

## Use Umriss with your coding agent

Choose your agent below. Click **Copy** in the upper-right corner of the
code block, then paste the prompt into your agent’s chat with your project open.

<details>
<summary><img src="docs/assets/harness-icons/codex.svg" width="22" height="22" alt=""> <strong>Codex</strong></summary>

```text
Set up Umriss for Codex in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><img src="docs/assets/harness-icons/claude-code.svg" width="22" height="22" alt=""> <strong>Claude Code</strong></summary>

```text
Set up Umriss for Claude Code in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><img src="docs/assets/harness-icons/pi.svg" width="22" height="22" alt=""> <strong>Pi</strong></summary>

```text
Set up Umriss for Pi in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><img src="docs/assets/harness-icons/cursor.svg" width="22" height="22" alt=""> <strong>Cursor</strong></summary>

```text
Set up Umriss for Cursor in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><img src="docs/assets/harness-icons/githubcopilot.svg" width="22" height="22" alt=""> <strong>GitHub Copilot CLI</strong></summary>

```text
Set up Umriss for GitHub Copilot CLI in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><img src="docs/assets/harness-icons/opencode.svg" width="22" height="22" alt=""> <strong>OpenCode</strong></summary>

```text
Set up Umriss for OpenCode in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

<details>
<summary><strong>Other coding agents</strong></summary>

```text
Set up Umriss for my coding agent in this project.
Run `umriss skills show umriss-harness` and follow the guidance in data.content.
If the command or skill is missing, use the Install section at
https://github.com/expectedparrot/umriss#install and try again.
```

</details>

### Try your first study

Once setup is complete, describe your study in plain language or copy this
example into the same chat. It stops before any survey model calls.

```text
Use Umriss to prepare a study of city travel. Residents were asked “Did you
travel this way last week?” separately for bus, bicycle and walking. The Yes
shares were 60%, 35% and 75%, respectively. Everyone else answered No for
that mode. People could use several modes.

Prepare 12 distinct candidate-profile prompts. Show me two examples, check
that both answers are covered for every mode, and explain what we can’t
learn from these percentages alone. Save the files and stop before exporting
jobs or calling a survey model.
```

For a follow-up, ask “Are all 12 prompts still different if you remove their
identifiers?” You can review the generated HTML and request changes before
approving any inference.

The [worked browser tutorial](https://expectedparrot.github.io/umriss/) follows
a real five-item Pew Research Center example from aggregate targets through
support construction, uniformity diagnostics, leave-one-out validation,
weighting, EDSL `AgentList` export, and downstream probabilistic surveys.

![Umriss artwork: a population of distinct parrots inside brackets](docs/assets/umriss-art.png)

## Find a skill by task

```bash
umriss skills list
umriss skills search "I have aggregate survey percentages" --snippets
umriss skills search "my fitted weights are too concentrated" --limit 1
umriss skills show diagnostics
```

Search runs locally over bundled Markdown. Follow a result’s `show_command` to
read the full instructions in `data.content`. Use `umriss guide` for the workflow
and `umriss next` to check the current run.

## Install

Until EDSL's probabilistic-response contract is merged into its main branch,
install umriss with the required feature branch:

```bash
uv tool install --upgrade --force \
  --with-executables-from "edsl @ git+https://github.com/expectedparrot/edsl.git@feature/probabilistic-response-contract" \
  "umriss @ git+https://github.com/expectedparrot/umriss.git@main"
```

Check that both executables resolve in the directory printed by `uv tool dir --bin`.
In a source checkout, use `./.venv/bin/umriss` for the local version.

```bash
command -v umriss
command -v ep
umriss skills show umriss-harness
umriss guide
```

For repository development:

```bash
uv sync --extra edsl --extra dev
uv run pytest -q
uv run ruff check umriss tests
```

## Get an Expected Parrot API key

You can prepare and review prompts locally without a key. When you need
Expected Parrot access, run `ep auth status` from your study directory.
If a key is already configured, skip login and run `ep check` to verify access.

For first-time setup, make sure Git ignores `.env` in your project.
`git check-ignore .env` should print `.env`. Then run this in the same directory
and sign in through your browser.

```bash
ep auth login
```

After sign-in, EDSL creates or updates `.env` in the current directory and
saves the key as `EXPECTED_PARROT_API_KEY`. Run `ep check` to verify the
connection. Never paste the key into chat or commit the file.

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
| `umriss plot` and `umriss report` | Produce figures and inspectable run reports |
| `umriss skills` | Find and read guidance for a specific research task |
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
- [Coding agent orientation](umriss/skills/umriss-harness/SKILL.md)
- [Evaluate Pi with Harbor](evals/harbor/README.md)
- [Agent operating contract](AGENTS.md)
- [CLI specification](CLI_SPEC.md)
- [MIT license](LICENSE)
