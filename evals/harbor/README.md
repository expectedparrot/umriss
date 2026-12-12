# Umriss pilot with Pi and Harbor

This task tests whether Pi can use the installed skills, compile a small synthetic survey, build prompts and identify the handoff to EDSL. The survey stops before inference. The agent itself uses model calls.

Run from the Umriss repository root with Docker Desktop running. The build uses the local `ep-survey-evals:local` base image from the sibling evals project and only the package directory from commit `8bfe651`. The runner defaults to Harbor 0.28.0 at `../evals/.venv/bin/harbor`. Set `HARBOR_BIN` to override it.

```bash
bash evals/harbor/survey/build.sh
bash evals/harbor/run.sh oracle
bash evals/harbor/run.sh local
```

Use the oracle to check scoring. The local trial starts a fresh noninteractive Pi session with the host's login and default model. Its only tool, study_shell, runs commands as node inside the trial's Docker container. Credentials stay on the host. The task asks the agent to avoid network access. Docker networking is enabled.

An optional `bash evals/harbor/run.sh pi` uses Harbor's built-in Pi adapter with the local Ollama model qwen3.5:9b-mlx via host.docker.internal. This adapter has a 30-turn limit and different tools. Keep these results separate from local-login trials.

## Review a trial

Each job has a timestamped directory under `.umriss/harbor/`. Look inside its survey trial directory for the following files.

- `agent/pi.txt` contains the local Pi response. The native session JSONL under `agent/sessions/` records tool use and model identity.
- `artifacts/study/submission/` contains the submitted files.
- `verifier/reward.json` contains four binary scores. Discovery checks the saved search and skill. Battery checks metadata, codes and shares. Prompts checks the resolved design, prompt count, coverage and companion files. Handoff checks the next stage and absence of EP packages.

The verifier scores files. Review the session to confirm actual command use and the final narrative. Treat tool setup failures as infrastructure errors. Keep logs local.

## Independent discovery

```bash
bash evals/harbor/run.sh oracle independent
bash evals/harbor/run.sh local independent
```

The second prompt keeps the same city survey and budget but leaves the workflow, preset, tag and file names to Pi. Harbor checks the battery, distinct prompts, reported coverage against the battery and absence of exported packages. A complete coverage score requires valid metadata. These four scores differ from the guided task, so compare the individual outcomes and command sequences.

Use `python3 evals/harbor/pi_trace.py TRIAL_DIRECTORY` on the directory containing `agent/` to review local session commands and estimated cost. The command list is a text match on requested shell calls. Confirm successful execution, the coverage statement and the proposed next step in the original session. Check whether the agent lists, searches or reads skills without being asked. Discovery is an observation separate from the artifact score.

## Skills ablation

Run these commands from the repository root. The experiment uses four live Pi sessions through the local account. Provider charges may apply.

```bash
bash evals/harbor/build_pair.sh
bash evals/harbor/ablation.sh
```

The second command prints the run directory. To produce a CSV after completion use `python3 evals/harbor/compare.py RUN_DIRECTORY` with Python 3.11 or newer.

The control image uses the package at 002cf3d. The other image uses its child 8bfe651, which adds the skills command and bundled files. Both images keep guide, next and the same survey implementation. The builder checks that the control lacks the skills package and command. Both arms run the independent task with the same model, local Pi extension, instructions, verifier and Docker base. Each pair runs concurrently. The second pair swaps task labels. Sessions have separate workspaces and histories. Concurrency, shared caches and provider latency can affect timing and cost.

The verifier checks the survey metadata, 12 prompt bodies after removing identifier lines, reported coverage of all six cells, and whether the run produced a prompt file without leaving EP packages. The last check cannot establish the absence of network calls. A duplicate body can fail the prompt check while coverage still passes. Inspect transcripts for methodological issues, especially prompt variants that differ only in formatting. Keep this pilot separate from earlier trials with different scoring rules.

## Research tasks

Pass a task name to the ablation runner. Use the oracle first to check both pinned images without starting Pi.

```bash
bash evals/harbor/ablation.sh holdout oracle
bash evals/harbor/ablation.sh joints oracle
```

- **holdout** uses observed counts from two hypothetical library branches. Fit a mixture on borrowing and Wi-Fi use, then predict attendance. The verifier solves the two-branch objective independently and checks the weights, explicit held-out item, predictions and reported error.
- **joints** asks for two transit prior prompts with different matrix dimensions. The verifier checks wording, labels, population, pair orientation, table dimensions and normalization instructions. There is no survey inference.

Review the narrative separately, including the direction of the forecast error or the interpretation of joint probabilities. To start four fresh Pi trials for a task, replace `oracle` with `local`. The ablation runner disables Docker networking in each study container. The host Pi process uses its own provider connection. Both pinned images predate the duplicate-count fix so the original skills comparison remains reproducible.
