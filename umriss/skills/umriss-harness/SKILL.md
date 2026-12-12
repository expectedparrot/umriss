---
name: umriss-harness
description: Coding agent setup and orientation for Umriss. Use when starting a study, choosing a workflow from available data, or resuming a run.
---

# Start an Umriss study

Run `umriss guide` for the workflow. In a source checkout, use `./.venv/bin/umriss` if the command is missing from PATH. For a setup-only request, confirm the CLI works and ask what the user wants to study. Leave the workspace unchanged until there is a task.

## Choose guidance from the available data

| Starting point | Read first |
| --- | --- |
| Published percentages and question wording | `umriss skills show battery` |
| A survey ready for candidate profiles | `umriss skills show support-design` |
| Individual answer histories | `umriss skills show respondent-twins` |
| A measured bank and population targets | `umriss skills show calibration` |
| A question reserved for evaluation | `umriss skills show validation` |
| Model estimates of joint distributions | `umriss skills show synthetic-targets` |
| Poor fit or repeated profiles | `umriss skills show diagnostics` |

For other tasks, run `umriss skills search "<task>" --snippets`. Follow a relevant `show_command` and read `data.content`. Check command arguments with `--help`.

## Expected Parrot access

Local prompt preparation needs no login. For Expected Parrot access, run `ep auth status` in the study directory. If no key is configured, verify that Git ignores `.env` and have the user run `ep auth login` there. Browser sign-in saves `EXPECTED_PARROT_API_KEY` in that directory’s `.env`. Verify connectivity with `ep check`. Never ask for the key in chat or display the file.

## Work within the requested scope

For an existing study, use its tag and metadata. After each stage run `umriss next --tag TAG --metadata METADATA.json`. Include `--prompt-dir` if the prompts are in a custom directory. Follow the recommendation up to the user's stopping point. Keep the prompts, IDs, manifests, raw results and diagnostics together.

For a prompt review, check both coverage and duplicate bodies. Different job IDs can label identical text. Explain which options the prompts cover and which population relationships remain unknown from marginals alone.

Umriss prepares Jobs. Before external or paid inference, read `umriss skills show edsl-execution`, inspect the Jobs and returned EDSL command, and report the model, expected calls and likely cost when available. Obtain approval before running the command externally. Register the Results, preserve incomplete attempts and use the audit to retry only missing jobs.
