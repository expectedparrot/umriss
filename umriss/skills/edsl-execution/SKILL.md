---
name: edsl-execution
description: Set up Expected Parrot API key authentication, export EDSL jobs, register results and recover missing jobs after incomplete_results, failed calls or retries.
---

# Run and recover an external attempt

## Check authentication for Expected Parrot runs

Run `ep auth status` in the directory where you will run EDSL. If no key is configured, check that `git check-ignore .env` prints `.env` in a Git project. Have the user run `ep auth login` there and sign in through the browser. EDSL writes `EXPECTED_PARROT_API_KEY` to the local `.env`. Never ask for the key in chat, print it or commit it.

Run `ep check` to verify access before inference. A successful login does not authorize model calls.

## Execute and register

1. Read `umriss guide ep-boundary`. Inspect the exported .jobs.ep file and the command returned by Umriss. Report model, expected call count and estimated cost when available. Obtain approval before external or paid inference.
2. Run the returned `ep run` command externally. Preserve the original Jobs, Results, prompts and manifest. Use the returned registration command for this workflow.
3. For incomplete_results from `umriss support register-results`, retain every Results package. Use `umriss support audit-results --help` to audit all attempts against the original prompts.
4. Pass the audit's missing_job_ids.csv to `umriss support export --job-ids` with a distinct retry tag. Preserve job IDs and source-attempt attribution. Review the retry cost and approval before running again.
5. Audit the combined attempts. Never fill in failed calls or silently drop missing rows. Follow `umriss next --tag TAG --metadata METADATA.json` for the original run.
