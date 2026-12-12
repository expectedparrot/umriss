---
name: respondent-twins
description: Forecast individual answers from respondent histories or microdata and evaluate new categorical questions.
---

# Choose a forecast from the available data

Check `umriss twins --help` first. If `predict-respondents` is absent, stop before the steps below. For aggregate evaluation use `umriss skills show validation`. Individual forecasts require a version with respondent support.

Keep the respondent CSV local. Read `umriss guide respondent-twins` for the full sequence.

1. Align codes with metadata. Use history_key only for comparable answer meanings across questions.
2. Run `umriss validate respondents` on known items. Compare history and pooled baselines by item before introducing joint priors.
3. When adding question-pair priors, inspect `umriss skills show synthetic-targets`. Check changes in individual Brier scores and population total variation separately.
4. Use `umriss twins predict-respondents --help` for the unseen target. Preserve respondent identifiers locally and export only cleared aggregates.

With published shares alone, use `umriss twins transfer-marginals` for population forecasts. Individual histories cannot be recovered from those shares.
