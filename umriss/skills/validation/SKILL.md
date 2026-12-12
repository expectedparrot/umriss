---
name: validation
description: Validate predictions on held-out questions with leave-one-out evaluation, baselines and population error comparisons.
---

# Test generalization to unseen items

Decide whether the unit of prediction is a population share or an individual answer. Choose the holdout items and freeze the design before examining evaluation results.

1. For a measured bank, inspect `umriss validate marginals --help`. Use the same items, population and option order for each comparison.
2. Keep each held-out distribution out of fitting and tuning. Check for leakage through prompt examples, derived features and priors. Report any exposure.
3. Compare item-level errors against available baselines. Inspect the worst items as well as the average. Preserve the validation tables and use `umriss compare` for repeated runs.

If `umriss validate --help` lists `respondents`, use `umriss validate respondents` for an individual-level test and compare Brier scores. Agreement on population totals alone cannot establish individual accuracy.
