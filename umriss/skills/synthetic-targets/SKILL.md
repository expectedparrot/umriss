---
name: synthetic-targets
description: Build model priors and consensus targets for marginal probabilities or joint tables across question pairs.
---

# Audit model-derived constraints

Read `umriss guide synthetic-targets`. Declare the population, question pairs, model panel and agreement rule before observing results.

1. Choose `umriss prior build-marginals` for single items or `umriss prior build-joints` for pairs. Confirm the option order on both axes.
2. Follow `umriss skills show edsl-execution` for the external boundary. Use the prior workflow's registration command and check completeness by job, model and service with `umriss prior parse`.
3. Run `umriss prior consensus` and `umriss targets audit`. Preserve rejected tables and provenance. Label synthetic constraints separately from observed quantities.
4. Before `umriss targets fit`, verify that the bank measures the necessary features. Document any conditional independence assumption and obtain explicit authorization for it.
