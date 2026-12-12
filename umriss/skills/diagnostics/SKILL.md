---
name: diagnostics
description: Troubleshoot concentrated fitted weights, low effective support, duplicate profiles, poor fit and uniformity failures.
---

# Locate the source of a poor fit

1. Inspect parse diagnostics with `umriss support inspect --diagnostics TAG_parse_diagnostics.csv`. Trace invalid vectors to raw responses. Preserve failures and never repair probabilities by hand.
2. Run `umriss support uniformity`. Inspect option coverage and repeated joint patterns. Balanced single-item averages can hide identical profiles.
3. Compare effective_support and held_in_residual across rho values. If weights are too concentrated, identify the few profiles carrying most mass and the constraints only they satisfy.
4. Check codes and denominators before expanding support. If a needed region is missing, document the gap and evaluate a revised design under a fresh tag. Keep the original comparison.

Use `umriss guide diagnostics` for inspection and reporting commands. Report any remaining coverage failures alongside the fit.
