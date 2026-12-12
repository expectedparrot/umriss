---
name: calibration
description: Fit population weights to observed marginals and compare regularization settings using residuals and effective support.
---

# Calibrate a measured bank

Use a strictly parsed bank and inspected metadata. Identify the items whose shares are available at prediction time.

1. Check `umriss support uniformity --help` and inspect the unweighted bank. A target outside the range of all candidate probabilities cannot be matched by a weighted average.
2. Inspect `umriss fit --help`. Use `--include-item` or `--exclude-item` to define fitting items. Record the rho values you compare.
3. Compare held-in residuals and effective support together. Save weights, diagnostics and the exact bank used to fit them. Preserve all weight mass when predicting.

If a few profiles dominate, read `umriss skills show diagnostics`. To measure predictive performance, use `umriss skills show validation`.
