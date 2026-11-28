# Umriss workflow guide

Define the population and the published marginal distributions the panel should match. Align the categories, denominators and units in the target battery with the candidate profiles. Reserve separate outcomes for assessing predictions after fitting.

Inspect the bundled Pew battery to see its metadata before choosing fit and evaluation variables.

```bash
umriss battery inspect examples/pew_w154/pew_w154_metadata.json
```

Fit weights and examine the residual gap for each target as well as weight concentration. Report held-out prediction quality separately from fit to the marginals. Matching separate marginal totals leaves the joint distribution underdetermined.

[Package setup and reference](README.md)
