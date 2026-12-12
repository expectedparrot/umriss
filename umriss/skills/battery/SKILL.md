---
name: battery
description: Turn aggregate survey percentages or published marginals into battery metadata with question text, response codes and proportions.
---

# Start with published shares

Check that the items refer to the same population, wave and denominator. Record how the source treats missing answers. A percentage among eligible respondents can differ from a percentage among all adults.

1. Inspect existing metadata with `umriss battery inspect METADATA.json`. For a new workspace use `umriss init`, then `umriss battery create --help`.
2. Use `umriss question add` for each item. Preserve the original option order and codes. Declare the direction for an ordinal scale.
3. Use `umriss marginal add` in that same order. Enter 42% as 0.42. Resolve missing categories or rounding discrepancies against the source before fitting.
4. Compile with `umriss battery compile` and inspect the result. Verify one item against the source label by label.

For a reusable synthetic panel, continue with `umriss skills show support-design`. For individual answer histories, see `umriss skills show respondent-twins`.
