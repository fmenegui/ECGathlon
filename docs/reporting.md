# Reporting checklist

Use one report per model revision, task, representation and assistance condition. Preserve all evaluation records in the authorized study environment. Share aggregate outcomes only after an appropriate review.

## Before inference

- Record study purpose, development or confirmatory status, protocol version, repository commit, dataset release, dates, centers and eligibility.
- Freeze exclusion rules, person and duplicate checks, matching, allowed inputs, reference masks, repeated readings, precision targets and comparisons.
- Record training data, known overlap, unavailable exposure information and prior access to this panel. Separate development, consecutive evaluation and enriched stress panels.
- Preserve the blind manifest and its digest independently. Check that the execution environment cannot reach the keys.

## Model and transport

Record the full model identifier and revision, engine and revision, quantization, processor and chat template, hardware, maximum image dimension, effective image tokens, context length, output limit, grammar, temperature, seed, concurrency, tool access and retry policy. Describe how reader state was reset. Record failures independently of malformed answers. Archive the raw return and parser version.

## Results to report together

| Analysis | Required context |
| --- | --- |
| C₄ | Matched and unmatched people, group sizes, comparisons, four components, oracle, operational score, coverage by field, four-field completeness, C₃ without rate and uncertainty |
| Absolute error | Eligible people, M₄ numerator and denominator, field MAE in physical units, fraction within tolerance and missing counts |
| Ten events | References per block, each view and event, index if complete, prompt format, paired differences and uncertainty |
| Tool assistance | Tool-only baseline, action counts, rate of copied versus revised values, coverage, latency and comparison to direct vision |
| Prediction | Cohort, endpoint, follow-up window, event count, prevalence, coverage, uncertainty and calibration or error on the appropriate scale |

## Interpretation

Paired comparisons must share the same eligible cases and resampling weights. Adjust for multiple comparisons in the prespecified family, or identify the contrasts as exploratory. Distinguish variation over patients, repeated generations and retraining. Report the resampling unit and uncertainty method. A point estimate on an exposed development panel does not establish generalization. A perfect C₄ alone cannot establish accurate clinical interpretation.

## Evidence package

Use the [health reporting map](health.md), [controlled reading workflow](study.md) and [clinical review procedure](governance.md). Include an explicit selection diagram and denominator for each estimate. Document the date of each source snapshot, each model update and every failed or superseded run. Keep a separate amendment log. Report null findings and unknowns. State what was inspected before choosing an outcome. Document any patient input, conflicts, funding and protocol access in the manuscript. Cite original sources and the precise version of this software.
