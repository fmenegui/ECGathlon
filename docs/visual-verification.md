# Visual verification | prospective development proposal

These utilities never certify a reader or modify the public score. Run only on a separately authorized development pool. No patient manifests or outputs belong in the repository.

## Selection before inference

Use one exam per unique patient, exclude all exposed, fitted and held-out patients upstream, then call ecgathlon.c4.verification.draw_pairs with a fixed seed and requested count. Rows require opaque patient and id strings, age in completed years, sex F or M and alvo with four complete references. Duplicate IDs, repeated patients, explicit exclusions and insufficient capacity fail closed. Exclude incomplete references before sampling. The deterministic shuffle operates inside exact age, sex and stored FC strata, drops a random leftover for odd groups and samples disjoint pairs uniformly from the shuffled pair list. This targets matchable patients, not all comers. Never round heart rate or select for large outcome differences. Freeze the manifest and seed outside version control. Retrain any affected supervised reader without evaluation patients.

## Inference

Call contributions(pairs, answers, truth) on ID-keyed parsed field dictionaries. Missing fields incur unit loss and a missing row raises. For multiple views average the paired differences within each pair before sign_flip. Scores use QRS and axis only. The two-sided patient swap supplies one sign per pair. Conditional on independent fair orientations given unordered outputs and fixed references, all sign patterns are equally likely. Matching alone does not establish this assumption. Reject metadata leakage and order cues. Zeros and ties are retained. With up to 18 nonzero pairs enumerate the signs, otherwise count random totals at least as large as observed and use (1 + hits)/(1 + draws). Round the statistic contributions to micro-points before sign flips. Freeze the independent seed and draw count in advance. Require a mean at least two points as a separate sample effect gate. This tests symmetry, not a population mean above two points.

## Scale and stress

In scale_control.draw, w is horizontal paper span relative to baseline, v is speed relative to 25 mm/s. Fixed-density rendering uses 3/v horizontal pixels per mm and 3 vertical pixels per mm. Therefore each second covers 75 pixels and a 10-second normalized strip covers 750w/v pixels. This changes pixel aspect on purpose. In fixed mode a joint scale change preserves the wave coordinates, making invariance alone particularly weak. The isolated ruler arm in fixed mode no longer holds the ink fixed. Report the original unchanged-ink ruler control separately. The original renderer is the density stress arm. Measure the delivered pixel spacing again after any downstream scaling.

visible_read uses the printed timing ticks and observed ink endpoints on the known layout. It receives no scale factors. Treat it as a technical reference. It is distinct from both the metadata-assisted original instrument and the empirical calibration patch. Retain both renderers and score the same reader on both.

## Joint test

For each independent patient require the expected QRS change within 50% relative error at both factors 0.5 and 1.25 for ruler and stretch, and at most 16 ms change at both factors for paper. Missing predictions fail. evidence returns the number passing all six, the one-sided exact lower bound and the binomial tail under success probability 0.8. Require lower bound above 0.8. For a frozen family K test at 0.05/K. For multiple mandatory gates take the intersection, never the best test. The union bound across K only applies prospectively to valid component tests under their assumptions. Independent patients and a common binomial rate are assumed for the confidence bound. Do not treat a point estimate of coverage as a population guarantee. Preserve separate complete-case coverage, every field, and blind controls. No retrospective winner. Do not select K based on outcomes.

## Display

Keep the raw 0–100 score. Display 100(S−B)/(100−B) separately with the same prespecified blind reader B below 100 on the same records. Values can be negative. The transform is strictly increasing and preserves order. It is not a p-value or evidence of visual reading.
