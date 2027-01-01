# Within-record stress tests and separate specificity gates

Experimental research proposal. The reference implementation does not change the published leaderboard, registered plan, prompts or evaluation data. A statistical pass requires a separate integrity review.

## Sampling and access

Draw a representative main cohort for the absolute score before selecting matched pairs from other people. Do not use the matched distribution to estimate population accuracy. Exclude previously fitted, exposed and evaluated people by source-level linkage. Use verification.draw_pairs with the exact stored heart rate, age and sex. Shuffle and freeze separate blocks of 128 pairs for engineering, 512 for checking, and 1,024 for further development. Never promote previously examined blocks to confirmation. Require a new source of evidence for confirmation.

Keep all identifiers outside Git. A custodian may run separate.exposure_counts on an independently exported ID-only manifest and a complete keyed dictionary of Boolean flags. Link all visits upstream. No signals or answers are needed. Unknown linkages must not be treated as negatives. Record known training overlap, potential overlap or unknown exposure for each model.

## Stimuli

Use within.stimuli on a 12 by 5,000 mV strip at 500 Hz. Randomize presentation of the four images with fresh opaque aliases, no intervention text, no paired context, identical metadata and independent calls. Render with a fixed canvas and timing density. Preserve original source signals. These are artificial interventions, not physiological ground truth.

- Axis. Project the six limb leads into a common frontal plane by least squares. Rotate by minus and plus 30 degrees. Reconstruct all six from the same basis. Chest leads stay unchanged. The target is a circular change of plus 60 degrees.
- QRS. Detect common beat centers from multilead band energy. The development stimuli use adaptive_warp. For each beat, smooth the multilead gradient magnitude and group active samples within 120 ms of the center (8% of the central maximum, gaps up to 24 ms). Estimate the left and right extent of the nearest group independently. The full displacement region begins at up to 32 ms and ends at the larger of 60 ms and the corresponding extent plus 12 ms, capped to leave at least 24 ms for tapering. Return to identity within 50 ms of that shoulder, before the adjacent midpoint or 170 ms from the center. Both arms use the same original landmarks. The original fixed map remains available as warp. Apply the same map to all leads. The two variants move each flank by 8 ms inward or outward. The nominal duration contrast is 32 ms. It is a displacement of fiducials, not an annotation of every QRS. Adjacent waves and QT can change. Check off-target changes independently. An invalid generation needs logging and must not silently shrink the denominator.
- The paired endpoint is true only when both changes have the correct sign and are within half of their target in the same person. Identical memorized responses fail. Artifact recognition, learned transforms and memorization combined with visual cues remain possible. Temporal scaling is a separate required endpoint. Retain the unchanged-ink ruler arm alongside the constant-density analysis.

## Inference

In separate.evaluate_fields supply arrays of shape (pairs, 2, 2) with columns QRS and frontal axis. Use one independent, disjoint pair per observation. For each field, G is crossed minus own loss averaged over both orientations and D is the reference distance. The accuracy loss is e/(e+t), with tolerances 16 ms and 15 degrees and circular error for axis. Invalid fields cost one. The triangle inequality gives |G| ≤ D ≤ 1. Include zero gaps. Refuse a domain with zero total separation.

Require both fields to pass their own sign-flip test and a one-sided lower bound above 10% of their own oracle contrast. The estimand is E[G]/E[D], not the average of per-pair ratios. The sign test assumes conditionally independent fair orientations. The margin test has a different null. For independent pairs with a common distribution and E[D] positive, under E[G] ≤ m E[D], each factor 1 + b(G−mD)/(1+m) is positive with expectation at most one for b in (0,1). Independence bounds the expected product by one. Average five prespecified products over the bets defined in separate.BETS. Markov's inequality controls rejection at threshold 1/alpha. Each factor decreases with m because G+D ≥ 0. Inversion therefore gives a one-sided lower bound. The fallback −1 is the trivial lower bound. This proof also applies under corresponding conditional mean restrictions. Matching alone does not imply either assumption. A fixed heterogeneous roster does not automatically support population inference.

For an auxiliary patient sample, decide requires one observation per person for each gate. Count incomplete observations as failures. Require exact one-sided binomial lower bounds above 95% for complete coverage, above 80% for joint temporal success, above 80% for joint within-record success and above 50% for individual wins exceeding two points against each baseline. Also require mean gain at least two points against each baseline. The binomial bounds assume independent patients with a common success probability. Use the same frozen family size K everywhere. Requiring every component controls the union null within each model. Bonferroni over K controls the family under prospective valid sampling and tests. These are not simultaneous confidence intervals for every statistic. Do not select K after seeing results.

## Synthetic verification

Run python -m unittest discover -s tests -p test_within.py and then the full suite. No data are distributed with these utilities. Changing an endpoint, sampling rule or threshold requires a fresh evaluation.


## Window sensitivity

The optical reader defaults to the historical search interval of -70 to +108 ms
relative to the beat center. The optional wide=True diagnostic uses -120 to
+120 ms and an earlier noise window. Both changes can affect boundary estimates.
Use python -m examples.verify_tool_controls for a crossed synthetic check.
Compare both warps under the same reader. Verify displacement separately with
known landmarks. The synthetic grid varies rate and width together across 32
fixtures. It does not establish valid QRS labels in bundle branch block.
Keep the eligibility protocol open pending independent validation.
