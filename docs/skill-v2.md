# ECGathlon 2.0 candidate | Paired Skill

**Research draft.** This branch tests a proposed scoring rule on artificial responses. It does not change Interpretation 1.1, Dev100, the public leaderboard or the registered study. Do not use these scores to certify a winner. The oracle is an anchor and the score is unbounded across choices of panel and gap floor.

## Run offline

From the repository root after the [standard installation](../README.md), run

```sh
python -m unittest discover -s tests -p test_skill_v2.py
python -m examples.skill_readers --draws 200
```

The [stress test](../examples/skill_readers.py) builds 20 artificial pairs and 20 artificial coronary trios. It uses two contrasting structured templates with arbitrary numbers and labels. These fixtures test software behavior and have no physiological interpretation. Seed 44 gives the following output, rounded to two decimals.

| Reader | Measurement | Interpretation | Skill |
| --- | ---: | ---: | ---: |
| Reference answers | 100.00 | 100.00 | 100.00 |
| Constant valid answer | 0.00 | 0.00 | 0.00 |
| Random template | −2.50 | −0.83 | −1.67 |
| Perfect for one pair and one trio, constant otherwise | 5.00 | 5.41 | 5.20 |
| Correct rate only, constant otherwise | 4.17 | 0.00 | 2.08 |
| Gaussian noise on measurements, perfect interpretation | 31.16 | 100.00 | 65.58 |
| Always abstain | 0.00 | −33.33 | −16.67 |

The noisy reader adds independent Gaussian errors with standard deviation twice each numerical tolerance. It keeps the exact categorical labels, lists and coronary answers. The random reader samples another template independently of the target. Over seeds 0 through 199 its mean was −0.036, sample SD 6.873 and 104 of 200 scores were positive. This frequency is not a hypothesis test. No threshold, sample size or winner can be inferred from this fixture.

## Frozen response contract

The [standalone evaluator](../ecgathlon/skill_v2.py) accepts organizer-side JSON Lines. Use only independently authorized development data. Never give pairing, trio membership, patient tokens or references to the reader.

- Gold rows contain unique string `id`, unique opaque string `patient`, `tarefa` and `alvo` following the [1.1 contract](interpretation.md). One patient appears once across both panels.
- ECG rows add a frozen `pair` token, integer `age` and recorded `sex` (F or M). Require exactly two distinct patients per pair, identical age and sex. Freeze pairing upstream without examining predictions. Both directions are used. Exclude unsupported fields symmetrically by intersecting the two reference masks. Report the masked count and inspect support by field.
- COR rows use `bloco` with one one-hot reference per class per trio. The organizer verifies matching and provenance upstream. The scorer checks structure only.
- Each prediction row contains `id`, `vista` (HQ, R, N or RN) and `resposta`. A complete grid is required. Use an empty answer object for an explicit failed prediction. The existing field validator handles invalid values. A transport omission is a contract failure.
- Supply a positive minimum oracle separation in fractional units. Choose it before looking at model results. The 0.01 below is for exercising the software only.

```sh
python -m ecgathlon.skill_v2 "$D/development-gold.jsonl" "$D/frozen-answers.jsonl" --min-gap 0.01
```

The CLI prints aggregate JSON. It performs no inference, opens no network connection and makes no eligibility decision. Keep reports private pending disclosure review.

## Estimand

For each view, swap entire frozen ECG prediction vectors within each pair. Recompute the [existing component scorers](../ecgathlon/scoring.py) on the original targets, both with own and partner predictions. Recompute the same two scores with reference answers. This recomputation matters for nonlinear statistics such as macro F1. Do not average individual F1 differences.

For a domain D with scores in [0, 1], use

```
gap(D) = oracle_own(D) − oracle_swapped(D)
paired(D) = 100 × (own(D) − swapped(D)) / gap(D)
```

Reject the entire score if any required block lacks support or a domain gap is less than the supplied floor. No silent reweighting across domains or views. Within a supported block, 1.1 rules still average available fields and supported classes. Rare classes can be unstable. Audit counts before comparing panels.

| Component | Draft convention |
| --- | --- |
| Measurement M | Six equally weighted numeric event families covering all 94 numeric fields once. Preserve nested 1.1 blocks. Exclude the 13 derived categories to avoid awarding duplicate credit. |
| Structured interpretation J | Four equally weighted families covering rhythm and ectopy, conduction and morphology, repolarization, and CinC 11. Keep the 1.1 categorical, recorded-list and diagnostic scores. |
| IAM and OMI | Use 1.1 trio preferences with 1 for a win, 0.5 for a tie and 0 for an invalid comparison. Transform each mean preference p to 100 × (2p − 1). An invalid comparison contributes −100. The 50-point reference assumes exchangeable valid guesses. |
| Interpretation I | (4 × paired(J) + IAM + OMI) / 6. Each coronary task receives one family weight. |
| Overall Skill | Mean of paired(M) and I, then equal arithmetic mean across HQ, R, N and RN. Retain negative scores and values above 100. |

All weights here are design choices for this prototype. The original 1.1 image weights differ. A correct heart rate can help other fields through correlations. Excluding derived categories does not remove those correlations. Report rate-only and full blind controls in every view.

## Profile and decision boundary

Use `profile(gold, predictions, blank=..., constant=..., age_sex=..., min_gap=...)` with four frozen submissions on the same roster. Within each view and domain subtract the strongest raw score of the three controls from the reader's raw score, in points. For I use the two original coronary preferences alongside the four structured families. Robustness is the mean excess across M and I on R, N and RN only. It is descriptive and does not enter Skill again. An abstaining blank cannot lower the floor below the other two controls.

The decision candidate requires superiority to each blind control, Skill above a prespecified meaningful margin, and an independent counterfactual test. For a fixed model and a conjunction of required gates, `holm_gates` takes the maximum of the five valid one-sided p-values. It applies Holm across the entire prespecified model roster. Missing tests or readers receive p = 1. This intersection-union rule applies only to a joint claim requiring every gate. It cannot validate individual claims, data-dependent selection, invalid p-values or post hoc thresholds.

No gate p-values are generated here. A future study must specify the absolute comparison statistic, minimum effect sizes, independent sampling units, null calibration and a prespecified counterfactual pass rule. Include time, gain and axis interventions with expected directions and unchanged-field checks. Hold design work outside the confirmatory reserve. A score above zero is insufficient to qualify.

## A failure that blocks adoption

Let the two targets for one field be 0 and 0.25 in tolerance units, with utility u(e) = 2^(−e²). The oracle gap is 1 − u(0.25), about 0.0424. Predicting −0.75 and 1.00 exaggerates the separation. The resulting gap u(0.75) − u(1) is about 0.1771. This gives **417.79** even though both predictions are less accurate than the oracle.

The [regression suite](../tests/test_skill_v2.py) repeats the geometry across the numerical blocks and keeps interpretation perfect. It obtains **258.89 overall**, versus **100** for perfect answers, at the synthetic 0.01 floor. Both pass that floor. Clipping can hide the failure. Require absolute fidelity alongside discrimination and compare alternative scoring rules on fresh synthetic and development panels before considering a release.
