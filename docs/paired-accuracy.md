# Paired Accuracy | Mathematical guarantees and counterexamples

This is an experimental alternative to [paired Skill](skill-v2.md) for an independently designed development study. The original evaluator and examples remain unchanged. No real patient data, model calls, or confirmatory results enter the comparison.

## Why the exact five requirements conflict

Suppose every image-blind rule must have expected score zero. This includes deterministic constant rules. On two targets of 100 and 120 ms, predicting 100 for both yields absolute errors 0 and 20. Predicting 180 for both yields errors 80 and 60. Every error strictly increases. Both rules are blind, so both must have score zero, even if a scoring algorithm uses internal randomization. This contradicts strict monotonicity in expected score. The same argument works with all other fields fixed. It rules out the universal version of the five requirements.

We replace universal equality by **no positive expected score for exchangeable blind outputs**. We also report an exact-null contrast as a diagnostic. It is never added to the score.

## Definition

Fix disjoint matched pairs, reference masks, weights, conditions and the scoring rule before collecting predictions. For a paired field let a and b be its references, x and y its predictions. For one pair define

- Own loss: $L=(d(x,a)+d(y,b))/2$.
- Crossed loss: $X=(d(x,b)+d(y,a))/2$.
- Reference separation: $D=d(a,b)$.

Use the same letters for their weighted means inside a domain and view. Average first, divide second. Require $D$ above a positive, prespecified floor (equality allowed). Reject unsupported blocks and low-separation panels for all readers. Retain equal-reference fields in the loss. The examples use 0.01 only as a synthetic setting.

$$
A=100(1-2L/D), \qquad C=100(X-L)/D.
$$

Report the arithmetic mean of A across two domains (measurement and interpretation) and four views with equal weights. **A is a signed score in points. It is not a percentage or bounded below by −100.** C is a separate diagnostic with the same weights. Report all denominators, losses and weighted coverage. A failed submission with a missing row cannot be scored. An explicit missing or invalid prediction has loss one, with no denominator change.

### Distances

- Numerical fields use $d=e/(t+e)$ where e is absolute error or shortest circular distance and t is the 1.1 tolerance. At one tolerance loss is 0.5. For positive t the transform is strictly increasing, concave and zero at zero. Concavity gives $f(u)+f(v)\ge f(u+v)$ by applying it at fractions $u/(u+v)$ and $v/(u+v)$ of the total. Hence transformed distance obeys the triangle inequality. Angular equivalents identify the same point.
- Categories use the discrete metric. Sets use Jaccard distance, with both empty sets at distance zero. For a uniformly random ordering of the vocabulary, map each set to its first item, or to a special empty symbol. The probability the two symbols differ equals Jaccard distance. Each ordering induces a discrete pseudometric, so the average obeys the triangle inequality.
- Within each coronary trio compare each infarction against the control for IAM using 1 minus the no-infarction probability. Compare the occluded and non-occluded infarctions for OMI using the occlusion probability. Use absolute error against binary targets. These are point errors, not a proper probability calibration score. The control appears in both IAM comparisons with half weight each.
- A missing prediction is a separate symbol at unit distance from every valid target. This preserves the triangle inequality. All guarantees refer to scored fields after fixed parsing and validation.

### Aggregation

Use the [same partition](../ecgathlon/skill_v2.py) as Skill, including 94 numerical fields and excluding 13 derived categories. In measurement, average equally over the six event families, then equally within nested blocks, supported fields and eligible pairs. In interpretation give one sixth to each of four structured families and each of the two coronary tasks. All three quantities L, X and D use exactly the same roster and weights. Intersect reference availability within a pair. This is a new interpretation loss. Macro F1 and rank preferences from Skill would not support the metric proof. The two methods receive identical submissions, but their differences include this loss change.

## Guarantees

1. **Oracle.** Since $0\le L\le1$, $100(1-2/D)\le A\le100$. A positive minimum gap provides a finite lower bound for the study. A equals 100 precisely when every positively weighted scored error is zero. Unscored fields, equivalent angles and untested probability components cannot be identified by this score.
2. **Blindness.** Triangle and reverse triangle inequalities give $L+X\ge D$ and $|X-L|\le D$. Thus $-100\le C\le100$ and $A=C-100(L+X-D)/D\le C$. Conditional on the frozen references and masks, if the joint outputs of each compared pair are invariant in law to exchanging the two positions, then $E[X]=E[L]$, $E[C]=0$ and $E[A]\le0$. Equality for A requires triangle equality almost surely. The synthetic random and constant readers satisfy it because they use endpoint templates or probabilities between binary targets. A constant outside the target interval can score below zero. If metadata, order, recording artifacts, leakage or unequal priors break exchangeability, image blindness alone does not imply this null.
3. **Monotonicity.** Holding reference support fixed, increasing any positive-weight loss by $h>0$ decreases its domain score by $200wh/D$. Here w is that prediction's weight including the factor one half for its pair. Strict monotonicity holds for increased valid numeric error, or any increase in the chosen loss, with no compensating improvement elsewhere. For already invalid responses, ties and saturation are possible.
4. **Abstention.** The loss of withholding a field is one, at least as large as any valid loss. Deleting a prediction cannot increase A with the remaining predictions fixed. In contrast, replacing a reversed answer by an omission can improve C. This is why C is diagnostic only.
5. **Exaggeration.** Moving both answers outward from their correct targets increases own error. A strictly falls even if the separation between predictions grows. A change that corrects underestimation can increase the separation and legitimately improve A. No guarantee is made for mixed improvements and deteriorations.

The scoring guarantees concern the evaluation instrument. They cannot establish an internal reasoning mechanism, data provenance, absence of memorization or clinical safety.

## A screen for a positive result

Use an additional, prespecified one-sided screen on measurement fields excluding heart rate, RR, QT and corrected QT. This removes direct credit for those fields in the screen only. Other features may still correlate with heart rate. Combine each pair's weighted contributions to X minus L across all remaining fields and all four views into one number $z_i$. Never count four views as four independent patients.

Under the stronger null of independent fair orientations conditional on each pair's unordered output bundles and the fixed design, the total has the distribution of $\sum_i \epsilon_i |z_i|$ with independent uniform signs. For $T=\sum z_i$ and $V=\sum z_i^2$, set

$$p_b=\exp(-T^2/(2V))$$

when T is positive and set it to 1 otherwise. The conditional moment generating function is a product of coshes, bounded by $\exp(\lambda^2 V/2)$ since $\cosh(u)\le\exp(u^2/2)$. Markov's inequality at $\lambda=T/V$ yields the bound. For any fixed level q, $P(p_b\le q)\le q$. This is conservative, not an exact randomization p-value. Apply a union bound across a frozen family of K readers at $q=\alpha/K$ to control the probability of any false pass at alpha. Include every selection opportunity or account for selection separately. A mandatory screen is not sufficient to qualify a model. Missingness patterns can differ between cases, so require a separate coverage audit. The CLI never declares a winner.

## Reproduction

From the project root after installation, run

```sh
python -m unittest discover -s tests -p test_paired_accuracy.py
python -m examples.compare_accuracy --draws 200 > ../comparison.csv
```

The [paired driver](../examples/compare_accuracy.py) generates the predictions once per draw using the unchanged [Skill simulator](../examples/skill_readers.py). The first seven rows use seed 44 and 20 pairs with 20 trios. The eighth uses the original one-pair exaggeration fixture. The remaining rows use random seeds 0 to 199. The noisy reader has perfect interpretation, not two-tolerance errors on all tasks.

| Synthetic reader | Skill | A | C |
| --- | ---: | ---: | ---: |
| Oracle | 100.00 | 100.00 | 100.00 |
| Constant template | 0.00 | 0.00 | 0.00 |
| Random, seed 44 | −1.67 | −1.67 | −1.67 |
| Perfect on 5%, constant otherwise | 5.20 | 5.00 | 5.00 |
| Heart rate only | 2.08 | 2.08 | 2.08 |
| Numerical noise, SD two tolerances | 65.58 | 33.56 | 63.98 |
| Always abstain | −16.67 | −125.00 | 0.00 |
| Outward error of 0.75 tolerances | 258.89 | −114.29 | 67.86 |

For the last row, numerical target distance is 0.25 tolerances so D = 0.2. Own loss is 0.75/1.75. Measurement scores −328.57 and interpretation scores 100. Their mean is −114.29. The penalty reflects limited separation of the reference pair. A floor prevents division by a vanishing gap but still requires sensitivity analysis.

Over the random sweep, Skill had mean −0.03623 and sample SD 6.87307. A and C both had mean −0.03594 and sample SD 6.86571. All three had 104 positive draws. The screen passed once at 0.05 and zero times at 0.05/14. These empirical counts do not prove the error guarantee. It follows from the stated assumptions. Before a leaderboard release, validate the metric on new development panels, freeze gap floors, missingness and meaningful effect thresholds, review subgroup stability and test independent counterfactual interventions.
