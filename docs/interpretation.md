# Interpretation protocol 1.1

The reader sees a single ECG image, age and recorded sex. The main layout is fixed. One structured response feeds all applicable events. The reader never receives the scoring mask, clinical report, patient ID, study split or matched trio.

## Events

| # | Event | Reference content | Scoring family |
| ---: | --- | --- | --- |
| 1 | Timing | Rate, RR, P, PR, QRS, QT, Fridericia QTc | Continuous error |
| 2 | Voltage | P, Q and T amplitudes, limb R and S | Continuous error |
| 3 | Rhythm | Family, sinus subtype and ectopy | Macro-F1 and balanced Dice |
| 4 | Axis | P, QRS and T angles and QRS category | Circular error and macro-F1 |
| 5 | R progression | Precordial R/S amplitudes, changes and transition | Error and macro-F1 |
| 6 | P and QRS | Polarities, intervals, Q duration, conduction and morphology | Error, macro-F1 and Dice |
| 7 | ST and T | J amplitude, T polarity, QTc and repolarization | Error, macro-F1 and Dice |
| 8 | CinC 11 | Recorded diagnostic code set | Macro-F1 times list coverage |
| 9 | MI (IAM) | Both MI cases versus their matched control | Paired preference |
| 10 | OMI | Occlusion versus non-occlusion among matched MI cases | Paired preference |

The structured panel uses the first eight events. The last two require the coronary panel. The original combined design had 237 structured exams and 100 coronary trios, for 537 exams and 2,148 case-view responses per prompt format. This is a study-specific mapping. No official challenge ranking is reproduced.

### Deterministic scoring

- [The contract](../ecgathlon/protocolo.py) defines 94 numeric fields, 15 categorical fields and five lists. Run `ecgathlon schema` for the exact field order, tolerances, units, events, weights, prompt and grammar. Compact amplitudes are integers in hundredths of a millivolt. Python dictionaries use mV.
- Numeric credit is $2^{-(e/t)^2}$ for error e and tolerance t. Angular errors follow the shortest arc. Missing answers receive zero on eligible fields. Unavailable references are masked.
- Categorical scores average F1 over supported classes. Four finding lists use per-exam Dice averaged equally across supported reference-empty and reference-positive strata. Two explicitly empty lists agree. Omitting the list earns zero.
- CinC 11 averages class F1 for supported positive codes and multiplies by the proportion of valid lists. This scoring revision followed initial data inspection. A missing code may reflect incomplete documentation.
- Coronary submissions are three probabilities summing to one. Each trio has one control, one MI without occlusion and one MI with occlusion. For MI, compare 1 minus the no-MI probability between each MI and the control, then average. For OMI, compare the occlusion probability between MI cases. A win earns 1, a tie ½ and an invalid comparison zero.
- Average eligible fields within a block, then blocks within each event and events within each view. A missing required block prevents a full event score. A partial panel can report individual fields or events. A full index requires all ten events.

| View | Transformation | Index weight |
| --- | --- | ---: |
| HQ | Native page | 1/2 |
| R | Reduce each dimension by four with area averaging, then restore by nearest neighbor | 1/6 |
| N | Add seeded Gaussian noise with nominal standard deviation 26 on an 8-bit scale and saturate | 1/6 |
| RN | R followed by N | 1/6 |

The weighted index is on a 0–100 point scale. It combines heterogeneous measures. The default Bayesian bootstrap uses 2,000 exponential weights per independent patient or trio, with seed 1024. Use the same weights across configurations. Training variation requires separate retraining experiments.

### Joint agreement

The [joint plugin](../examples/joint.py) computes J among cases with a nonempty reference code set and four eligible measures. J requires exact set equality and M₄ on the same exam. Its numerator, denominators and marginal agreements are separate from C₄. The [swap plugin](../examples/swap.py) is an earlier matched-group gap diagnostic with a different estimand.

## Commands

Set `D` to a local working directory and prepare a [structured or mixed dataset](data.md#interpretation-input). Run export and scoring on the organizer side. A blind participant receives only the exported folder. The example uses a constant reader for integration checks.

```bash
ecgathlon schema --form named
ecgathlon export --dataset "$D/organizer" --out "$D/blind"
ecgathlon run --dataset "$D/blind" --adapter examples/reader.py --model constant --track control --blind --out "$D/run"
ecgathlon check "$D/run/predictions.jsonl" --dataset "$D/blind"
ecgathlon score "$D/run/predictions.jsonl" --dataset "$D/organizer" --metric examples/joint.py --metric examples/mae.py --out "$D/scored"
```

For a vision model, use a local OpenAI-compatible server. The default client accepts loopback addresses only. With llama.cpp add `--mode llama.cpp` for grammar-constrained generation. Record that distinction.

```bash
ecgathlon run --model my-vlm --revision my-checkpoint --endpoint http://127.0.0.1:8000/v1 --dataset "$D/blind" --form both --edge 512 --blind --out "$D/reader"
ecgathlon compare "$D/reader/named/predictions.jsonl" "$D/reader/positional/predictions.jsonl" --dataset "$D/organizer" --out "$D/difference"
```

Each form has its own subdirectory. Repeating an identical interpretation run resumes completed requests after consistency checks. Record maximum edge as 0 for native or 512, 1024 or 2048 for resized pages. Edge resizing is independent of R degradation. Keep named and positional formats separate. For an offline report, use `ecgathlon report A=directory1 B=directory2 --out comparison.html` on scored runs of the same panel.

## Extension points

Adapt [reader.py](../examples/reader.py) or [adapter_template.py](../examples/adapter_template.py). An adapter implements `predict(request)`. An extension metric implements `compute(records)` and runs on the organizer side once per view. The [checklist](../examples/checklist.py) shows how to report full-credit counts per field. Only run trusted local code.
