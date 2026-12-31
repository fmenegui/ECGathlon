# Named v2 | Strict interpretation pilot

Use this candidate protocol for the ten interpretation events. Keep its results separate from the original named and positional runs. C₄ and prediction have separate readers. The default CLI, the meaning of the ten events, scoring and historical prompt files remain unchanged.

## Inspect the exact instructions

```sh
python -m ecgathlon schema --form named-v2 > schema-v2.json
```

The two English templates, token limits and llama.cpp grammars come from [strict.py](../ecgathlon/strict.py). Each request starts with age and recorded sex from the input manifest. It sends one PNG and one text instruction in a fresh user message. There is no reference answer in the prompt. The structured task uses a 10-second trace per channel at 25 mm/s and 10 mm/mV. The coronary task expects a 3×4 page with long II. Verify layout and calibration before applying this protocol to another dataset.

| Task | Required answer | Maximum generated tokens |
| --- | --- | ---: |
| Structured | Ten ordered lines. Seven lead rows in I II III aVR aVL aVF V1 V2 V3 V4 V5 V6 order. Rhythm and subtype on line nine. Five binary strings on line ten. | 1,024 |
| Coronary | One line such as `NoMI=60 MI=30 OMI=10`. Target a total of 100. Positive totals are normalized. | 64 |

Both accept a single `?` as an abstention. A missing measurement is `?`. A missing flag group is `?`, while an all-zero group explicitly predicts absence. Amplitudes use 0.01 mV in text and mV in canonical output. Angles include both endpoints from −180 to 180. AF and flutter require unknown PR. Use no leading zeros in measurements. Binary strings retain leading zeros.

## Rehearse before using held-out inputs

Set MODEL and REVISION to the served model ID and fixed checkpoint revision. Start a compatible local vision server. This command uses synthetic inputs.

```sh
python -m ecgathlon run --dataset smoke --model "$MODEL" --revision "$REVISION" \
  --mode llama.cpp --endpoint http://127.0.0.1:8080/v1 --form named-v2 \
  --edge 0 --out rehearsal-v2 --blind
```

Use a fresh output directory for every change. Repeat the same command to resume interrupted work. The HTTP reader requests a grammar in llama.cpp mode. Chat mode uses the same prompts and post-validation without sending a grammar. Report these as separate conditions. This version requires a completion reason and disallows Python callbacks without that metadata. Record the actual checkpoint, vision projector, quantization, server build, context, image token cap and batch size independently. A revision string is a declaration. Check server logs for actual image processing. Native input bytes alone cannot establish effective visual resolution.

## Interpret the audit

* Keep raw.jsonl private. It contains original answers, task, completion reason, status, usage when supplied, time, prompt and image digests, requested limit and grammar digest when requested.
* format_audit.json records total and per-task counts. valid_fraction includes explicit abstentions. answered_fraction counts nonempty predictions. Unknown-only responses count as abstentions. A length stop discards the whole message. Other non-stop reasons, malformed text, wrong lengths, illegal numbers, invalid flag strings and zero totals count as invalid. Positive totals other than 100 are normalized and counted as normalized_sum. A numeric PR during AF or flutter is dropped and counted as pr_ignored. No automatic resampling occurs.
* The runner requires complete case and view coverage. An invalid completion yields an empty prediction and stays in scoring. The passed flag is diagnostic only. A transport failure still interrupts the job for later resumption. Keep failed runs in the study record. Never rerun only difficult cases or select a successful seed. Report failure and abstention rates by model, task, resolution and view. The manual score command checks canonical submissions only. It cannot certify raw generation history.
* The uniform_amplitudes count identifies complete sets of 72 identical amplitudes for review. These answers stay in the denominator. This flag cannot establish whether the model used the image.
* A passing audit establishes output conformance only. It cannot establish measurement accuracy, clinical validity, model identity, absence of data leakage or server compliance with grammar. Evaluate the frozen protocol on independent development ECGs and no-tracing controls before freezing a study. Report coverage alongside accuracy.

Run `python -m unittest discover -s tests` for regression checks. The HTTP tests simulate the server. Real model behavior and grammar support require an independent inference pilot.

## Stimulus and baseline checks

Named v2 defaults to the original PNG. Other forms retain 512. Use separate output directories at each edge. Chat mode does not guarantee a reasoning limit. Account for reasoning tokens and record actual image processing before comparing providers.

Run `python scripts/resolution_check.py` with the research dependencies. It exercises the readout front end used by scripts/control.py, with the same linear upsampling and intensity threshold. Twelve fixed-layout synthetic pulse trains combine four rates and three widths. For each train it changes only lead I in a synthetic ST window, in five steps from −0.2 to +0.2 mV. The endpoint gain is the recovered difference divided by 0.4 mV. The ordering fraction requires four strictly positive steps. Waveform correlation uses all leads pooled within each unmodified page. This is a diagnostic of this pixel reader, not an upper bound on image information or a clinical test.

For the independent evaluation panel, fit Constant and AgeSex on disjoint training subjects using scripts/control.py. Match the edge and evaluation manifest. Check patient independence externally because distinct file hashes alone cannot guarantee it. On the organizer side run

```sh
python scripts/control_gaps.py "$EVAL" "$RUN" "$CONSTANT" "$AGESEX" gaps.json
```

The primary specificity diagnostic reuses examples/swap.py. For eligible structured cases with all four reference measurements and a nonempty CinC reference, compare each prediction with all other predictions in its exact age and sex group. Require one ECG per subject. Report excluded singletons. No matched group means unavailable. Use mean_no_rate (QRS, uncorrected QT, QRS axis) as the primary diagnostic per view and mean (all four including HR) as secondary. Both use 2,000 exponential-weight draws on matched groups. QT can still covary with heart rate. oracle_specificity replaces predictions with references to show the gap for perfect measurements under the same swaps. This reference gap is not a mathematical upper bound on all possible contrasts. This diagnostic does not cover all ten events. Separately report reader minus Constant and reader minus AgeSex in percentage points. For IAM and OMI report reader minus 50 points, the random ranking expectation with complete responses. Missing comparisons still receive zero. A blank-page abstention is not a chance baseline.

Each control gain in gains_pp has an intervals95 entry in percentage points. Subtract the two scores for each paired Bayesian bootstrap draw before taking the 2.5th and 97.5th percentiles. The official scorer uses identical input order and seed 1024, with separate weights for exams and coronary trios. The default is 2,000 draws. A single independent unit cannot establish population uncertainty. Use --bootstrap 0 to omit these intervals.

The image_tokens field in raw.jsonl is only populated from explicit provider image token counts. Null means unreported. Total prompt usage can include text, templates and image framing. Neither count establishes effective pixel resolution.

Run `python scripts/resolution_check_adaptive.py` to repeat the same dose experiment using a matched blank page at the same resolution. This diagnostic subtracts the rendered page from the blank, clips negative values, and takes a weighted centroid per column. Access to the aligned paper template is privileged. Do not treat this as a blinded reader or extrapolate these results to arbitrary ECG layouts.

See the [three-reader development decision plan](ablation.md) for the matched panel and rate-only diagnostic.
