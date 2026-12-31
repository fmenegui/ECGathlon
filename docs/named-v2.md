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
| Coronary | One line such as `NoMI=60 MI=30 OMI=10`. Integer weights must sum to 100. | 64 |

Both accept a single `?` as an abstention. A missing measurement is `?`. A missing flag group is `?`, while an all-zero group explicitly predicts absence. Amplitudes use 0.01 mV in text and mV in canonical output. Angles include both endpoints from −180 to 180. AF and flutter require unknown PR. Use no leading zeros in measurements. Binary strings retain leading zeros.

## Rehearse before using held-out inputs

Set MODEL and REVISION to the served model ID and fixed checkpoint revision. Start a compatible local vision server. This command uses synthetic inputs.

```sh
python -m ecgathlon run --dataset smoke --model "$MODEL" --revision "$REVISION" \
  --mode llama.cpp --endpoint http://127.0.0.1:8080/v1 --form named-v2 \
  --edge 512 --out rehearsal-v2 --blind
```

Use a fresh output directory for every change. Repeat the same command to resume interrupted work. The HTTP reader requests a grammar in llama.cpp mode. Chat mode uses the same prompts and post-validation without sending a grammar. Report these as separate conditions. This version requires a completion reason and disallows Python callbacks without that metadata. Record the actual checkpoint, vision projector, quantization, server build, context, image token cap and batch size independently. A revision string is a declaration. Check server logs for actual image processing. Native input bytes alone cannot establish effective visual resolution.

## Interpret the audit

* Keep raw.jsonl private. It contains original answers, task, completion reason, status, usage when supplied, time, prompt and image digests, requested limit and grammar digest when requested.
* format_audit.json records total and per-task counts. A stopped and correctly structured answer must yield a canonical prediction to count as ok. Unknown-only responses count as abstentions. A length stop discards the whole message. Other non-stop reasons, malformed text, wrong lengths, illegal numbers, invalid flag strings and incorrect sums fail validation. No repair, renormalization of incorrect sums or automatic resampling occurs.
* The runner requires complete case and view coverage, zero invalid attempts and at least one non-abstaining answer for each represented task before it exports predictions. It exits with an error on a failed audit. Keep failed runs in the study record. Never rerun only difficult cases or select a successful seed. Report failure and abstention rates by model, task, resolution and view. The manual score command checks canonical submissions only. It cannot certify raw generation history.
* The uniform_amplitudes count identifies complete sets of 72 identical amplitudes for review. These answers stay in the denominator. This flag cannot establish whether the model used the image.
* A passing audit establishes output conformance only. It cannot establish measurement accuracy, clinical validity, model identity, absence of data leakage or server compliance with grammar. Evaluate the frozen protocol on independent development ECGs and no-tracing controls before freezing a study. Report coverage alongside accuracy.

Run `python -m unittest discover -s tests` for regression checks. The HTTP tests simulate the server. Real model behavior and grammar support require an independent inference pilot.
