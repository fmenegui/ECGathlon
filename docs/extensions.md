# Controls and research extensions

Keep all analyses on this page separate from the ten-event index. These modules implement research procedures. Published code alone provides no evidence of independent validation.

## Layout and resolution

[The paper renderer](../ecgathlon/paper.py) accepts an array shaped `(12, 5000)` in mV. The crossed layouts keep calibration marks visible. A waveform-free page can expose patient-specific layout cues if vertical spacing follows the signal.

| Layout | Tracing present | Tracing removed |
| --- | --- | --- |
| Adaptive spacing | A | C |
| Fixed rows and baselines | B | D |
| Fixed rows with amplitude-dependent centering | E | F |

Call `make(signal, "B")` for the main page and `make(signal, "D")` for its fixed blank control. Check blank-page identity before adding noise. The supplementary image stress grid combines linear size factors 1, 1/2, 1/4 and 1/8 with noise standard deviations 0, 26 and 52. Keep this grid distinct from the primary four views and from model-side resizing.

## Control readers

[Supervised controls](../ecgathlon/controls.py) include ExtraTrees, MLP-HQ trained on native pages and MLP-4 trained across HQ, R, N and RN. Constant and AgeSex supply non-image controls. A fixed-template digitizer extracts the traces and estimates beat features. The structured target encoder handles angular components and maps class outputs to the interpretation schema. Fit every transform and estimator on the training split only.

Install the research extra and prepare a **separate** interpretation training dataset containing the relevant tasks and full target vocabulary. Use subject-level exclusion checks before invoking the script. Set `D` to your private workspace.

```bash
python scripts/control.py "$D/train" "$D/blind" --model MLP-4 --train-edge 0 --edge 512 --out "$D/mlp"
ecgathlon score "$D/mlp/predictions.jsonl" --dataset "$D/organizer" --out "$D/mlp-score"
```

For a metadata-free structured control, pass `no_metadata=True` to `controls.build`. The stand-alone C₄ [optical reader](../ecgathlon/c4/optical.py) instead measures a reconstructed median beat directly on pixel-derived signals without training. It assumes the known simulated geometry. Its output does not validate performance on photographs or unseen clinical layouts.

## Scale interventions

[The experimental time renderer](../ecgathlon/c4/interventions.py) changes trace width w and printed speed v relative to the baseline, with 3 px/mm, 10 mm/mV and calibration pulses. Use a separate baseline with this renderer. Seven conditions are generated from baseline and two factors s, 0.5 and 1.25.

| Condition | w | v | Rate multiplier | QRS and QT multiplier |
| --- | ---: | ---: | ---: | ---: |
| Base | 1 | 1 | 1 | 1 |
| Ruler | 1 | 1/s | 1/s | s |
| Stretch | s | 1 | 1/s | s |
| Paper | s | s | 1 | 1 |

The frontal axis remains unchanged. `render` draws the panels. `ink_hash` checks that a ruler change preserves the waveform region. `target` projects reference measurements to the new coordinates. `single` runs a supplied local reader callback on the resulting images. Only the pixels and printed calibration enter the model. Report changes relative to each patient's baseline, including failures. These manipulations probe scale reading rather than new physiology.

## Design and sensitivity analysis

[Planning functions](../ecgathlon/planning.py) provide exact binomial interval widths, paired binary McNemar power as a function of discordance, and sufficient Hoeffding bounds. For C₄, [sample_size](../ecgathlon/c4/metrics.py) returns a normal approximation and a conservative bound in independent **pairs**. Specify the target gain, one-sided alpha and power in advance. An effect on binary joint agreement and an effect on C₄ require different calculations.

[Development analysis](../ecgathlon/c4/development.py) exposes the patient pseudovalues, permutation ranks and per-pair field credit. Use `Design.score` with aligned alternative reference matrices for algorithm-specific sensitivity. The optional `width` argument subtracts a reference-specific uncertainty half-width with a floor at zero. Angular centers and widths must follow the shortest arc. Varying the absolute tolerance multiplier or restricting the cohort changes the analysis and must be labeled.

## Prediction studies

The [prediction package](../ecgathlon/prediction) supports three separate image-only studies. Use `.[research]` for scoring and image preparation. A local transformer run additionally needs compatible PyTorch, Transformers and Accelerate installations and an authorized local checkpoint. No model weights are bundled.

| Task | Eligibility and visible information | Endpoint and evaluation |
| --- | --- | --- |
| Age and recorded sex | Image alone. Keep pilot, primary, external and overlap partitions separate. | Age MAE, bias, within 10 years and rank correlation. Recorded F versus M probability with AUROC, average precision and Brier score. |
| Next ECG on PTB-XL | Two baseline sinus ECGs matched by recorded sex, age within three years and repeat interval within a factor of two. | Probability that position A has an AF code at the first later-date ECG in days 1–365. Report decisions, ties, coverage, accuracy, exact binomial interval and Brier score. |
| Documented AF on MIMIC | Index sinus ECG with screened prior evidence and subsequent observation. | At least one qualifying automated AF report in days 1–365, with observation in days 366–730. Evaluate discrimination, Brier score and coverage separately. |

The endpoints reflect recorded findings under different follow-up processes. Detection depends on repeat testing. Avoid treating either as an adjudicated onset time. Recorded binary sex is a dataset attribute. Its evaluation offers no basis for inferring gender identity.

### Prepare and evaluate locally

- [pack](../ecgathlon/prediction/pack.py) accepts a sequence of tuples `(signal, age, recorded_sex, group)` or `(positive_signal, negative_signal)` with `paired=True`. Inputs must be independent across people. Pair positions and opaque tokens are randomized. Freeze the resulting package once per comparison.
- [next_pairs.select](../ecgathlon/prediction/next_pairs.py) accepts the PTB-XL metadata CSV and a set of excluded patient identifiers. It selects first visits and uses minimum-cost matching. The historical paired display used low-rate signals interpolated to 500 Hz for drawing. Record the actual source rate.
- [mimic](../ecgathlon/prediction/mimic.py) implements the follow-up rules and supervised tabular controls on locally prepared baseline and measurement tables. [render_af](../ecgathlon/prediction/render_af.py) requires local WFDB records and the optional `wfdb` dependency. Run all steps for restricted data within the authorized system, including inference. Never publish its files.

The following commands use one prepared local study. The dry run validates the bundle without loading a checkpoint.

```bash
python -m ecgathlon.prediction.run_local "$D/study/blind.zip" --dry-run
python -m ecgathlon.prediction.run_local "$D/study/blind.zip" --weights "$D/checkpoint" --out "$D/submission.jsonl"
python -m ecgathlon.prediction.score "$D/study/key.jsonl" "$D/submission.jsonl"
```

For paired AF use `ecgathlon.prediction.score_pair` instead. Use `--mode blank` as a no-signal control and `--mode reverse` on matched pairs to audit position preference. Keep original and sensitivity runs separate.

## Two development controls

The [offline control script](../scripts/negative_controls.py) runs from a checkout with the package installed. Use only separate, authorized development responses as donors. Remove any patient overlap through the custodian before drawing. Distinct aliases alone cannot ensure this.

```bash
python scripts/negative_controls.py random c4 donors.jsonl values.jsonl target-aliases.jsonl random-c4.jsonl --seed 20261229
python scripts/negative_controls.py random events dev-items.jsonl dev-answers.jsonl study-items.jsonl random-events.jsonl --seed 20261229
```

For C₄, the donor and target lists each contain one `case` key per person, and the donor predictions carry the four numeric `values`. Convert model returns with the frozen parser first. Use a declared complete donor set. For events, list `id` and `task` per person. Provide standard four-view submissions. Draw a donor of the same task uniformly with replacement, transferring all views together. This preserves within-person response structure and the empirical development distribution. It may yield a different case mix from evaluation. Report seeds and variation across prespecified draws. These are exploratory comparators, separate from the conditional swap test and official reader scores.

### Future recall experiment with random tags

```bash
python scripts/negative_controls.py tags 256 "$D/probe"
python scripts/negative_controls.py recall "$D/probe/private-key.jsonl" "$D/answers.jsonl"
```

Run this separate experiment only on artificial inputs, outside study sessions. Newly generated identifiers have independent uniform A, B, C or D codes. Preserve the original key privately. For an intentionally exposed positive control provide the alias-to-code examples from controlled-exposure.jsonl through a declared development procedure. Never present unseen labels or the key to the reader. For an unexposed control, withhold those examples. Use the same neutral template per alias from queries.jsonl in random order and independent contexts. Request a single character. Record one answer per alias as `alias` and `answer`. Preserve nonanswers as null. Count invalid responses as failures. The reference chance of a valid guess is ¼ under independent hidden labels.

The scorer reports recall, valid count and descriptive binomial limits by arm. Correlated guesses violate the simple binomial model. A positive result warrants an audit of context, access and training. A synthetic lookup control checks software behavior only. This experiment cannot identify which historical clinical examples were used in pretraining, and it does not test clinical skill. Do not add artificial labels to existing ECGs.
