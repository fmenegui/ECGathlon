# Controlled evaluation of a new vision model

This is an offline measurement study for researchers. Its target is the agreement of a reader with the reference for an individual ECG conditional on matching. It cannot establish diagnostic accuracy, benefit to patients, robustness to photos, or clinical readiness. Use the [health reporting map](health.md) and [release rules](governance.md) alongside this procedure.

## Rehearse with no model or server

Use Python 3.12 on Linux for the reference setup. Keep all run directories outside this checkout. The [synthetic tests](../tests/test_study.py) exercise failure handling, selective abstention, tampered inputs, an inert reader, the optical control and adjudication. No patient data or model download is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt ".[research]"
python -m pip check
python -m unittest discover -s tests
ecgathlon-study template
```

Use separate environments for source-specific image recreation if the original encoder requires a different Pillow version. Preserve binary digests, platform, drivers and actual dependency resolution. The study contract includes a digest of the Python source tree. Use identical code and software versions on both sides.

## 1. Custodian prepares the panel

Use the [roster contract](data.md#measurement-input) with a common, stable token per person, layout B, preselected reference codes and four measurements. Never pair by a model's answers. Optional keys are `device`, `age_band`, `recorded_sex` and `source_vectors` (two complete four-field vectors in documented order). Supply each optional attribute for the entire roster, using an explicit unknown category for missing demographics. With incomplete alternative references, document exclusions and handle the prespecified complete subset separately. Maintain the input flow and all exclusion reasons privately.

Use a restrictive directory and umask. Here, D is a private root. Supply additional exclusion files as repeated flags. This example has one harmonized file containing the other eligible and excluded records in the same format for case, patient and signal.

```bash
umask 077
python -m ecgathlon.c4.duplicates "$D/roster.jsonl" "$D/excluded.jsonl" --out "$D/duplicate-review.json"
ecgathlon-study build "$D/roster.jsonl" --exclude "$D/excluded.jsonl" --out "$D/panel"
ecgathlon-study freeze "$D/panel" --dry --out "$D/dry.json" > "$D/dry.anchor"
```

Resolve every duplicate flag before registration. Exact float32 duplicates, patient repeats and duplicate rendered images stop preparation. The additional screen averages five samples per block, centers and normalizes each lead and flags mean zero-lag correlation ≥0.995 with a small floating-point allowance. This heuristic is for triage. It misses shifted windows, crops and some re-exports. Review source history and prior public evaluation lists. A negative screen cannot establish absence of pretraining exposure.

The private key stores the pair list and a separately permuted presentation order. A fixed PCG64 generator with seed 20261229 shuffles sorted case IDs within sorted site, display and code strata. Pair adjacent IDs once. Shuffled presentation uses seed 20261230. The reader sees sequential aliases, four grayscale PNGs and image hashes. An optional separate build with `--no-wave` draws the fixed page without trace ink. These pages must be byte-identical. This is a negative control for unintended cues. It cannot prove that a model did not memorize a public tracing. Never mix negative controls into primary scoring.

## 2. Isolate the reader

On the reader machine, D contains only the transferred blind folder, plan and separately checked plan digest. The dry example uses the same relative paths as the organizer. It returns four simulated omissions. No model or network call is made. Use a new directory on every attempt.

```bash
ecgathlon-study run "$D/panel/blind" --plan "$D/dry.json" --anchor "$(cat "$D/dry.anchor")" --out "$D/dry-run" > "$D/dry.seal"
```

For a real evaluation, first review the [human decisions](governance.md). Create a private configuration with `ecgathlon-study template`. Provide actual values, one immutable model commit, the exact served alias, a unique run ID, effective processor settings, chat template, defaults, hardware, cost basis and training limitations. Use "unknown" when model training information is unavailable. Fill file commitments with SHA-256 of local weights, projector, engine, template, approved protocol, environment record, governance record and synthetic server test output. The canonical template and prompts belong with the protocol. A file digest does not attest to what a remote process loaded. Independently verify startup logs, overrides and served model before the first study request.

- **Exploratory** requires a reviewed configuration and leaves registration empty.
- **Registered** requires the receipt digest. Archive actual approval and time separately. Only assert `assumptions_supported` with a documented review of between-pair independence and conditional exchangeability, providing its digest. These declarations cannot be authenticated by the software.
- **Direct study** uses one fresh message, four original PNG tiles, the two [fixed text blocks and grammar](../ecgathlon/c4/reader.py), temperature 0, seed 20261229 and up to 58 generated tokens. Set one slot, target 16,384 context tokens and at most 2,560 image tokens per tile. Verify effective image processing, no truncation, disabled history and no retrieval or tools in a separate synthetic test. The client sets cache_prompt to false. Server-side isolation still requires operator checks.

Use `--config "$D/config.json"` instead of `--dry` in the freeze command. Freeze and independently archive the plan and its digest before inference. Retain this evidence and the approved design with the custodian. Send a copy of the plan containing only nonidentifying settings and commitments. Start the reviewed local server separately. Use a fresh plan and output names.

```bash
ecgathlon-study run "$D/panel/blind" --plan "$D/study.json" --anchor "$(cat "$D/study.anchor")" \
  --port 8800 --weights "$WEIGHTS" --projector "$PROJECTOR" --engine "$SERVER" --template "$TEMPLATE" \
  --out "$D/study-run" > "$D/study.seal"
```

Only connection loss, timeout, interrupted transfers or gateway status 502, 503 or 504 before a usable completion can trigger one repeat. A second transport failure contributes four omissions. Other HTTP errors terminate the run. Preserve incomplete logs and request a documented decision. A malformed, truncated, empty or refused model return is final. Never select the best of multiple generations. The raw log, token use when available, duration and completion digest remain private.

## 3. Score only after the return is sealed

Return the output directory and verify the completion digest through an independent record before opening reference data. On the organizer machine, for the dry example run the following command.

```bash
ecgathlon-study score "$D/panel" "$D/dry-run" --plan "$D/dry.json" --anchor "$(cat "$D/dry.anchor")" \
  --seal "$(cat "$D/dry.seal")" --out "$D/dry-report.json"
```

The dry expectation is neutral C₄ of 0.5, zero operational credit, zero M₄ and no inferential output. For real runs use the corresponding study paths. The optical comparison is computed locally after collection, outside the direct reader. Inspect failures by category. Review the [estimands](c4.md), report both absolute and matched denominators, and predefine any additional analysis separately.

- **Primary estimate** is the mean of eight field credits per pair, averaged over disjoint pairs. A missing field receives half credit. Operational credit for it is zero. Report the ceiling with tied references, each component and `C3_no_rate`.
- **Precision** uses a 95% bounded-mean interval under between-pair independence. The secondary upper-tail swap test requires independent exchangeability of whole reference vectors within pairs. A mean of 0.5 alone is insufficient. The conditional test uses the neutral score only. More than 5% persistent transport losses, an unreviewed assumption, a rehearsal, an exploratory run or the no-wave arm suppress inferential outputs from this workflow. The low-level research scorer remains available for methods testing.
- **Absolute results** retain unpaired cases. Count complete responses and M₄ over all eligible individuals. Report signed and median absolute errors among valid fields, using the shortest angular difference in [−180,180). Missing fields fail tolerance checks.
- **Descriptive comparisons** use the same participants for optical and visual readings. Differences resample 10,000 whole pairs jointly with seed 20261231 when inference is enabled. Include the M₄ discordance table. This procedure does not test equivalence or rank models. A confirmatory family of comparisons needs a separate power analysis and a prespecified multiplicity procedure, such as Holm.
- **Sensitivity** covers NORM-only versus other pairs, omitting each site from the original pairs, rematching with device if available, and separate source vectors if supplied. Review age and recorded sex with group counts. These are selected internal strata. Do not infer fairness from lack of significance.

All output files are restricted. Aggregation alone does not make them safe to release. Review rare cells, complementary disclosure and institution labels before releasing any table.
