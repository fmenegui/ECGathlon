# Data contracts and custody

This is a source-only project. Obtain data through each original provider and follow its access and use terms. The repository makes no automatic download. Keep the entire working directory, including de-identified inputs, outside the Git checkout. Use separate environments for researchers who can see references and for readers who cannot.

## Measurement input

The organizer supplies UTF-8 JSON Lines with one row per eligible person. Choose an opaque random case token independent of diagnosis and source record number. Shuffle the roster independently of outcomes. Retain the original mapping only with the custodian.

| Field | Type | Rule |
| --- | --- | --- |
| `case` | string | Unique, 1–100 ASCII letters, digits, underscores or hyphens. The historical warmup name `infrastructure` is reserved. |
| `patient` | string | A local person token linked across visits, copies and splits. Never shown to readers. |
| `signal` | string | Relative path to a local NPZ containing the array `signal`. |
| `codes` | array of strings | Nonempty set of all eligible reference code names, without duplicates. No predicted labels. |
| `reference` | array of four numbers | Rate in bpm, QRS in ms, uncorrected QT in ms and frontal QRS axis in degrees. Preserve fractional values. |
| `site`, `layout` | two strings | Required together for disjoint matching. Use consistent labels across the study. |

The NPZ signal has shape `(12, 5000)`, in mV at 500 Hz. Lead order is I, II, III, aVR, aVL, aVF, V1 through V6. Check lead order and units at the source. The importer rejects nonfinite samples, absolute peaks over 6 mV and a peak-to-peak range below 0.05 mV in any lead.

`ecgathlon-c4 audit` accepts multiple rosters. It rejects repeated cases, patient tokens or exact float32 waveform copies. Reconcile patient tokens across datasets upstream. Audit near-duplicates, crops, exported PDFs, photographs and multiple encounters separately. Exact hashes cannot establish their independence.

`ecgathlon-c4 prepare` generates the following directories.

| Local path | Contents | Who may access it |
| --- | --- | --- |
| `blind/` | A manifest of opaque cases and PNG digests, four grayscale PNGs per case | Authorized reader |
| `private/reference.json` | An array of case, codes, reference and optional site and layout fields | Organizer |
| Original roster and signals | Person linkage, input sources and private reference information | Custodian |

Each full sheet is 2,240 × 3,264 pixels at 4 px/mm. Each simultaneous lead spans 10 seconds at 25 mm/s and 10 mm/mV. The four 1,120 × 1,632 panels are ordered top left, bottom left, top right, bottom right. The reader receives only pixels and task instructions. Freeze the manifest digest independently of the reader's copy.

A submission is one JSON object per line with a unique `case`. The local runner emits `vision`, `action` and `agent` response objects. Each reading has `text` and `stop` fields. To score a numeric control, submit `case` and `values`, an ordered list of four numbers or nulls. Include all cases, including complete abstentions. Reader scores and file hashes stay local.

## Interpretation input

The external dataset format keeps inputs and keys separate.

| Local file | Required structure |
| --- | --- |
| `dataset.json` | Object with nonempty `name`, `version` and `source`. |
| `items.jsonl` | One object per exam with `id`, `task` (ECG or COR), `age`, `sex` (F or M), `file` and optional `sha256`. |
| `gold.jsonl` | Organizer only. One object per exam with `id`, `tarefa` matching the task, and `alvo` containing eligible reference fields. |
| Local NPZ or PNG files | ECG accepts fixed grayscale PNGs or the 12-lead NPZ contract above. COR requires a calibrated 3 × 4 PNG with long lead II. |

For COR use one-hot `sem_iam`, `iam_sem_omi`, `omi` inside `alvo` and a private `bloco` on the row. Each complete trio must have exactly one of each outcome. Optional `alta`, `janela` and `consistente` fields support sensitivity analyses. Keep unsupported structured keys absent. Use `ecgathlon schema` for the canonical field names.

[The CSV converter](../examples/new_dataset.py) builds a partial rate/QRS panel. For a mixed dataset, first build the input and reference files locally, then run [the export command](interpretation.md#commands). Supply verified de-identified images. Rasterization cannot remove patient names or printed machine interpretations embedded in an existing image. Inspect headers, margins, short and long strips, paths and metadata before use.

Interpretation submissions use one row per exam and view with `id`, `vista` and `resposta`. An empty object expresses abstention. An explicit empty list expresses that no item on the list was selected. A missing case-view row invalidates the submission. Historical organizer folders require a trusted external release file via `ECGATHLON_FINGERPRINTS`. Never accept a participant's file as a trusted pin.

## Constructing references

- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) by Wagner and colleagues, [dataset DOI](https://doi.org/10.13026/kfzx-aw45), and [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/) by Strodthoff and colleagues, [dataset DOI](https://doi.org/10.13026/g6h6-7g88). Instantiate [PTB](../ecgathlon/referencia.py) with the two local dataset roots as Python paths. Its `label(ecg_id)` method returns structured fields and the paired source measurements. It uses the SCP and 12SL mappings, rhythm filters, physical constraints, algorithm agreement and shortest-arc angular midpoints. The four internal keys are `fc_bpm`, `qrs_ms`, `qt_ms`, `eixo_qrs`. Require all four and a nonempty `cinc` set for this development cohort. The two algorithms are imperfect, potentially correlated references.
- [The 2024 Challenge mapping](https://github.com/physionetchallenges/python-example-2024/blob/main/prepare_ptbxl_data.py) informs the 11-category interpretation vocabulary. The codes include NORM, Acute MI, Old MI, STTC, CD, HYP, PAC, PVC, AFIB/AFL, TACHY and BRADY. HYP denotes hypertrophy. A recorded acute pattern and the coronary discharge endpoint are distinct.
- [Chongqing, Du and colleagues](https://doi.org/10.1038/s41597-026-07278-0), [dataset](https://doi.org/10.6084/m9.figshare.29925314.v1). Match on age, recorded sex and time to angiography, with windows of 1–120 and 121–360 minutes. Match the two MI cases by MI subtype. Use the study's pre-intervention TIMI 0–1 definition of occlusion. Keep consistency checks for discordant segment information. The matched study cannot recover population prevalence or calibration.
- [LUDB](https://physionet.org/content/ludb/1.0.1/) by Kalyakulina and colleagues, [dataset DOI](https://doi.org/10.13026/eegm-h675). The supplementary external analysis uses expert wave boundaries. [ludb_targets](../ecgathlon/cohorts.py) aligns QRS annotations to lead II within 50 samples at 500 Hz and requires eight leads. It computes a median global duration and a rate from consecutive aligned beats.
- [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/) and [MIMIC-IV-ECG-Ext-ICD](https://physionet.org/content/mimic-iv-ecg-ext-icd-labels/1.0.1/) support a separate documented-AF extension. Only use these modules within an authorized environment. Keep all derived records, images and keys there.

## Record-level provenance

The main archive contains 2,175 ECGs. The custodian verified one source recording per input. The supplementary study of 29 AF pairs has separate inputs and sits outside this count. PTB-XL+ supplies measurements for PTB-XL.

| Waveform source | Inputs | Verification against the original release |
| --- | ---: | --- |
| PTB-XL 1.0.3 | 1,619 | Resolve `ecg_id` through `filename_hr`. Decode the 500 Hz record, check its fold and compare all 12 × 5,000 float32 values. |
| LUDB 1.0.1 | 196 | Read the numbered WFDB record using each lead’s gain and baseline. Compare all 12 × 5,000 float32 values. The QRS and rate evaluation uses the 195 records with eligible references. |
| Chongqing v1 | 360 | Resolve `ecg_row_record` in `CSV/train.csv`. Render the 3 × 4 sheet with continuous lead II and compare the PNG bytes. Check the AMI and OMI fields separately. |

For Chongqing the first export discarded the source row number. The custodian recovered the links by regenerating the 2,945 eligible sheets with the historical renderer. Each stored page had exactly one matching raster in that pool. Regenerating the 360 selected PNGs also reproduced every file byte for byte. Matching used the tracing. Demographics and labels were checked separately.

For each future intake, preserve the source release, record key, raw signal and header digests, transformation version, panel, opaque input ID and final input digest before removing the source fields from the reader export. Check for missing and ambiguous links and verify a complete round trip. Keep the mapping and all per-record digests private. The private index can be linked back to public source files. Readers receive only the designated blind inputs. Source linkage verifies file provenance. Clinical validity, patient independence and prior model exposure require separate checks.

## Separation and exposure

The archived PTB-XL fitting panel contains 387 records from folds 1–8. All 44 records in the structured `dev` panel are from fold 9. The interpretation panels `novo` and `teste` draw from folds 9–10. Use the frozen membership lists to separate panels. The distinct measurement panel Dev100 shares 49 ECGs with the historical 537-case panel. Keep this overlap visible in comparisons. [eligible_ptb](../ecgathlon/cohorts.py) retains one eligible exam by source index per person aged 18–89 with recorded sex after removing prior patients and known exposures. Supply the exclusion sets externally. Check linked material from ECG-QA, ECG-Reasoning-Benchmark, ECGInstruct and previous study panels. These checks cannot establish that a public ECG was absent from a model's pretraining.

Keep a local versioned ledger of inclusions, exclusions, software versions and provenance. The public code defines the procedures. Exactly reconstructing historical membership requires the original organizer files.
