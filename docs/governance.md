# Study governance and clinical review

## Before collection

1. Name accountable roles for data custody, statistics, inference, independent review and release. Document source terms and access restrictions, site authority, research determination, consent basis, storage, retention and incident response. The custodian must have authority to use each source. Keep record maps and linkage hashes restricted.
2. Inventory previous exposure. Include other releases, overlapping diagnoses, exams from the same person, development code, observed control predictions, training sources, repeated sessions and known examples. Unknown model training data stay unknown. Report the transition from an exploratory joint score to field concordance and any subsequent revisions.
3. Approve a question, cohort, clinical relevance rationale, reference, comparator, model and computational budget. Set the primary estimand, family of contrasts, meaningful effect, precision target and exclusions before inference. A fixed sample must be described as such. Simulate power using realistic ties, strata, missingness and clustering for a future comparison. Do not extend a study in response to a p-value.
4. Review source independence, matching and reference quality. Center and device may create shared errors despite distinct participants. Document the assumptions behind each interval or test and withhold unsupported inference. Never turn a descriptive subgroup contrast into an unplanned primary claim.
5. Rehearse with synthetic inputs. Archive configuration, dependency resolution, parser, roster, matching, code, evidence of isolation and independent digests. Separate the immutable scientific protocol from the later receipt. Use external controls on file access and trusted time. Local digests alone do not verify registration, human approval or model identity.
6. For a prospective registration, submit an approved plan before collecting new study predictions. Preserve a dated receipt. Disclose what was known. Earlier exploratory analyses remain exploratory. Verify anonymity of paper, files, metadata and reviewer link independently. Never include real images, keys, personal data or identifying repository links in the blinded materials.
7. Log amendments with UTC time, earlier and new rule, signatory role, reason, information already seen, impact on inference and link to the original. Quarantine any incorrect checkpoint, leakage, wrong cohort or hidden change. Account for every started run.

## Human reference study

This is a separate research protocol for trained, authorized ECG readers. It is an unexecuted design until readers and an adjudication record exist. Define the target, sampling rule and acceptable error for the intended use with clinicians before starting. Include a representative panel and report any abnormal-enriched panel separately.

Use the same waveform, temporal extent, display, calibration, zoom policy and permitted metadata for comparable reader arms. Before work begins, agree on ventricular rate over the observation window, QRS onset and offset across leads, QT endpoint rule including ambiguous T/U endings, lead selection, beat selection, irregular rhythms, pacing and frontal QRS axis conventions. Train on separate practice cases. Do not allow reference access during independent reading.

- Two qualified readers work independently. Record credentials, experience, role, session length, instructions, display and tool access. Randomize order per reader, preserve aliases, avoid shared answers and record time and uncertainty. Use independent reference assessors for human comparator scores. A reader cannot define the reference for their own performance.
- Use one JSON line per assigned alias. The fields are `case`, a unique pseudonymous `reader`, `values` in bpm, ms, ms and degrees, and `reason`. Use a JSON null per missing value. Set reason to null when complete, otherwise use `unreadable`, `uncertain` or `not_measurable`. Never include a name or clinical narrative.
- Run the example below privately. The queue flags any missing value or difference above the four engineering tolerances. These thresholds triage discrepancies. They require clinical ratification for any medical use. The third reader sees only assigned cases, with no prior measurement or explanation. Keep initial assessments intact.
- The helper checks completeness, compares distinct reader tokens and summarizes initial absolute differences, including circular axis errors. It cannot verify actual independence. Inspect any systematic bias, agreement limits and repeatability using prespecified patient-level uncertainty. Independently resolve the final reference, include unresolved counts and retain dissent. A completed third form does not itself establish consensus. The tool never overwrites the algorithmic reference or computes a clinician ranking.

```bash
python -m ecgathlon.c4.adjudication manifest.json first.jsonl second.jsonl initial
python -m ecgathlon.c4.adjudication manifest.json first.jsonl second.jsonl reviewed --third third.jsonl
```

## External testing

Select a different source institution or independently sampled setting with eligible four-field references, harmonized acquisition and secure cross-site duplicate review. A held-out split from the original source is internal. Freeze the patient roster and dates with an independent custodian. Account for cases without partners. If no four-field reference exists, explicitly narrow the endpoint. Never impute missing reference fields from model answers. A two-field external check cannot substantiate a four-field generalization claim.

Evaluate the same fixed model, image layout, parser and coverage rules without local adaptation. Review absolute error, clinically relevant failure patterns and measurement tolerances with independent clinicians. Report devices, recording quality, exclusions and group support. With few centers or sparse cells, show sensitivity and limits instead of unsupported inference. Report patient age and recorded sex as documented, without inferring gender identity. Preserve unknowns. Check selection differences in missingness, representation and coverage. Use device and site sensitivity as checks on acquisition shortcuts.

## Release and contest rules

This repository contains source only. No public held-out leaderboard is active. Never place answers, real data, individual digests or linkage information in issues, pull requests or CI. Suppress rare and complementary cells in each proposed public table. A working threshold is ten people per cell, subject to stricter requirements and a contextual disclosure review. Decline release if other tables permit reconstruction. Do not post identifiable error examples.

For any future official evaluation, use an organizer-run blind scorer, inspect code and isolate untrusted submissions. Track the submitter, revision, actual processor, training exposures, prompt budget, allowed tools and inference budget. Compare identical conditions. Separate model-only, assisted, updated, historical and stress panels. Freeze one final submission per declared configuration and evaluation window. Record failed attempts. No per-case feedback on a held-out set. Publish aggregate results with intervals, abstentions, costs and limitations. Monitor saturation, contamination and excessive querying. Retire compromised panels and version replacements separately.

Use [GitHub issues](https://github.com/fmenegui/ECGathlon/issues) for reproducible synthetic reports. Direct routine questions to the repository maintainer. With suspected data exposure, halt distribution and use a private institutional incident channel. Acknowledge substantiated corrections with dated notices, preserve the affected version, mark withdrawn comparisons and rerun only under documented rules. Before a public release, confirm software licensing, citation metadata, external replication and source permissions. Do not infer a software license from dataset terms.
