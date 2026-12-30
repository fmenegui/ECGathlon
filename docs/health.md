# Health AI reporting and scope

The intended users are researchers evaluating image readers offline. The reader returns measurements, without a clinical recommendation, on curated renderings of existing ECGs. No clinical workflow or unsupervised decision is under evaluation. Algorithmic agreement can help design a subsequent reader study. It does not establish that a measurement is correct in a patient or that a system reduces diagnostic errors.

The table maps reporting items to work products. It is a planning aid. Fill the official checklists with page numbers at manuscript freeze. An item that requires an actual observation remains open until that evidence exists.

## TRIPOD-LLM

Use the [original checklist](https://www.tripod-statement.org/wp-content/uploads/2025/01/TRIPOD-LLM-Checklist.pdf) and [reporting guideline](https://www.nature.com/articles/s41591-024-03425-5). The current design evaluates an existing model. Generative-language quality, adaptation and clinical outcomes require their own protocols.

| Items | Record for this study | Evidence still required in a report |
| --- | --- | --- |
| 1, 2 | Identify an offline multimodal model evaluation, source population, four ECG measures and reference type. | Title and structured abstract with estimates, uncertainty and scope. |
| 3a, 3b, 4 | [Study question](study.md), end users, real alternatives and [clinical limits](governance.md). | Cite earlier tools and explain how an error could affect care if a similar system were used. |
| 5a–5c | [Source provenance](data.md), selection, languages, date span, population and development history. | Report dates and shifts for each source. Record unknown model corpus boundaries and overlap. |
| 5d, 5e | Parsing, waveform checks, missing-field rules, layout, reference masks and unmatched cases. | Flow by reason and differences in missingness between patient groups. |
| 6a–6d | [Frozen settings](study.md), exact revision, input pixels, text, grammar and output transformation. | Add the model card, training cutoff if known, architecture, alignment details if available, server logs and actual tokens. No training in this protocol. |
| 6e | No diagnostic operating point in the four-field study. | For classification or prediction, justify threshold and probability construction separately. |
| 7a–7c | [Scores](c4.md), absolute tolerances, controls and dated execution. | Report coverage, repeated-generation variation if measured, task relevance and poor performance as well as success. |
| 7d, 7e, 8a–8c | [Adjudication](governance.md#human-reference-study) and origins of algorithmic references. | Qualifications, independence, proportion read twice, instructions, disagreements and resolution. Never attribute algorithm outputs to clinicians. |
| 9a, 9b | Version prompt, all selection data, examples, template and prior trials. | Describe selection history, including prompt changes after viewing development results. |
| 10, 11 | Summarization and tuning are outside this direct-reading experiment. | If either is introduced, change the design and document it. |
| 12 | Audit ledger, request count, response time, hardware and cost basis. | Include retries, actual expense and missing usage fields. Report amortization assumptions. |
| 13 | [Custody review](governance.md#before-collection). | Responsible institution's documented determination and applicable consent basis or waiver. Public access alone cannot supply these. |
| 14a–14f, 15 | Versioned protocol, code, source terms and access model. | Funding, funder role, author disclosures, registrations, research uses of AI, patient or public involvement or documented absence. |
| 16a–16d | Flow, source, dates, exposed sets, age, recorded sex, codes, support and both denominators. | Compare development with evaluation, quantify selection and missingness. State that follow-up does not apply to direct measurement. |
| 17, 18 | [Reporting checklist](reporting.md), amended analyses and unresolved cases. | Report observed outputs only. Updating is out of scope unless it actually occurs. |
| 19a–19g | Selected case mix, public-data contamination, reference errors, representativeness, unsafe uses, image quality and oversight. | Interpret actual failures, uncertainty, practical implications, external replication and the work still needed before use in care. |

## CLAIM 2024 and clinical scope

Apply [CLAIM 2024](https://doi.org/10.1148/ryai.240300) by analogy to rendered ECGs. They differ from scans or photographs. Report the acquisition of the source signal as well as image synthesis.

| Items | Evidence to locate or produce |
| --- | --- |
| 1–6 | Specify design, retrospective source data, timing of new responses, hypothesis, intended operator and outcome. |
| 7–13 | Record release, inclusion and exclusion flow, sampling, duplicate checks, de-identification, missing data, sampling frequency, lead order, duration, speed, calibration, rendering, actual resolution and compression. |
| 14–18 | Define each measurement and reference instrument, selection threshold, uncertainty, masking, rater instructions, adjudication and inter- and intra-reader variation when available. |
| 19–21 | Audit partition overlap by patient and waveform. Report sample-size rationale, dropped singletons and the effective number of pairs. |
| 22–27 | Record weights, versions, processor, hardware and selection. Identify information unavailable from the developer. Training, model initialization and ensembles are not performed in this arm. |
| 28–34 | Archive scoring code, comparisons, uncertainty, subgroups, interventions, limitations of feature interpretation, internal versus external testing and registration status. No patient intervention is planned. |
| 35–39 | Provide a flow diagram, distributions, failure counts and estimates with uncertainty. Diagnostic sensitivity and specificity require an independently defined clinical target. |
| 40–44 | Define limitations, risk of overinterpretation, access conditions, software and data version, sponsor involvement and protocol availability. |

## Choosing additional guidance

- [BetterBench](https://arxiv.org/abs/2411.12990) informs benchmark design, implementation, documentation and maintenance. Its 46 practices are tracked in the internal audit. Keep technical tests distinct from evidence about construct validity.
- [MI-CLEAR-LLM 2025](https://pubmed.ncbi.nlm.nih.gov/41199132/) informs interface disclosure. Distinguish a web chatbot with shared session and hidden system settings from API or local inference. Save model dates, prompts, examples, modality, first response policy and parsing failures. Record unavailable settings as unknown.
- [FUTURE-AI](https://doi.org/10.1136/bmj-2024-081554) guides fairness, universality, traceability, usability, robustness and explainability. Examine case mix, external testing, provenance, oversight, perturbations and counterexamples. Plausible generated explanations do not prove a mechanism.
- Use [STARD-AI](https://www.nature.com/articles/s41591-025-03953-8) for an actual diagnostic accuracy study, with an independent clinical reference, prespecified target condition, spectrum, thresholds, blinding, indeterminate results, participant flow, paired uncertainty and errors. The ten-event index and C₄ do not establish clinical accuracy.
- Use [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378) for a clinical prediction model. Prespecify time origin, leakage controls, censoring, follow-up, prevalence, calibration and decision consequences. Matched pairs alone cannot identify prevalence or calibration in the target population.
- Live clinical use, human factors evaluation or a trial would require a separate study with its own governance and reporting guidance, such as DECIDE-AI or SPIRIT-AI and CONSORT-AI. Software checks confer no approval for patient care.
