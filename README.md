# ECGathlon

[![Synthetic verification](https://github.com/fmenegui/ECGathlon/actions/workflows/ci.yml/badge.svg)](https://github.com/fmenegui/ECGathlon/actions/workflows/ci.yml)

**Can a model read the measurements of this ECG, even when another tracing carries the same diagnostic labels?**

ECGathlon evaluates ECG image readers with deterministic scoring. It separates patient-specific measurement, structured interpretation and prediction. A model can prefer the correct tracing while missing an absolute tolerance. It can also reproduce a common diagnosis while ignoring the waveform. The benchmark measures those behaviors separately.

[Guia em português](docs/pt-BR.md) · [Measurement protocol](docs/c4.md) · [Ten events](docs/interpretation.md) · [Data contracts](docs/data.md) · [Study extensions](docs/extensions.md)

## Evaluating a new multimodal model

For a strict rehearsal of the ten interpretation events, see [Named v2](docs/named-v2.md). It adds versioned prompts, whole-response validation and a per-task format audit.

Use the [controlled study guide](docs/study.md) for independent direct-vision requests, a software and data commitment, a negative control, explicit handling of failures and separate organizer scoring. Start with a dry rehearsal. The [health reporting map](docs/health.md) identifies which evidence needs clinical input. The [governance and adjudication guide](docs/governance.md) covers reference readings, external testing and release.

The current use case is offline research on ECG measurements. No clinical adoption, completed expert assessment, public held-out leaderboard or prospective registration is implied. C₄, absolute four-field accuracy and the ten-event index answer different questions.

## Start without ECG data

Use Python 3.10 or newer. From a source checkout, install into a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research]"
ecgathlon-c4 demo
ecgathlon demo --out ../ecgathlon-smoke
python -m unittest discover -s tests
```

Both demos run offline after installation. They generate temporary pulse trains and drawings, with arbitrary targets for testing the code. The first exercises the optical reader and C₄ evaluator. The second runs 16 requests through a constant reader and writes a local HTML scorecard, JSON and CSV. Neither demo measures clinical performance.

## Choose a protocol

| Research question | Inputs visible to the reader | Outcome | Entry point |
| --- | --- | --- | --- |
| Do estimates belong to this tracing? | Four fixed panels, calibration and prompt | C₄, operational C₄, M₄, coverage and field errors | [Measurement](docs/c4.md) · `ecgathlon-c4` |
| Which steps of interpretation survive degradation? | ECG page, age, recorded sex and prompt | Ten-event index, individual tasks and paired differences | [Interpretation 1.1](docs/interpretation.md) · `ecgathlon` |
| Can the image predict other recorded attributes or outcomes? | Tracing alone, or a matched pair in the next-ECG arm | Age error, discrimination, calibration metrics or pair choice | [Prediction](docs/extensions.md) · `ecgathlon.prediction` |

### How to interpret C₄

The scorer compares a reader's estimate with the reference for its own ECG and a reference from the same diagnostic stratum. A closer match earns 1, a tie earns ½ and a worse match earns 0. Rate, QRS, QT and QRS axis each have equal weight.

| Reader behavior | C₄ | Operational C₄ | Field coverage |
| --- | ---: | ---: | ---: |
| Abstain on every field | 0.500 | 0.000 | 0% |
| Give identical valid values to all patients | 0.500 | 0.500 | 100% |
| Get rate exactly right and abstain on the rest, assuming distinct paired rates | 0.625 | 0.250 | 25% |
| Reproduce all four references, assuming no tied targets | 1.000 | 1.000 | 100% |

These are mathematical controls. **M₄** counts cases where all four measurements fall within tolerance. Equal reference values can put the attainable C₄ ceiling below 1. Always report the oracle, coverage and errors alongside the headline value.

## Project status

- The ten-event interpretation protocol is version 1.1. Its SDK and report generator are available here.
- C₄ is a development protocol. Dev100 uses all eligible within-stratum comparisons. A separate design implements prospective disjoint matching. Its implementation does not constitute preregistration or independent validation.
- The diagnostic and prediction studies have separate eligibility criteria, inputs and denominators. Keep their scores separate.
- This repository contains source code, tests and documentation. It excludes datasets, images, record lists, private keys, weights, submissions and study results. [Source attribution and local preparation](docs/data.md) describe what organizers must supply.

## Reproduce or extend

| Goal | Where to start |
| --- | --- |
| Run local vision and tool-assisted readers | [Blind evaluation](docs/c4.md#run-a-local-reader) |
| Add a dataset or model adapter | [Dataset format](docs/data.md) and [examples](examples) |
| Recompute scores from frozen answers | [Interpretation commands](docs/interpretation.md#commands) and [C₄ scoring](docs/c4.md#score-frozen-answers) |
| Test layout shortcuts, time calibration or statistical power | [Controls and extensions](docs/extensions.md) |
| Prepare a comparable result | [Reporting checklist](docs/reporting.md) |
| Propose a change | [Contributing](CONTRIBUTING.md) |

For reproducibility, cite the [software](CITATION.cff), exact commit and source datasets. See [contribution and support](CONTRIBUTING.md).

Research use only. The references include algorithmic measurements and recorded labels. ECGathlon has no clinical decision-making role. No hosted inference, cloud account or GPU rental is required to test the toolkit.
