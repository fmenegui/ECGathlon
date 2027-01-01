# ECGathlon

**Experimental branch.** [Paired Accuracy, proofs and comparison](docs/paired-accuracy.md).

**Previous candidate.** [Paired Skill 2.0 draft and synthetic tests](docs/skill-v2.md). The proposed score can exceed the oracle. This branch does not rank models.

[![Synthetic verification](https://github.com/fmenegui/ECGathlon/actions/workflows/ci.yml/badge.svg)](https://github.com/fmenegui/ECGathlon/actions/workflows/ci.yml)

[Ten-event leaderboard](https://fmenegui.com/ECGathlon/#leaderboard) · [ECG examples](https://fmenegui.com/ECGathlon/#examples) · [Documentation](docs/README.md) · [Português](docs/pt-BR.md)

ECGathlon evaluates how models read 12-lead ECG images. The ten events cover timing, voltage, rhythm, electrical axis, R-wave progression, P and QRS morphology, ST and T waves, diagnostic codes, myocardial infarction and coronary occlusion.

## Vision tracks (development)

| Track | Allowed resources | CLI |
| --- | --- | --- |
| Vision Only | ECG image | `--track direct` |
| Vision + Calculator | ECG image and scalar math | `--track calculator` |
| Vision + Coding | ECG image, Python, NumPy, SciPy and OpenCV | `--track coding` |

[Track rules and adapter interface](docs/vision-tracks.md). These are three ways to take the same ten events. Historical optical assistance is separate.

## Which results should I use?

| Question | Evaluation | How to read it |
| --- | --- | --- |
| How does each model perform on each event? | [Interpretation 1.1](docs/interpretation.md) · 537 ECGs | Each event contributes 10% of the index. Scores are points out of 100. Compare readers within the same track. |
| Do the measurements distinguish patients with the same diagnostic codes? | [Dev100](https://fmenegui.com/ECGathlon/#dev100) · 100 ECGs | Compare concordance, coverage and complete matches. Inspect the effect of optical assistance separately. |
| How do I test a new reader? | [Interpretation pilot](docs/named-v2.md) or [controlled measurement study](docs/study.md) | Choose the task first. Preserve the exact prompt, input budget and software revision. |

Both published evaluations are exploratory. They share 49 ECGs and use different endpoints. The [confirmatory plan commitments](https://github.com/fmenegui/ECGathlon/blob/registry/ecg-sap-v2-20261231/ECG_SAP_v2.sha256) contain hashes of the plan, pair manifest and prompts. No confirmatory results appear here.

## Try the toolkit offline

The demos generate synthetic drawings and targets. They require no patient data, GPU or API credentials. From a checkout with Python 3.10 or later, run the following commands in a Unix shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research]"
ecgathlon-c4 demo
ecgathlon demo --out ../ecgathlon-smoke
python -m unittest discover -s tests
```

Open `../ecgathlon-smoke/scorecard.html` to inspect the synthetic report. For the pinned Linux and Python 3.12 study setup, use the [study guide](docs/study.md).

## Repository guide

- [Documentation](docs/README.md) maps protocols, evaluation tools and reporting requirements.
- [Source](ecgathlon), [examples](examples), [scripts](scripts) and [tests](tests) live on `main`. Keep study files outside the checkout. See the [data contracts](docs/data.md).
- [Website](https://github.com/fmenegui/ECGathlon/tree/gh-pages) contains the interactive results and three credited PTB-XL training examples.

## Citation and contributions

Cite the [software](CITATION.cff), the exact revision you ran, the evaluation protocol and each dataset separately. See [how to contribute](CONTRIBUTING.md).

For research use only. Algorithmic measurements and recorded labels have limitations. These results do not establish clinical readiness.
