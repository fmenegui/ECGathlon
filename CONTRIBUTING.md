# Contributing to ECGathlon

Use a small synthetic regression test for each scoring, parser or rendering change. State which protocol it affects. Preserve the previous behavior under its original version when a change alters the estimand, input contract, scoring denominator, task weights or expected answers.

## Local checks

```bash
python -m pip install -e ".[research]"
python -m unittest discover -s tests
ecgathlon-c4 demo
git diff --cached --check
python scripts/check_source.py
```

Run the source check after staging the intended files. It checks the Git index. Review the diff manually as well. This check recognizes selected paths and text patterns. It cannot certify de-identification or inspect earlier commits. Use a clean virtual environment for packaging checks.

## Data boundary

Keep the main branch limited to source, tests, configuration and documentation. The website and the public commitments have separate branches. Do not merge those branches into main. Keep ECGs, references, manifests, cohort membership, identifiers, hashes of real records, credentials, checkpoints, caches, model responses, score files and screenshots outside the checkout. Report suspected disclosures privately to the maintainer. Do not paste private examples in issues or pull requests.

Use local inference for restricted material. Never evaluate untrusted adapters or plugins on the system holding a reference key. A blind folder limits the information exposed to the reader. Run untrusted code in a separate environment with filesystem and network isolation.

## Review and support

Explain the research question and compare current and proposed behavior on a synthetic example. Include instructions to rerun the test and specify any new dependency. Keep exploratory variants separate from the named scoring protocols.

The repository maintainer coordinates code changes through [issues](https://github.com/fmenegui/ECGathlon/issues) and pull requests. Use artificial fixtures only. For private material follow the [incident and review procedure](docs/governance.md). The read-only CI job uses synthetic data on pushes to main and on pull requests. It does not require any clinical archives or access tokens. A new workflow needs explicit review of its permissions, trigger and dependencies.
