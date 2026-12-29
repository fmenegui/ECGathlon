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

Run the source check after staging the intended files. It checks the Git index. Review the diff manually as well. Use a clean virtual environment for packaging checks.

## Data boundary

Only publish source, tests and documentation. Keep ECGs, references, manifests, cohort membership, identifiers, hashes of real records, credentials, checkpoints, caches, model responses, score files and screenshots outside the checkout. Report suspected disclosures privately to the maintainer. Do not paste private examples in issues or pull requests.

Use local inference for restricted material. Never evaluate untrusted adapters or plugins on the system holding a reference key. A blind folder limits the information exposed to the reader. Run untrusted code in a separate environment with filesystem and network isolation.

## Review

Explain the research question and compare current and proposed behavior on a synthetic example. Include instructions to rerun the test and specify any new dependency. Keep exploratory variants separate from the named scoring protocols.
