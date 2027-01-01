# F2 · Development calibration, before any provider calls

This local experiment supersedes F1 for calibration only. It does not change
the registered study. Exclude these ten people from any subsequent main study.
Record patient disjointness separately before confirmation. No original arm.
Use the first ten Dev100 records, four within-record variants and both formats.
Each request contains four lossless grayscale panels in lead order. Use the
same central 2.5 seconds across leads and variants in the enlarged condition.
Both have 1120 by 1632 pixels per panel. Full uses 4 px/mm and ten seconds.
Zoom uses 16 px/mm, 400 px/s and 160 px/mV. They differ in time coverage,
layout and spatial resolution. Do not attribute a change to resolution alone.
Run a free central-window control on the full image to assess loss of context.
Log clipping. Count missing measurements in all ten denominators.

## Decision rule written before optical evaluation

For each format report two primary means separately. Divide signed circular
axis change by 60 degrees and signed QRS change by 32 ms. A missing contrast
contributes zero to the all-case mean. Report complete-pair mean and coverage
alongside it. Do not cap overshoot. Report individual fractions within [0.5,1.5]
and mirrored [-1.5,-0.5], any negative fraction and joint forward success.
These are engineering targets, not clinical annotations or a test of diagnosis.

A format qualifies for further study if both domains have at least 9/10
measurable contrasts, both all-case means are within [0.5,1.5], and each
domain has at least 6/10 forward hits and more forward than mirrored hits.
Require the optical check and then both preselected model snapshots to qualify
on that format. If both qualify, retain full for longer context. If only one
qualifies, select it. If neither qualifies, revisit calibration. A clipping
audit is mandatory before freezing. Do not select from optical results alone.
No rankings, significance claims or power guarantee from these ten.

## Future provider runs

Two different providers, one latest generally available image-capable flagship
per provider supporting a pinned revision, fixed minimal reasoning and 512 total
completion tokens including reasoning. Preselect providers and log exact model
IDs, dates, image preprocessing, usage and price guarantees before any run.
Use independent requests, no tools, no retries, one fixed prompt, fixed shuffled
order. 80 requests per model. Proposed combined cap USD 15, no funds authorized.
Provider-specific verification and billing controls remain prerequisites.

### Rendering amendment after the first optical run

Zoom at 10 mm/mV clipped at least one sample in 76 of 480 lead strips.
Despite ten joint hits it is ineligible. Before rerunning, set zoom to a
fixed 5 mm/mV across all pages, 16 px/mm in both directions, baseline 280 px
within each strip. The horizontal timing contrast remains unchanged. The
printed gain is explicit. Require zero clipped strips in the calibration set
before any provider run. This is an engineering change on seen development
data. Full and zoom now differ in gain as well as duration and density.

## Reproduction

From the checkout, use the pinned study environment. Run
`python -m ecgathlon.c4.resolution /path/to/Dev100/blind/panel.xz`.
The local check accepts only the development archive by digest. No API calls
are implemented here. The initial decision rule was written before the first optical check.
This is local provenance only, without independent registration.

For later adapters use resolution.plan(path) on the organizer side. Send only
the four PNGs and PROMPT to a fresh session, never the private index, arm
or filename. Use score_offline with 80 ordered dictionaries containing
qrs_ms and axis_deg. Use an empty dictionary for a missing, truncated or
invalid answer. An interrupted run must be reconciled before scoring.
Use decide(check_result, [model_a, model_b]) only after verifying identities
and run integrity. Do not reuse the five-arm F1 transport for F2.

Synthetic tests inspect the timing displacement independently of the
optical reader. The 6.4 px prediction is nominal for a fiducial on the
full-displacement plateau. Actual edge displacement and provider-side
resampling can differ. Mean response is sensitive to outliers. Report the
raw distribution privately, with direction counts and coverage alongside it.
