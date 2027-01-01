# Vision tracks

Use three conditions for the same model and ECG. Keep the existing ten events,
scoring, task text and allowed metadata fixed. No condition gets the waveform
file, references, a prebuilt ECG reader, network access to outside resources
or an earlier case's state. The registered study is unchanged.

| Condition | CLI track | What the model can use |
| --- | --- | --- |
| Vision Only | direct | The ECG image alone with the standard task prompt |
| Vision + Calculator | calculator | The same input plus arithmetic on numbers supplied by the model |
| Vision + Coding | coding | The same input plus Python, NumPy, SciPy and OpenCV on the image pixels |

Use the [interpretation runner](interpretation.md#commands) with one output
directory per condition. Use positional or named format with a trusted
adapter. Named v2 stays HTTP-only. The runner records the track in run.json.
Legacy tools, supervised and control labels remain for reproducibility.
Keep optical assistance out of all three columns.

## Adapter contract

Use the same CLI track and reader argument in the trusted adapter.
For example, a calculator adapter can bind its own model callback as follows.

```python
from ecgathlon.vision_tracks import reader
from my_model import step

predict = reader("calculator", step, budget=4)
```

The example budget allows four tool calls and a final answer. Set the budget
before evaluation. A fresh step(request, history, track) conversation starts
for each image. Return one of the following pairs.

* ("answer", output) in the existing response format
* ("calculate", ["div", 60000, 800]) for scalar math. Available operations
  are add, sub, mul, div, sqrt and atan2 in radians.
* ("python", source) for the coding track only

The history contains (action, payload, result) tuples. An unauthorized call
or exhausted budget yields an empty response. Use the [Linux backend](../ecgathlon/sandbox.py)
for generated code. Keep the model callback and organizer separate.

```python
from ecgathlon.sandbox import sandbox
from ecgathlon.vision_tracks import reader
from my_model import step

predict = reader("coding", step, budget=4, sandbox=sandbox)
```

Each program starts fresh. Read the image with
`cv2.imread("/input/ecg.png")` and print a short UTF-8 answer. No files carry
over between calls. Code failures consume a call and return a generic error.
Missing isolation prerequisites must stop the worker. Never fall back to
running generated code on the host.

Compare paired runs with the same checkpoint, resolution, cases, output
format and total generation budget. Record tool calls, timeouts, token usage
and elapsed time. Keep missing answers in the denominator. Report each
condition separately. Neither tool condition has a Dev100 result yet.

## Linux worker verification

Tested on Linux x86-64 with CPython 3.12, bubblewrap 0.12, util-linux prlimit,
libseccomp.so.2 and unprivileged user namespaces. Use a dedicated disposable
worker with no credentials or private datasets. Use a clean virtual environment
with the project dependencies and a self-contained Python executable.
Other library layouts and restricted CI workers may be incompatible.

The launcher creates a new mount tree with read-only interpreter, standard
library, system runtime libraries, NumPy, SciPy, OpenCV and a two-file input
directory. It masks standard site-packages, clears the environment and drops
capabilities. It isolates PID, IPC, UTS and user namespaces. The network
namespace is shared. A default-deny seccomp policy excludes socket creation,
network calls, process creation and new namespaces. No network descriptors
are passed to the program. The worker shares the kernel with its host.
This development backend has no independent security certification.

Per call limits are 5 CPU seconds, 10 elapsed seconds, 1.5 GiB address space,
64 file descriptors, 64 KiB source, 16 MiB PNG and under 16 KiB per output
stream. Keep model tool logs private. The sandbox protects the program
boundary only. Treat adapters, dependencies and model providers as trusted.

Run from the checkout with project dependencies installed.

```bash
python -m ecgathlon.vision_smoke
ECGATHLON_LINUX_TESTS=1 python -m unittest discover -s tests
```

The first command generates five synthetic 12-lead pages with 500 pixels/s
and compares three deterministic test doubles on identical PNG bytes.
Direct and calculator share a peak-position simulation. Only the calculator
delegates division. Coding uses a fixed OpenCV and SciPy program in isolation.
The acceptance tolerance is 1 bpm. No model generates these programs.

| Target bpm | Vision Only | Vision + Calculator | Vision + Coding |
| ---: | ---: | ---: | ---: |
| 48 | 48 | 48 | 48 |
| 60 | 60 | 60 | 60 |
| 73 | 72.993 | 72.993 | 72.99 |
| 90 | 90.09 | 90.09 | 90.09 |
| 117 | 116.959 | 116.959 | 117.19 |

The second command enables isolation checks and separately sends four
synthetic items across four views per track through the ten-event scorer.
These integration fixtures deliberately abstain to check failure accounting.
They do not estimate diagnostic accuracy. The default portable suite skips
the Linux integration profile unless explicitly enabled.
