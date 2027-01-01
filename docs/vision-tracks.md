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
or exhausted budget yields an empty response. Coding requires an external
sandbox(png_bytes, source) callback. Supply a disposable isolated environment
with a fixed Python image, no credentials, no network or host mounts and
bounded CPU, memory, time and output. Never run generated code in the scorer.
The adapter dispatches calls. It cannot enforce isolation inside a provider
or verify the behavior of a custom backend.

Compare paired runs with the same checkpoint, resolution, cases, output
format and total generation budget. Record tool calls, timeouts, token usage
and elapsed time. Keep missing answers in the denominator. Report each
condition separately. Neither tool condition has a Dev100 result yet.
