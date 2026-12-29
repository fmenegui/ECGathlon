"""Mean absolute QRS error in milliseconds. Show the denominator and coverage."""


def compute(records):
    cases = [r for r in records if "qrs_ms" in r["reference"]]
    errors = [
        abs(r["prediction"]["qrs_ms"] - r["reference"]["qrs_ms"])
        for r in cases
        if "qrs_ms" in r["prediction"]
    ]
    return dict(
        eligible=len(cases),
        answered=len(errors),
        mae_ms=sum(errors) / len(errors) if errors else None,
    )
