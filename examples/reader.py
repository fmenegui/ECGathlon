"""Minimal adapter. Replace the body with your own model once the example works."""


def predict(request):
    # request.png holds the bytes, request.prompt already includes age and sex.
    # Return raw text in the supplied format, or a dictionary in physical units.
    if request.task == "COR":
        return {"sem_iam": 0.50, "iam_sem_omi": 0.25, "omi": 0.25}
    return {"fc_bpm": 72, "qrs_ms": 90, "ritmo": "SINUSAL", "cinc": ["NORM"]}
