"""Development adapter for paired vision runs. Never execute model code here."""

import math
import operator

OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
       "div": operator.truediv, "sqrt": math.sqrt, "atan2": math.atan2}


def calculate(op, *numbers):
    """Finite scalar math only. atan2 returns radians."""
    if op not in OPS or len(numbers) != (1 if op == "sqrt" else 2):
        raise ValueError("Invalid operation or arity")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in numbers):
        raise ValueError("Expected finite scalars")
    value = OPS[op](*map(float, numbers))
    if not math.isfinite(value):
        raise ValueError("Nonfinite result")
    return value


def reader(track, step, *, budget, sandbox=None):
    """step(request, history, track) returns ('answer', output) or a tool call."""
    if track not in ("direct", "calculator", "coding"):
        raise ValueError("Unknown vision track")
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid tool budget")
    if track == "coding" and not callable(sandbox):
        raise ValueError("Provide a separate isolated execution backend")

    def predict(request):
        history = []
        for index in range(budget + 1):
            action, payload = step(request, tuple(history), track)
            if action == "answer":
                return payload
            if index == budget:
                return {}
            try:
                if track == "calculator" and action == "calculate" and isinstance(payload, (list, tuple)):
                    result = calculate(*payload)
                elif track == "coding" and action == "python" and isinstance(payload, str):
                    result = sandbox(request.png, payload)
                else:
                    return {}
            except (TypeError, ValueError, ArithmeticError, TimeoutError) as exc:
                result = "Tool error: " + str(exc)[:280]
            history.append((action, payload, result))
        return {}

    return predict
