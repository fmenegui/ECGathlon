"""Replace only generate(). One model can be initialized in module scope."""


def generate(*, png_bytes, text, max_tokens):
    # A local API client or your own model goes here.
    raise NotImplementedError("Connect your model's generate function")


def predict(request):
    return generate(
        png_bytes=request.png, text=request.prompt, max_tokens=request.max_tokens
    )
