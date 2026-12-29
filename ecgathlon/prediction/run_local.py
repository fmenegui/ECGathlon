"""Offline VLM adapter. Only the given PIL images and fixed prompt enter the model."""

import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

from PIL import Image

from .score import validate

os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
)


def no_duplicates(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate keys")
    return dict(pairs)


def parse(s, fields):
    try:
        a = json.loads(s.strip(), object_pairs_hook=no_duplicates)
        if type(a) != dict:
            raise ValueError("Expected object")
        return validate(a, fields), True
    except (TypeError, ValueError, OverflowError):
        return {k: None for k in fields}, False


def load(path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not path.is_dir():
        raise ValueError("Local weights directory required")
    opts = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(path), **opts)
    model = AutoModelForImageTextToText.from_pretrained(
        str(path), device_map="auto", torch_dtype="auto", **opts
    ).eval()

    def infer(imgs, prompt):
        msg = [
            {
                "role": "user",
                "content": [{"type": "image", "image": im} for im in imgs]
                + [{"type": "text", "text": prompt}],
            }
        ]
        inputs = processor.apply_chat_template(
            msg,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        prefix = 0 if model.config.is_encoder_decoder else inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=64, do_sample=False, num_beams=1
            )
        return processor.batch_decode(out[:, prefix:], skip_special_tokens=True)[0]

    return infer, dict(
        transformers=transformers.__version__,
        torch=torch.__version__,
        model_type=model.config.model_type,
    )


def check_item(item, expected):
    if set(item) != set(["id", "images", "prompt"]) or item["prompt"] != expected:
        raise ValueError("Unsafe item or different prompts")
    if len(item["images"]) not in (1, 2, 4):
        raise ValueError("Unexpected layout")


def run(blind, output=None, weights=None, mode="trace", test_fn=None):
    if mode not in ("trace", "blank", "reverse"):
        raise ValueError("Condition")
    dry = output is None
    status = {"mode": mode, "dry_run": dry, "n": 0, "malformed": 0}
    infer = test_fn
    if not dry and infer is None:
        if weights is None:
            raise ValueError("Supply --weights and --out, or --dry-run")
        if output.exists():
            raise FileExistsError(output)
        infer, info = load(weights)
        status.update(info)
    with zipfile.ZipFile(blind) as z:
        raw = z.read("items.jsonl")
        items = [json.loads(l) for l in raw.splitlines()]
        status["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        prompt = items[0]["prompt"]
        fields = (
            ["p_A"]
            if '"p_A"' in prompt
            else ["p_af365"]
            if '"p_af365"' in prompt
            else ["age", "p_f"]
        )
        seen = set()
        f = output.open("x") if not dry else None
        try:
            for item in items:
                check_item(item, prompt)
                if item["id"] in seen:
                    raise ValueError("Duplicate ID")
                seen.add(item["id"])
                imgs = []
                for fn in item["images"]:
                    with Image.open(io.BytesIO(z.read(fn))) as im:
                        if (
                            im.info
                            or im.mode != "L"
                            or im.size not in {(980, 1428), (1144, 592)}
                        ):
                            raise ValueError("Unexpected metadata, mode or dimensions")
                        imgs.append(
                            im.convert("RGB")
                            if mode != "blank"
                            else Image.new("RGB", im.size, "white")
                        )
                if mode == "reverse":
                    if fields != ["p_A"] or len(imgs) != 2:
                        raise ValueError("Reverse applies only to the paired task")
                    imgs = imgs[::-1]
                if not dry:
                    v, ok = parse(infer(imgs, prompt), fields)
                    if mode == "reverse" and v["p_A"] is not None:
                        v["p_A"] = 1 - v["p_A"]
                    status["malformed"] += int(not ok)
                    f.write(
                        json.dumps(dict(id=item["id"], **v), allow_nan=False) + "\n"
                    )
                    f.flush()
                status["n"] += 1
        finally:
            if f:
                f.close()
    if not dry:
        output.with_suffix(output.suffix + ".meta.json").write_text(
            json.dumps(status, indent=2)
        )
    return status


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("blind", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--mode", choices=["trace", "blank", "reverse"], default="trace")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run and (a.weights or a.out):
        ap.error("dry run does not generate predictions")
    if not a.dry_run and (not a.weights or not a.out):
        ap.error("weights and out required")
    print(json.dumps(run(a.blind, a.out, a.weights, a.mode), indent=2))
