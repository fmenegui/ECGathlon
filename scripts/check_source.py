"""Check the entire staged tree before sharing. Also review the actual diff manually."""

import re
import subprocess
import sys

ALLOWED = re.compile(
    r"(?:\.gitignore|\.github/workflows/ci\.yml|requirements-study\.txt|CITATION\.cff|README\.md|CONTRIBUTING\.md|pyproject\.toml|docs/[\w./-]+\.md|(?:tests|examples|scripts|ecgathlon)/[\w./-]+\.py)"
)
BLOCKED = {
    "data",
    "dados",
    "datasets",
    "keys",
    "images",
    "inputs",
    "labels",
    "outputs",
    "scratch",
    "checkpoints",
    "private",
    "organizer",
    "manifests",
    "predictions",
    "results",
    "artifacts",
    "output",
    "runs",
    "signals",
    "weights",
    "secrets",
    "credentials",
    "reserve",
    "reserva",
    "references",
    "raw",
    "venv",
    "build",
    "dist",
    "__pycache__",
}
SUSPICIOUS = re.compile(
    r"(?i)(?:[a-f0-9]{64}|[A-Za-z0-9+/]{160}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-proj-)[\w-]{15,}|hf_[A-Za-z0-9]{20,}|/(?:mnt/data|workspace/scratch)/)"
)


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    problems = []
    paths = git("ls-files", "--stage", "-z").decode().split("\0")[:-1]
    if not paths:
        sys.exit("No staged source tree found.")
    for entry in paths:
        attrs, filename = entry.split("\t", 1)
        mode, oid, stage = attrs.split()
        parts = filename.casefold().split("/")
        if (
            mode != "100644"
            or stage != "0"
            or not ALLOWED.fullmatch(filename)
            or BLOCKED.intersection(parts)
            or any(part.startswith(".") for part in parts[1:])
            or parts[-1] in {"credentials.py", "secrets.py", "keys.py", "tokens.py"}
        ):
            problems.append(filename)
            continue
        blob = git("cat-file", "blob", oid)
        try:
            text = blob.decode()
        except UnicodeDecodeError:
            problems.append(filename)
            continue
        if b"\0" in blob or len(blob) > 100_000 or SUSPICIOUS.search(text):
            problems.append(filename)
    if problems:
        sys.exit("Review unexpected files or content in " + ", ".join(problems))
    print(f"Checked {len(paths)} source files in the Git index.")


if __name__ == "__main__":
    main()
