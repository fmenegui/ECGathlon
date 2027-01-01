"""Repository checks use only artificial files and local paths."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_relative_markdown_links(self):
        docs = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *ROOT.glob("docs/**/*.md")]
        for doc in docs:
            for link in re.findall(r"\]\(([^)\s]+)\)", doc.read_text(encoding="utf-8")):
                url = urlsplit(link)
                if url.scheme or url.netloc or not url.path:
                    continue
                target = (doc.parent / unquote(url.path)).resolve()
                with self.subTest(document=doc.name, link=link):
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists())


@unittest.skipUnless(shutil.which("git"), "Requires Git")
class SourceBoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.git("init", "-q")
        (self.repo / "docs").mkdir()

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, env=self.env, check=True, capture_output=True)

    def check(self):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_source.py")],
            cwd=self.repo, env=self.env, capture_output=True, text=True
        )

    def test_staged_blob_is_checked_even_if_working_copy_changed(self):
        path = self.repo / "docs" / "guide.md"
        path.write_text("hf_" + "a" * 32, encoding="utf-8")
        self.git("add", "-f", "docs/guide.md")
        path.write_text("HF_HUB_DISABLE_TELEMETRY", encoding="utf-8")
        self.assertIn("docs/guide.md", self.check().stderr)
        self.git("add", "docs/guide.md")
        self.assertEqual(self.check().returncode, 0)

    def test_private_paths_even_if_force_added(self):
        names = ["Private", "RESERVA", "secrets", ".cache", "Raw"]
        for name in names:
            folder = self.repo / "docs" / name
            folder.mkdir()
            (folder / "guide.md").write_text("example", encoding="utf-8")
        self.git("add", "-f", "docs")
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        for name in names:
            self.assertIn(f"docs/{name}/guide.md", result.stderr)
