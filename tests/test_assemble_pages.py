"""Regression tests for the Pages size budget."""
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import assemble_pages as p


class PagesTests(unittest.TestCase):
    def test_oversized_preview_does_not_leave_partial_directory(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "123456")
            z.writestr("downloads/old.zip", "unused")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "preview"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download):
                with self.assertRaises(p.SiteSizeLimit):
                    p.extract({"id": 1}, dest, 5, preview=True)
                self.assertFalse(dest.exists())
                self.assertEqual(p.extract({"id": 1}, dest, 6, preview=True), 6)
                self.assertEqual((dest / "index.html").read_text(), "123456")
                self.assertFalse((dest / "downloads").exists())

    def test_newest_preview_first_and_main_survives_overflow(self):
        def pr(n):
            return {"number": n, "updated_at": str(n), "head": {
                "sha": str(n), "ref": str(n), "repo": {"full_name": "owner/repo"}}}
        def artifact(branch, name, event, sha=None):
            if name == "site-main" and event != "push":
                return None
            return {"id": 0 if name == "site-main" else int(branch)}, {"created_at": "1", "html_url": "https://example.com/run"}
        seen = []
        def extract(artifact, dest, remaining, preview=False):
            seen.append(artifact["id"])
            if artifact["id"] == 1:
                raise p.SiteSizeLimit()
            return 10
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p, "pages", return_value=[pr(1), pr(2)]), patch.object(p, "artifact_for", side_effect=artifact), patch.object(p, "extract", side_effect=extract):
            import json
            manifest = Path(tmp) / "manifest.json"
            p.assemble(Path(tmp), manifest)
            result = json.loads(manifest.read_text())
            self.assertEqual(seen, [0, 2, 1])
            self.assertFalse(result[0].get("omitted", False))
            self.assertTrue(result[1]["omitted"])
