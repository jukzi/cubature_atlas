"""Regression tests for the Pages size budget."""
import io
import os
import re
import shutil
import subprocess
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

    def test_preview_entries_preserve_both_viewers(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "de").mkdir()
            (dest / "index.html").write_text("English viewer")
            (dest / "de" / "index.html").write_text("German viewer")
            size = p.write_preview_entries(dest)
            self.assertEqual(size, 2 * len(p.PREVIEW_ENTRY.encode("utf8")))
            self.assertEqual((dest / "preview.html").read_text(), "English viewer")
            self.assertEqual((dest / "de" / "preview.html").read_text(), "German viewer")
            self.assertEqual((dest / "index.html").read_text(), p.PREVIEW_ENTRY)
            self.assertEqual((dest / "de" / "index.html").read_text(), p.PREVIEW_ENTRY)

    def test_cached_entry_fetches_fresh_viewer_and_carries_state(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        script = re.search(r"<script>(.*?)</script>", p.PREVIEW_ENTRY, re.S).group(1)
        harness = """
const assert = require('node:assert/strict');
const run = new Function('location', 'Date', process.argv[1]);
for (const language of ['', 'de/']) {
    const root = 'https://owner.github.io/repo/pr-preview/pr-42/' + language;
    for (const now of [100, 200]) {
        run({
            href: root + '?tab=rule&_preview=50#axes',
            search: '?tab=rule&_preview=50',
            hash: '#axes',
            replace(url) {
                assert.equal(url, root + 'preview.html?tab=rule&_preview=' + now + '#axes');
            },
        }, {now: () => now});
    }
}
"""
        result = subprocess.run([node, "-e", harness, script], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_extract_keeps_rule_images_only(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "ok")
            z.writestr("rule-images/manifest.json", '{"rules": []}')
            z.writestr("rule-images/CA-T2-03-4-PI-MPC_light.png", "PNG")
            z.writestr("rule-images/evil.js", "alert(1)")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "preview"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download):
                p.extract({"id": 1}, dest, 10000, preview=True)
                self.assertTrue((dest / "rule-images" / "manifest.json").is_file())
                self.assertTrue((dest / "rule-images" / "CA-T2-03-4-PI-MPC_light.png").is_file())
                self.assertFalse((dest / "rule-images" / "evil.js").exists())

    def test_load_rule_images_manifest_validates_entries(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            pr_dir = Path(tmp)
            img_dir = pr_dir / "rule-images"
            img_dir.mkdir()
            (img_dir / "CA-T2-03-4-PI-MPC_light.png").write_bytes(b"PNG")
            (img_dir / "CA-T2-03-4-PI-MPC_dark.png").write_bytes(b"PNG")
            (img_dir / "manifest.json").write_text(json.dumps({
                "total": 3,
                "omitted": 1,
                "rules": [
                    {
                        "id": "CA-T2-03-4-PI-MPC",
                        "domain": "triangle",
                        "degree": 3,
                        "points": 4,
                        "quality": "PI",
                        "light": "CA-T2-03-4-PI-MPC_light.png",
                        "dark": "CA-T2-03-4-PI-MPC_dark.png",
                    },
                    {
                        "id": "<script>",
                        "domain": "triangle",
                        "degree": 3,
                        "points": 4,
                        "quality": "PI",
                        "light": "CA-T2-03-4-PI-MPC_light.png",
                        "dark": "CA-T2-03-4-PI-MPC_dark.png",
                    },
                    {
                        "id": "CA-T2-04-6-PI-MPC",
                        "domain": "triangle",
                        "degree": 4,
                        "points": 6,
                        "quality": "PI",
                        "light": "missing_light.png",
                        "dark": "missing_dark.png",
                    },
                ],
            }), encoding="utf8")
            loaded = p.load_rule_images_manifest(pr_dir)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded["rules"]), 1)
            self.assertEqual(loaded["rules"][0]["id"], "CA-T2-03-4-PI-MPC")
            self.assertEqual(loaded["omitted"], 1)

    def test_comment_posts_replaces_and_deletes_rule_images(self):
        import json
        rule_entry = {
            "id": "CA-T2-03-4-PI-MPC",
            "domain": "triangle",
            "degree": 3,
            "points": 4,
            "quality": "PI",
            "light": "CA-T2-03-4-PI-MPC_light.png",
            "dark": "CA-T2-03-4-PI-MPC_dark.png",
        }
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "previews.json"
            # 1. Initial PR with a new rule -> POST both live preview and rule images comments.
            manifest.write_text(json.dumps([{
                "number": 42,
                "sha": "aaaaaaa111111111111111111111111111111111",
                "run": "https://example.com/run/1",
                "rule_images": {"rules": [rule_entry], "omitted": 0},
            }]), encoding="utf8")
            calls = []
            def fake_api(endpoint, *args):
                calls.append((endpoint, args))
                if endpoint == "repos/owner/repo/pulls/42":
                    return {"state": "open", "head": {"sha": "aaaaaaa111111111111111111111111111111111"}}
                return {}
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAGE_URL": "https://example.github.io/atlas/"}), \
                    patch.object(p, "api", side_effect=fake_api), \
                    patch.object(p, "pages", return_value=[]):
                p.comment(manifest)
            posts = [c for c in calls if "-X" in c[1] and "POST" in c[1]]
            self.assertEqual(len(posts), 2)
            stable_preview = "https://example.github.io/atlas/pr-preview/pr-42/"
            self.assertIn("[Live preview](" + stable_preview + ")", posts[0][1][-1])
            img_post_body = posts[1][1][-1]
            self.assertIn("[Live preview](" + stable_preview + ")", img_post_body)
            self.assertIn(p.RULE_IMAGES_MARKER, img_post_body)
            self.assertIn("CA-T2-03-4-PI-MPC_light.png?v=aaaaaaa11111", img_post_body)
            self.assertIn("CA-T2-03-4-PI-MPC_dark.png?v=aaaaaaa11111", img_post_body)

            # 2. Updated PR -> PATCH existing rule images comment with new SHA cache-buster.
            manifest.write_text(json.dumps([{
                "number": 42,
                "sha": "bbbbbbb222222222222222222222222222222222",
                "run": "https://example.com/run/2",
                "rule_images": {"rules": [rule_entry], "omitted": 0},
            }]), encoding="utf8")
            calls.clear()
            existing = [
                {"id": 10, "user": {"login": "github-actions[bot]"}, "body": p.MARKER + "\nold"},
                {"id": 11, "user": {"login": "github-actions[bot]"}, "body": p.RULE_IMAGES_MARKER + "\nold"},
            ]
            def fake_api_update(endpoint, *args):
                calls.append((endpoint, args))
                if endpoint == "repos/owner/repo/pulls/42":
                    return {"state": "open", "head": {"sha": "bbbbbbb222222222222222222222222222222222"}}
                return {}
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAGE_URL": "https://example.github.io/atlas/"}), \
                    patch.object(p, "api", side_effect=fake_api_update), \
                    patch.object(p, "pages", return_value=existing):
                p.comment(manifest)
            patches = [c for c in calls if "-X" in c[1] and "PATCH" in c[1]]
            self.assertEqual(len(patches), 2)
            self.assertEqual(patches[1][0], "repos/owner/repo/issues/comments/11")
            for _, args in patches:
                self.assertIn("[Live preview](https://example.github.io/atlas/pr-preview/pr-42/)", args[-1])
            self.assertIn("?v=bbbbbbb22222", patches[1][1][-1])

            # 3. PR updated with no remaining proposed rules -> DELETE rule images comment.
            manifest.write_text(json.dumps([{
                "number": 42,
                "sha": "ccccccc333333333333333333333333333333333",
                "run": "https://example.com/run/3",
            }]), encoding="utf8")
            calls.clear()
            def fake_api_delete(endpoint, *args):
                calls.append((endpoint, args))
                if endpoint == "repos/owner/repo/pulls/42":
                    return {"state": "open", "head": {"sha": "ccccccc333333333333333333333333333333333"}}
                return None
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAGE_URL": "https://example.github.io/atlas/"}), \
                    patch.object(p, "api", side_effect=fake_api_delete), \
                    patch.object(p, "pages", return_value=existing):
                p.comment(manifest)
            deletes = [c for c in calls if "-X" in c[1] and "DELETE" in c[1]]
            self.assertEqual(deletes, [("repos/owner/repo/issues/comments/11", ("-X", "DELETE"))])

