"""Regression tests for the Pages size budget."""
import io
from contextlib import redirect_stdout
import os
from pathlib import Path
import sys
import tempfile
import time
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

    def test_images_only_extraction_keeps_just_rule_images(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "x" * 100)
            z.writestr("rule-images/manifest.json", "{}")
            z.writestr("rule-images/a.png", "png")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "preview"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download):
                self.assertEqual(p.extract({"id": 1}, dest, 10, preview="images"), 5)
                self.assertFalse((dest / "index.html").exists())
                self.assertTrue((dest / "rule-images" / "a.png").exists())

    def test_newest_preview_first_and_main_survives_overflow(self):
        def pr(n):
            return {"number": n, "updated_at": str(n), "head": {
                "sha": str(n), "ref": str(n), "repo": {"full_name": "owner/repo"}}}
        def artifact(branch, name, event, sha=None):
            if name == "site-main" and event != "push":
                return None
            return {"id": 0 if name == "site-main" else int(branch)}, {"created_at": "1", "html_url": "https://example.com/run"}
        seen = []
        def download(*args, stdout, **kwargs):
            n = int(args[0][-1].split("/")[-2])
            seen.append(n)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("index.html", "x" * (100 if n == 1 else 10))
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p, "LIMIT", 100), patch.object(p, "pages", return_value=[pr(1), pr(2)]), patch.object(p, "artifact_for", side_effect=artifact), patch.object(p.subprocess, "run", side_effect=download):
            import json
            manifest = Path(tmp) / "manifest.json"
            # This warning is deliberately induced, not an actual deploy warning.
            output = io.StringIO()
            with redirect_stdout(output):
                p.assemble(Path(tmp), manifest)
            self.assertIn("::warning::PR 1 preview omitted: insufficient Pages space", output.getvalue())
            result = json.loads(manifest.read_text())
            self.assertEqual(seen, [0, 2, 1])  # legacy oversized zip is downloaded only once
            self.assertFalse(result[0].get("omitted", False))
            self.assertTrue(result[1]["omitted"])

    def test_preview_metadata_counts_only_conservative_selected_bytes(self):
        files = {
            "index.html": b"view", "de/index.html": b"de",
            "fonts/font.woff2": b"font", "rule-images/manifest.json": b"{}",
            "rule-images/rule.png": b"PNG", "data/pts-cube.json.gz": b"gzip",
            "data/atlas-meta.json.gz": b"meta-gz",
            "data/newton-cotes.json.gz": b"nc-gz",
            "data/construction-examples.json.gz": b"ideas-gz",
            "social-preview.png": b"social",
            "assets/atlas.css": b"css", "assets/atlas.js": b"js",
            "assets/unrelated.js": b"unselected",
            "data/pts-cube.json": b"old data", "data/pts-square.json": b"legacy",
            ".nojekyll": b"hidden", "downloads/atlas.zip": b"unselected",
            "rule-images/script.js": b"unselected", "rules/unneeded.html": b"unselected",
        }
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            site.mkdir()
            for filename, contents in files.items():
                target = site / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
            try:
                (site / "fonts" / "link.woff2").symlink_to(site / "downloads" / "atlas.zip")
            except (OSError, NotImplementedError):
                pass  # Some Windows accounts cannot create symlinks.
            name = p.preview_artifact_name(site)
            artifact = {"name": name, "id": 1}
            expected = sum(map(len, list(files.values())[:12]))
            self.assertEqual(p.preview_size_hint(artifact), expected)

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                for filename, contents in files.items():
                    if not filename.startswith("."):
                        archive.writestr(filename, contents)
            def download(*_args, stdout, **_kwargs):
                stdout.write(buf.getvalue())
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
                    patch.object(p.subprocess, "run", side_effect=download):
                exact = p.extract(artifact, Path(tmp) / "output", 10000, preview=True)
            self.assertEqual(exact, expected + len(files["data/pts-square.json"]))
            self.assertEqual((Path(tmp) / "output" / "social-preview.png").read_bytes(), b"social")
            self.assertEqual((Path(tmp) / "output/assets/atlas.css").read_bytes(), b"css")
            self.assertEqual((Path(tmp) / "output/assets/atlas.js").read_bytes(), b"js")
            self.assertFalse((Path(tmp) / "output/assets/unrelated.js").exists())

    def test_preview_artifact_selection_is_compatible_with_legacy_and_bad_hints(self):
        self.assertTrue(p.artifact_matches("site-preview", "site-preview"))
        self.assertTrue(p.artifact_matches("site-preview-v1-minbytes-99", "site-preview"))
        self.assertEqual(p.preview_size_hint({"name": "site-preview-v1-minbytes-99"}), 99)
        for name in ("site-preview", "site-preview-v2-minbytes-99",
                     "site-preview-v1-minbytes-bad", "site-preview-v1-minbytes--1",
                     "site-preview-v1-minbytes-" + "9"*21):
            self.assertTrue(p.artifact_matches(name, "site-preview"))
            self.assertIsNone(p.preview_size_hint({"name": name}))
        self.assertFalse(p.artifact_matches("site-main", "site-preview"))
        self.assertFalse(p.artifact_matches("site-preview-example", "site-preview"))
        self.assertFalse(p.artifact_matches("site-preview-v1-minbytes-99", "site-main"))

    def test_oversized_hint_skips_download_but_later_smaller_preview_fits(self):
        import json
        def pr(n):
            return {"number": n, "updated_at": str(n), "head": {
                "sha": str(n), "ref": str(n), "repo": {"full_name": "owner/repo"}}}
        names = {3: "site-preview-v1-minbytes-71", 2: "site-preview", 1: "site-preview-v1-minbytes-20"}
        def artifact(branch, name, event, sha=None):
            if name == "site-main" and event != "push":
                return None
            if name == "site-main":
                return {"id": 0, "name": name}, {"created_at": "1", "html_url": "https://example.com/run"}
            return {"id": int(branch), "name": names[int(branch)]}, {"html_url": "https://example.com/run"}
        seen = []
        def download(*args, stdout, **kwargs):
            n = int(args[0][-1].split("/")[-2])
            seen.append(n)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("index.html", "x" * {0: 30, 2: 50, 3: 71, 1: 20}[n])
                if n in (1, 3):
                    z.writestr("rule-images/a.png", "x")
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
                patch.object(p, "LIMIT", 100), patch.object(p, "pages", return_value=[pr(1), pr(2), pr(3)]), \
                patch.object(p, "artifact_for", side_effect=artifact), patch.object(p.subprocess, "run", side_effect=download):
            manifest = Path(tmp) / "manifest.json"
            p.assemble(Path(tmp), manifest)
            result = json.loads(manifest.read_text())
        # Skipped sites still get their small rule images.
        self.assertEqual(seen, [0, 3, 2, 1])
        self.assertEqual([x.get("size_limited", False) for x in result], [True, False, True])
        self.assertFalse(any(x.get("omitted", False) for x in result))

    def test_no_images_hint_only_for_absent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / "index.html").write_text("123456")
            name = p.preview_artifact_name(site)
            self.assertEqual(name, "site-preview-v2-minbytes-6-noimages")
            self.assertEqual(p.preview_size_hint({"name": name}), 6)
            self.assertTrue(p.artifact_matches(name, "site-preview"))
            (site / "rule-images").mkdir()
            self.assertEqual(p.preview_artifact_name(site), "site-preview-v1-minbytes-6")
            (site / "rule-images" / "a.png").write_text("png")
            self.assertEqual(p.preview_artifact_name(site), "site-preview-v1-minbytes-9")

    def test_oversized_image_free_preview_never_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.subprocess, "run") as download:
            dest = Path(tmp) / "preview"
            self.assertEqual(p.extract_preview(
                {"name": "site-preview-v2-minbytes-100-noimages", "id": 1}, dest, 99), (0, True))
            download.assert_not_called()
            self.assertFalse(dest.exists())

    def test_image_free_hint_still_validates_fitting_archive(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "ok")
            z.writestr("../bad.txt", "bad")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download) as mock:
            dest = Path(tmp) / "preview"
            with self.assertRaises(ValueError):
                p.extract_preview({"name": "site-preview-v2-minbytes-0-noimages", "id": 1}, dest, 10)
            self.assertEqual(mock.call_count, 1)
            self.assertFalse(dest.exists())

    def test_legacy_oversized_preview_reuses_zip_and_preserves_images(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "x" * 100)
            z.writestr("rule-images/a.png", "png")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download) as mock:
            dest = Path(tmp) / "preview"
            self.assertEqual(p.extract_preview({"name": "site-preview", "id": 1}, dest, 3), (3, True))
            self.assertEqual(mock.call_count, 1)
            self.assertEqual((dest / "rule-images/a.png").read_text(), "png")
            self.assertFalse((dest / "index.html").exists())

    def test_fallback_still_rejects_unsafe_unselected_path(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("index.html", "x" * 100)
            z.writestr("rule-images/a.png", "png")
            z.writestr("../bad.txt", "bad")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download) as mock:
            dest = Path(tmp) / "preview"
            with self.assertRaises(ValueError):
                p.extract_preview({"name": "site-preview", "id": 1}, dest, 3)
            self.assertEqual(mock.call_count, 1)
            self.assertFalse(dest.exists())

    def test_low_hint_does_not_override_real_archive_validation(self):
        for name, remaining, error in (("index.html", 1, p.SiteSizeLimit),
                                       ("../bad", 10, ValueError)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    z.writestr(name, "long")
                def download(*_args, stdout, **_kwargs):
                    stdout.write(buf.getvalue())
                artifact = {"id": 1, "name": "site-preview-v1-minbytes-0"}
                dest = Path(tmp) / "preview"
                with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download):
                    with self.assertRaises(error):
                        p.extract(artifact, dest, remaining, preview=True)
                self.assertFalse(dest.exists())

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

    def test_preview_prefers_gzip_and_accepts_legacy_json(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("data/pts-cube.json", "old")
            z.writestr("data/pts-cube.json.gz", "compressed")
            z.writestr("data/pts-square.json", "legacy")
        def download(*args, stdout, **kwargs):
            stdout.write(buf.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "preview"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), patch.object(p.subprocess, "run", side_effect=download):
                self.assertEqual(p.extract({"id": 1}, dest, 10000, preview=True), 16)
                self.assertEqual((dest / "data/pts-cube.json.gz").read_text(), "compressed")
                self.assertFalse((dest / "data/pts-cube.json").exists())
                self.assertEqual((dest / "data/pts-square.json").read_text(), "legacy")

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

    def test_single_preview_comment_with_optional_images(self):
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
            # 1. Initial PR with a new rule -> POST one combined comment.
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
            self.assertEqual(len(posts), 1)
            versioned_preview = "https://example.github.io/atlas/pr-preview/pr-42/?v=aaaaaaa11111"
            img_post_body = posts[0][1][-1]
            self.assertEqual(img_post_body.count("[Live preview](" + versioned_preview + ")"), 1)
            self.assertEqual(img_post_body.count("[Build]("), 1)
            self.assertIn(p.MARKER, img_post_body)
            self.assertNotIn(p.RULE_IMAGES_MARKER, img_post_body)
            self.assertIn("CA-T2-03-4-PI-MPC_light.png?v=aaaaaaa11111", img_post_body)
            self.assertIn("CA-T2-03-4-PI-MPC_dark.png?v=aaaaaaa11111", img_post_body)

            # 2. Migrate a PR with two old comments in place.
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
            self.assertEqual(len(patches), 1)
            self.assertEqual(patches[0][0], "repos/owner/repo/issues/comments/10")
            updated = patches[0][1][-1].removeprefix("body=")
            self.assertIn("[Live preview](https://example.github.io/atlas/pr-preview/pr-42/?v=bbbbbbb22222)", updated)
            self.assertIn("_dark.png?v=bbbbbbb22222", updated)
            self.assertEqual([c for c in calls if "DELETE" in c[1]],
                             [("repos/owner/repo/issues/comments/11", ("-X", "DELETE"))])
            existing = [dict(existing[0], body=updated)]
            calls.clear()
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo", "PAGE_URL": "https://example.github.io/atlas/"}), \
                    patch.object(p, "api", side_effect=fake_api_update), \
                    patch.object(p, "pages", return_value=existing):
                p.comment(manifest)
            self.assertFalse(any("-X" in args for _, args in calls))

            # 3. Remove images from the same comment when the PR no longer adds rules.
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
            writes = [c for c in calls if "-X" in c[1]]
            self.assertEqual(len(writes), 1)
            self.assertEqual(writes[0][0], "repos/owner/repo/issues/comments/10")
            self.assertIn("PATCH", writes[0][1])
            self.assertIn("[Live preview]", writes[0][1][-1])
            self.assertNotIn("<picture>", writes[0][1][-1])

    def test_images_only_comment_has_no_live_preview_link(self):
        import json
        rule = {"id": "CA-T2-03-4-PI-MPC", "domain": "triangle", "degree": 3, "points": 4, "quality": "PI",
                "light": "a_light.png", "dark": "a_dark.png"}
        sha = "c" * 40
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "previews.json"
            manifest.write_text(json.dumps([{"number": 7, "sha": sha, "run": "https://example.com/r",
                                             "images_only": True,
                                             "rule_images": {"rules": [rule], "omitted": 0}}]), encoding="utf8")
            calls = []
            def fake_api(endpoint, *args):
                calls.append((endpoint, args))
                return {"state": "open", "head": {"sha": sha}} if endpoint.endswith("/pulls/7") else {}
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "o/r", "PAGE_URL": "https://x.github.io/a/"}), \
                    patch.object(p, "api", side_effect=fake_api), patch.object(p, "pages", return_value=[]):
                p.comment(manifest)
            body = [c for c in calls if "POST" in c[1]][0][1][-1]
            self.assertNotIn("Live preview", body)
            self.assertIn("a_light.png", body)

    def test_artifact_for_falls_back_to_success_filter_after_cancelled_burst(self):
        cancelled = [
            {"id": i, "conclusion": "cancelled", "head_repository": {"full_name": "owner/repo"}}
            for i in range(100)
        ]
        green_run = {"id": 999, "conclusion": "success", "head_repository": {"full_name": "owner/repo"}}
        calls = []

        def fake_api(endpoint, *args):
            calls.append((endpoint, args))
            if endpoint.endswith("/runs"):
                if "status=success" in args:
                    return {"workflow_runs": [green_run]}
                return {"workflow_runs": cancelled}
            if endpoint.endswith("/runs/999/artifacts"):
                return {"artifacts": [{"id": 77, "name": "site-main", "expired": False}]}
            raise AssertionError("unexpected call: " + endpoint)

        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
                patch.object(p, "api", side_effect=fake_api):
            found = p.artifact_for("main", "site-main", "push")

        self.assertIsNotNone(found)
        self.assertEqual(found[0]["id"], 77)
        self.assertEqual(found[1]["id"], 999)
        run_calls = [args for ep, args in calls if ep.endswith("/runs")]
        self.assertEqual(len(run_calls), 2)
        self.assertNotIn("status=success", run_calls[0])
        self.assertIn("status=success", run_calls[1])


class PreviewPointReuseTests(unittest.TestCase):
    """Reuse only byte-identical internal point chunks; never trust a name or hint."""

    def make_files(self, folder):
        import gzip
        import json
        self.version = "1234567890abcdef"
        self.same = "data/pts-cube-low.json.gz"
        self.changed = "data/pts-square-low.json.gz"
        self.same_payload = gzip.compress(json.dumps({
            "version": self.version, "points": {"x": [[1, 2, 3]]}, "embedded": {"x": []}
        }, separators=(",", ":")).encode(), mtime=0)
        # Both are genuine gzip payloads with the same filename, version and
        # byte count, but different contents; a size/version hint is not proof.
        def pack(value):
            return gzip.compress(json.dumps({
                "version": self.version, "points": {"s": [[value, 2, 3]]}
            }, separators=(",", ":")).encode(), mtime=0)
        self.old = pack(4)
        self.new = pack(5)
        self.assertEqual(len(self.old), len(self.new))
        for name, content in ((self.same, self.same_payload), (self.changed, self.old)):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        files = {self.same: self.same_payload, self.changed: self.new,
                 "data/atlas-meta.json.gz": b"metadata must stay local",
                 "rules/index.html": b"unchanged static rule index"}
        for name in p.PREVIEW_PAGES:
            data = {
                "lang": "en" if name == "index.html" else name.split("/")[0],
                "links": {"ptsBase": "data/" if name == "index.html" else "../data/"},
                "ptsHash": {"cube~low": Path(self.same).name + "?v=" + self.version,
                            "square~low": Path(self.changed).name + "?v=" + self.version},
                "metaUrl": "atlas-meta.json.gz?v=abcdef12345678",
                "notes": "keep UTF-8 and safe </script> text",
            }
            js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
            if name in ("de/index.html", "zh/index.html"):
                files[name] = ("<html><script>\nvar ATLAS=" + js +
                               ";\nvar PTS_HASH=ATLAS.ptsHash;</script></html>").encode()
            else:
                files[name] = ("<html><script>window.__atlasPageData=" + js +
                               ";</script><script src='assets/atlas.js'></script></html>").encode()
        return files

    def zip_bytes(self, files):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name, contents in files.items():
                archive.writestr(name, contents)
        return buf.getvalue()

    def read_payload(self, path):
        import json
        html = path.read_text(encoding="utf8")
        marker = p.PAGE_DATA_MARKER if p.PAGE_DATA_MARKER in html else p.INLINE_PAGE_DATA_MARKER
        return json.JSONDecoder().raw_decode(html.split(marker, 1)[1])[0]

    def test_exact_main_bytes_reused_with_all_language_urls_and_budget(self):
        import gzip
        import json
        from urllib.parse import urljoin, urlsplit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            files = self.make_files(root)
            # A large valid gzip JSON body with realistic scattered point
            # coordinates exercises actual bytes and the browser's version.
            import random
            rng = random.Random(17)
            same_points = {"version": self.version, "points": {
                "cube-test": [[rng.random(), rng.random(), rng.random(), .002]
                              for _ in range(500)]}, "embedded": {"cube-test": []}}
            self.same_payload = gzip.compress(json.dumps(same_points, separators=(",", ":")).encode(), mtime=0)
            (root / self.same).write_bytes(self.same_payload)
            files[self.same] = self.same_payload
            total = sum(map(len, files.values()))
            budget = total - 2000
            self.assertLess(budget, total)
            shared = p.MainPointChunks(root)
            archive = self.zip_bytes(files)
            def download(*_args, stdout, **_kwargs):
                stdout.write(archive)
            dest = root / "pr-preview" / "pr-1"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
                 patch.object(p.subprocess, "run", side_effect=download) as mock:
                count, limited = p.extract_preview(
                    {"id": 8, "name": f"site-preview-v2-minbytes-{total}-noimages"},
                    dest, budget, shared)
                self.assertEqual(mock.call_count, 1)  # hint no longer falsely omits
            self.assertFalse(limited)
            self.assertFalse((dest / self.same).exists())
            self.assertEqual((dest / self.changed).read_bytes(), self.new)
            self.assertEqual((root / self.changed).read_bytes(), self.old)
            self.assertEqual((dest / "rules/index.html").read_bytes(), files["rules/index.html"])
            self.assertEqual(count, sum(x.stat().st_size for x in dest.rglob("*") if x.is_file()))
            for page in p.PREVIEW_PAGES:
                data = self.read_payload(dest / page)
                page_url = "https://example.github.io/atlas/pr-preview/pr-1/" + page
                points_base = urljoin(page_url, data["links"]["ptsBase"])
                actual = urlsplit(urljoin(points_base, data["ptsHash"]["cube~low"]))
                self.assertEqual(actual.path, "/atlas/" + self.same)
                self.assertEqual(actual.query, "v=" + self.version)
                actual_path = root / actual.path.removeprefix("/atlas/")
                self.assertEqual(actual_path.read_bytes(), self.same_payload)
                self.assertEqual(json.loads(gzip.decompress(actual_path.read_bytes())), same_points)
                changed = urlsplit(urljoin(points_base, data["ptsHash"]["square~low"]))
                self.assertEqual(changed.path, "/atlas/pr-preview/pr-1/" + self.changed)
                self.assertEqual(json.loads(gzip.decompress((root / changed.path.removeprefix("/atlas/")).read_bytes()))["points"]["s"][0][0], 5)
                self.assertEqual(data["metaUrl"], "atlas-meta.json.gz?v=abcdef12345678")
                self.assertEqual(data["notes"], "keep UTF-8 and safe </script> text")

    def test_different_bytes_same_size_and_version_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            files = self.make_files(root)
            # Exclude the truly identical chunk from eligibility.
            (root / self.same).unlink()
            shared = p.MainPointChunks(root)
            dest = root / "pr-preview" / "pr-8"
            with zipfile.ZipFile(io.BytesIO(self.zip_bytes(files))) as z:
                count = p.extract_zip(z, {"id": 9}, dest, 100000, True, time.monotonic(), shared)
            self.assertEqual((dest / self.changed).read_bytes(), self.new)
            self.assertEqual((dest / self.same).read_bytes(), self.same_payload)
            self.assertEqual(self.read_payload(dest / "index.html")["ptsHash"]["square~low"],
                             Path(self.changed).name + "?v=" + self.version)
            self.assertEqual(count, sum(map(len, files.values())))

    def test_unrecognized_language_page_retains_all_local_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            files = self.make_files(root)
            files["ru/index.html"] = b"<html>legacy or unrecognized page</html>"
            shared = p.MainPointChunks(root)
            dest = root / "pr-preview" / "pr-2"
            with zipfile.ZipFile(io.BytesIO(self.zip_bytes(files))) as z:
                count = p.extract_zip(z, {"id": 10}, dest, 100000, True, time.monotonic(), shared)
            self.assertEqual(count, sum(map(len, files.values())))
            self.assertEqual((dest / self.same).read_bytes(), self.same_payload)
            self.assertEqual((dest / "index.html").read_bytes(), files["index.html"])

    def test_size_cap_checked_after_rewriting_no_partial_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            files = self.make_files(root)
            shared = p.MainPointChunks(root)
            archive = self.zip_bytes(files)
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                first = root / "pr-preview" / "pr-3"
                count = p.extract_zip(z, {"id": 11}, first, 100000, True, time.monotonic(), shared)
                self.assertEqual(count, sum(x.stat().st_size for x in first.rglob("*") if x.is_file()))
                second = root / "pr-preview" / "pr-4"
                with self.assertRaises(p.SiteSizeLimit):
                    p.extract_zip(z, {"id": 11}, second, count - 1, True, time.monotonic(), shared)
                self.assertFalse(second.exists())
                self.assertEqual(p.extract_zip(z, {"id": 11}, second, count, True, time.monotonic(), shared), count)

    def test_existing_static_chunk_link_keeps_local_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            files = self.make_files(root)
            files["rules/index.html"] = b'<a href="../data/pts-cube-low.json.gz?v=1234567890abcdef">download</a>'
            shared = p.MainPointChunks(root)
            dest = root / "pr-preview" / "pr-6"
            with zipfile.ZipFile(io.BytesIO(self.zip_bytes(files))) as z:
                count = p.extract_zip(z, {"id": 13}, dest, 100000, True, time.monotonic(), shared)
            self.assertEqual(count, sum(map(len, files.values())))
            self.assertEqual((dest / self.same).read_bytes(), self.same_payload)
            self.assertEqual((dest / "rules/index.html").read_bytes(), files["rules/index.html"])

    def test_multiple_previews_fit_one_real_main_copy(self):
        import gzip
        import json
        import random
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site"
            fixture = Path(tmp) / "fixture"
            preview = self.make_files(fixture)
            rand = random.Random(21)
            shared_bytes = gzip.compress(json.dumps({"version": self.version, "points": {
                "cube-test": [[rand.random(), rand.random(), rand.random(), .004]
                              for _ in range(250)]}}).encode(), mtime=0)
            preview[self.same] = shared_bytes
            main = {self.same: shared_bytes, self.changed: self.old, "index.html": b"main"}
            before = sum(map(len, main.values())) + 2 * sum(map(len, preview.values()))
            budget = before - 2 * len(shared_bytes) + 256
            self.assertLess(budget, before)
            def pr(n):
                return {"number": n, "updated_at": str(n), "head": {
                    "sha": str(n), "ref": str(n), "repo": {"full_name": "owner/repo"}}}
            def artifact(branch, name, event, sha=None):
                if name == "site-main" and event != "push":
                    return None
                if name == "site-main":
                    return {"id": 0}, {"created_at": "1", "html_url": "https://example.com/run"}
                size = sum(map(len, preview.values()))
                return ({"id": int(branch), "name": f"site-preview-v2-minbytes-{size}-noimages"},
                        {"created_at": "1", "html_url": "https://example.com/run"})
            def download(*_args, stdout, **_kwargs):
                n = int(_args[0][-1].split("/")[-2])
                stdout.write(self.zip_bytes(main if n == 0 else preview))
            manifest = Path(tmp) / "manifest.json"
            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
                 patch.object(p, "LIMIT", budget), patch.object(p, "pages", return_value=[pr(1), pr(2)]), \
                 patch.object(p, "artifact_for", side_effect=artifact), \
                 patch.object(p.subprocess, "run", side_effect=download):
                p.assemble(root, manifest)
            result = json.loads(manifest.read_text())
            self.assertEqual(len(result), 2)
            self.assertTrue(all(not r.get("omitted") and not r.get("size_limited") for r in result))
            self.assertEqual((root / self.same).read_bytes(), shared_bytes)
            for n in (1, 2):
                dest = root / "pr-preview" / f"pr-{n}"
                self.assertFalse((dest / self.same).exists())
                self.assertEqual((dest / self.changed).read_bytes(), self.new)
                url = self.read_payload(dest / "index.html")["ptsHash"]["cube~low"]
                self.assertEqual(url, "../../../" + self.same + "?v=" + self.version)
            self.assertLessEqual(sum(x.stat().st_size for x in root.rglob("*") if x.is_file()), budget)
