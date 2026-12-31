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
            p.assemble(Path(tmp), manifest)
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
