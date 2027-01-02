"""Assemble Pages from build artifacts; never execute code from a PR artifact."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import posixpath
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
import time
import zipfile

MARKER = "<!-- atlas-live-preview -->"
RULE_IMAGES_MARKER = "<!-- atlas-rule-images -->"
LIMIT = 1_000_000_000
INLINE_RULE_LIMIT = 12
DOMAIN_LABEL = {
    "interval": "Interval",
    "triangle": "Triangle",
    "square": "Square",
    "tetra": "Tetrahedron",
    "cube": "Cube",
    "pyramid": "Pyramid",
    "sphere": "Sphere",
    "ball": "Ball",
    "shell": "Spherical shell",
    "prism": "Prism",
    "disk": "Disk",
    "torus": "Torus",
    "cylinder": "Cylinder",
    "cone": "Cone",
    "tesseract": "Tesseract",
    "pentatope": "Pentatope",
    "sphere3": "Hypersphere",
    "hyperball": "Hyperball",
    "line_gauss": "Line, weight e^(-r^2)",
    "plane_gauss": "Plane, weight e^(-r^2)",
    "space_gauss": "Space, weight e^(-r^2)",
    "hyperspace_gauss": "Hyperspace, weight e^(-r^2)",
}
SAFE_IMAGE_NAME = re.compile(r"^[A-Za-z0-9._-]+\.png$")
SAFE_RULE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
SAFE_QUALITY = re.compile(r"^[A-Z0-9_-]{1,8}$")

# Version 1 lower-bounds the byte count of the selected, uploaded files.
# Bump the version if preview_member changes in a way that can remove files
# formerly included in the size hint. Older/unknown formats can still be
# extracted using the archive's authoritative size and path checks.
PREVIEW_NAME = re.compile(r"site-preview-v([1-9][0-9]*)-minbytes-([0-9]{1,20})")
NO_IMAGES_NAME = re.compile(r"site-preview-v2-minbytes-([0-9]{1,20})-noimages")



class SiteSizeLimit(ValueError):
    pass


def api(endpoint, *args):
    out = subprocess.check_output(["gh", "api", endpoint, *args])
    return json.loads(out) if out.strip() else None


def pages(endpoint):
    return [item for page in api(endpoint, "--paginate", "--slurp") for item in page]


def repo_path():
    return "repos/" + os.environ["GITHUB_REPOSITORY"]


def preview_member(filename, names):
    """The preview subset, shared by archive extraction and build-size hints."""
    p = PurePosixPath(filename)
    is_data = (len(p.parts) == 2 and p.parts[0] == "data" and
               (p.name.startswith("pts-") or p.name in ("atlas-meta.json.gz", "newton-cotes.json.gz", "construction-examples.json.gz")) and
               (p.name.endswith(".json.gz") or (p.suffix == ".json" and filename + ".gz" not in names)))
    is_font = len(p.parts) == 2 and p.parts[0] == "fonts" and p.suffix == ".woff2"
    is_rule_image = len(p.parts) == 2 and p.parts[0] == "rule-images" and (p.name == "manifest.json" or p.suffix == ".png")
    return (filename in ("index.html", "de/index.html", "ru/index.html", "zh/index.html", "404.html",
                        "rules/index.html", "de/rules/index.html", "ru/rules/index.html", "zh/rules/index.html", "social-preview.png", ".nojekyll")
            or filename in ("assets/atlas.css", "assets/atlas.js") or is_data or is_rule_image or is_font)


def preview_artifact_name(site):
    """Name a preview with a conservative lower bound on selected ZIP bytes.

    The upload action excludes hidden files by default. Don't count them,
    symlinks or directories; even if some are uploaded, undercounting is
    safe. Ignore legacy JSON too: if a gzip companion is uploaded instead,
    the raw JSON's size might not be a bound. No file contents are read.
    The site must be complete (including the PR rule images) before naming.
    """
    total = 0
    for path in site.rglob("*"):
        rel = path.relative_to(site)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        if any(parent.is_symlink() for parent in path.parents
               if parent != site and parent.is_relative_to(site)):
            continue
        filename = rel.as_posix()
        if len(rel.parts) == 2 and rel.parts[0] == "data" and path.suffix == ".json":
            continue
        if preview_member(filename, ()):
            total += path.stat().st_size
    # Absence of the whole rule-images directory is stronger than a zero
    # lower bound: there is no fallback to preserve. Keep v1 for present or
    # symlinked directories, even if they look empty.
    images = site / "rule-images"
    if not images.exists() and not images.is_symlink():
        return "site-preview-v2-minbytes-%d-noimages" % total
    return "site-preview-v1-minbytes-%d" % total


def preview_size_hint(artifact):
    """Unknown/legacy names don't make any early size decision."""
    name = artifact.get("name", "")
    match = NO_IMAGES_NAME.fullmatch(name)
    if match:
        return int(match[1])
    match = PREVIEW_NAME.fullmatch(name)
    return int(match[2]) if match and match[1] == "1" else None


def artifact_matches(actual, name):
    return actual == name or (name == "site-preview" and actual.startswith("site-preview-v"))


def _find_artifact_in_runs(runs, name):
    for run in runs:
        # The status filter of the API can miss finished runs, so the conclusion is checked here.
        if run.get("conclusion") != "success":
            continue
        if (run.get("head_repository") or {}).get("full_name") != os.environ["GITHUB_REPOSITORY"]:
            continue
        artifacts = api(repo_path() + "/actions/runs/" + str(run["id"]) + "/artifacts")["artifacts"]
        for artifact in artifacts:
            if artifact_matches(artifact["name"], name) and not artifact["expired"]:
                return artifact, run
    return None


def artifact_for(branch, name, event, sha=None):
    base_query = ["-X", "GET", "-f", "branch=" + branch, "-f", "event=" + event,
                  "-f", "per_page=100"]
    if sha:
        base_query += ["-f", "head_sha=" + sha]
    runs = api(repo_path() + "/actions/workflows/atlas.yml/runs", *base_query)["workflow_runs"]
    found = _find_artifact_in_runs(runs, name)
    if found or len(runs) < 100:
        return found
    # A burst of cancelled runs (from concurrency cancellation) can fill the latest page;
    # fall back to server-side status=success filtering to locate the last green build.
    for page in range(1, 6):
        query = base_query + ["-f", "status=success", "-f", "page=" + str(page)]
        runs = api(repo_path() + "/actions/workflows/atlas.yml/runs", *query)["workflow_runs"]
        found = _find_artifact_in_runs(runs, name)
        if found or len(runs) < 100:
            return found
    return None


@contextmanager
def downloaded_artifact(artifact):
    started = time.monotonic()
    print("Downloading artifact", artifact["id"], flush=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["gh", "api", repo_path() + "/actions/artifacts/" +
                        str(artifact["id"]) + "/zip"], stdout=archive, check=True)
        print("Downloaded artifact %s: %d bytes (%.1f s); checking and extracting" % (artifact["id"], archive.tell(), time.monotonic() - started), flush=True)
        archive.seek(0)
        with zipfile.ZipFile(archive) as z:
            yield z, started


POINT_CHUNK = re.compile(r"^data/pts-[A-Za-z0-9_-]+\.json\.gz$")
PREVIEW_PAGES = ("index.html", "de/index.html", "ru/index.html", "zh/index.html")
PAGE_DATA_MARKER = "<script>window.__atlasPageData="
INLINE_PAGE_DATA_MARKER = "\nvar ATLAS="
POINT_REFERENCE = re.compile(rb"pts-[A-Za-z0-9_-]+\.json\.gz")
PAGE_DATA_MAX = 8 * 1024 * 1024


def stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


class MainPointChunks:
    """Immutable point-chunk bytes already deployed at main's stable URLs."""

    def __init__(self, site):
        self.site = Path(site)
        self.files = {}
        for path in (self.site / "data").glob("pts-*.json.gz"):
            name = path.relative_to(self.site).as_posix()
            if not POINT_CHUNK.fullmatch(name) or not path.is_file() or path.is_symlink():
                continue
            with path.open("rb") as stream:
                self.files[name] = (path.stat().st_size, stream_sha256(stream))
        self.max_saving = sum(size for size, _ in self.files.values())

    def identical(self, archive, info):
        known = self.files.get(info.filename)
        if known is None or known[0] != info.file_size:
            return False
        # The ZIP's CRC, filename and size alone do not prove equality.
        with archive.open(info) as stream:
            return stream_sha256(stream) == known[1]


def preview_page_data(archive, pages):
    """Recognize only the current builder's four relative-data HTML pages."""
    parsed = {}
    for name in PREVIEW_PAGES:
        info = pages.get(name)
        if info is None or info.file_size > PAGE_DATA_MAX:
            return None
        try:
            html = archive.read(info).decode("utf8")
            markers = [PAGE_DATA_MARKER, INLINE_PAGE_DATA_MARKER]
            if sum(html.count(m) for m in markers) != 1:
                return None
            marker = next(m for m in markers if m in html)
            start = html.index(marker) + len(marker)
            data, end = json.JSONDecoder().raw_decode(html[start:])
            terminator = ";</script>" if marker == PAGE_DATA_MARKER else ";"
            if not isinstance(data, dict) or not html[start + end:].startswith(terminator):
                return None
            expected = "data/" if name == "index.html" else "../data/"
            links = data.get("links")
            if not isinstance(links, dict) or links.get("ptsBase") != expected:
                return None
            refs = data.get("ptsHash")
            if not isinstance(refs, dict) or not all(isinstance(v, str) for v in refs.values()):
                return None
            # Only normal versioned basenames, never URLs supplied by a PR.
            used = set()
            for value in refs.values():
                basename, sep, version = value.partition("?v=")
                filename = "data/" + basename
                if sep and POINT_CHUNK.fullmatch(filename) and re.fullmatch(r"[a-fA-F0-9]{8,128}", version):
                    used.add(filename)
            parsed[name] = (html, start, start + end, data, used)
        except (UnicodeError, ValueError, RecursionError):
            return None
    return parsed


def shared_preview_points(z, selected, dest, main):
    """Return omitted identical files and rewritten HTML, or no optimization.

    Match bytes from validated ZIP entries against the already extracted main
    artifact. Keep each page's original ?v query; the browser's existing
    version-mismatch guard still protects an old page after a deployment.
    """
    if not main.files:
        return set(), {}
    try:
        relative = dest.relative_to(main.site)
    except ValueError:
        return set(), {}
    if (len(relative.parts) != 2 or relative.parts[0] != "pr-preview" or
            not re.fullmatch(r"pr-[0-9]+", relative.parts[1])):
        return set(), {}
    by_name = {f.filename: f for f in selected}
    pages = preview_page_data(z, by_name)
    if not pages:
        return set(), {}
    # Only suppress files which all four recognized language pages refer to.
    referenced = set.intersection(*(value[4] for value in pages.values()))
    # If a legacy page/asset also contains a direct static link, retain the
    # local chunk rather than switching only the dynamic viewer's URL.
    static_refs = set()
    for html, start, end, _, _ in pages.values():
        static_refs.update(POINT_REFERENCE.findall((html[:start] + html[end:]).encode("utf8")))
    for name, info in by_name.items():
        if name in pages or Path(name).suffix not in (".html", ".js", ".css"):
            continue
        if info.file_size > PAGE_DATA_MAX:
            return set(), {}
        static_refs.update(POINT_REFERENCE.findall(z.read(info)))
    omitted = {name for name in referenced
               if name in by_name and Path(name).name.encode("ascii") not in static_refs
               and main.identical(z, by_name[name])}
    if not omitted:
        return set(), {}
    # The validated destination is inside the assembled site. No external
    # origin, symlink or PR-controlled URL is introduced.
    start_path = (dest / "data").relative_to(main.site).as_posix()
    mapping = {name: posixpath.relpath(name, start_path) for name in omitted}
    rewritten = {}
    try:
        for name, (html, start, end, data, _) in pages.items():
            for key, value in data["ptsHash"].items():
                basename, sep, version = value.partition("?v=")
                filename = "data/" + basename
                if sep and filename in mapping and re.fullmatch(r"[a-fA-F0-9]{8,128}", version):
                    data["ptsHash"][key] = mapping[filename] + sep + version
            # Same escaping as the builder, especially for literal </script>.
            payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
            rewritten[name] = (html[:start] + payload + html[end:]).encode("utf8")
    except (UnicodeError, ValueError, RecursionError):
        return set(), {}
    return omitted, rewritten


def extract_zip(z, artifact, dest, remaining, preview, started, main_points=None):
    """Reject paths, symlinks and oversized archives before writing any file."""
    seen = set()
    total = 0
    selected = []
    names = set(z.namelist())
    for info in z.infolist():
        p = PurePosixPath(info.filename)
        mode = info.external_attr >> 16
        if (p.is_absolute() or ".." in p.parts or not p.parts or
                "\\" in info.filename or p.parts[0] == "pr-preview" or
                stat.S_ISLNK(mode) or p in seen):
            raise ValueError("Unsafe artifact path: " + info.filename)
        seen.add(p)
        if preview == "images":
            q = PurePosixPath(info.filename)
            if not (len(q.parts) == 2 and q.parts[0] == "rule-images" and (q.name == "manifest.json" or q.suffix == ".png")):
                continue
        elif preview and not preview_member(info.filename, names):
            continue
        selected.append(info)
        total += info.file_size
        # A full preview can reuse no more than all main point bytes.
        # Image-only and main artifacts keep the original strict bound.
        potential = main_points.max_saving if preview is True and main_points is not None else 0
        if total > remaining + potential:
            raise SiteSizeLimit("Combined Pages site exceeds the 1 GB size limit")
    omitted, rewritten = set(), {}
    if preview is True and main_points is not None:
        omitted, rewritten = shared_preview_points(z, selected, dest, main_points)
    saved = sum(info.file_size for info in selected if info.filename in omitted)
    total -= saved
    # Count the actual UTF-8 bytes of rewritten HTML before any extraction.
    total += sum(len(rewritten[info.filename]) - info.file_size for info in selected
                 if info.filename in rewritten)
    if total > remaining:
        raise SiteSizeLimit("Combined Pages site exceeds the 1 GB size limit")
    if selected:
        dest.mkdir(parents=True, exist_ok=True)
        z.extractall(dest, [info for info in selected
                            if info.filename not in omitted and info.filename not in rewritten])
        for filename, contents in rewritten.items():
            path = dest / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        if saved:
            print("Reused %d byte-identical main point chunks: %d bytes saved"
                  % (len(omitted), saved), flush=True)
        for info in selected:
            if not info.is_dir() and info.filename not in omitted:
                print("  Artifact %s file %s: %d bytes uncompressed, %d bytes in ZIP" %
                      (artifact["id"], json.dumps(info.filename, ensure_ascii=True), info.file_size, info.compress_size), flush=True)
    print("Extracted artifact %s: %d bytes (%.1f s total)" % (artifact["id"], total, time.monotonic() - started), flush=True)
    return total


def extract(artifact, dest, remaining, preview=False):
    with downloaded_artifact(artifact) as (z, started):
        return extract_zip(z, artifact, dest, remaining, preview, started)


def extract_preview(artifact, dest, remaining, main_points=None):
    """Return (selected byte count, size limited), downloading at most once."""
    hint = preview_size_hint(artifact)
    potential = main_points.max_saving if main_points is not None else 0
    too_big = hint is not None and hint > remaining + potential
    if too_big:
        if NO_IMAGES_NAME.fullmatch(artifact.get("name", "")):
            print("Artifact %s needs at least %d bytes; only %d remain plus at most %d reusable main bytes, no rule images, skipping download."
                  % (artifact["id"], hint, remaining, potential), flush=True)
            return 0, True
        print("Artifact %s needs at least %d bytes; only %d remain plus at most %d reusable main bytes, trying images only."
              % (artifact["id"], hint, remaining, potential), flush=True)
    with downloaded_artifact(artifact) as (z, started):
        if not too_big:
            try:
                return extract_zip(z, artifact, dest, remaining, True, started, main_points), False
            except SiteSizeLimit:
                pass
        try:
            return extract_zip(z, artifact, dest, remaining, "images", started), True
        except SiteSizeLimit:
            return 0, True


def repair_preview_links(dest, sha):
    """Keep legacy artifacts navigable after stripping redundant files."""
    import re
    source = "https://github.com/" + os.environ["GITHUB_REPOSITORY"] + "/blob/" + sha + "/rules/"
    for name in ("index.html", "de/index.html", "ru/index.html", "zh/index.html",
                 "rules/index.html", "de/rules/index.html", "ru/rules/index.html", "zh/rules/index.html"):
        path = dest / name
        if not path.exists():
            continue
        html = path.read_text(encoding="utf8")
        html = re.sub(r'(?:"url"\s*:\s*"|href=")(?:(?:de|ru|zh)/)?rules/([a-z0-9_]+/(?:interval|triangle|square|tetra|cube|pyramid|sphere|ball|prism|disk|tesseract|pentatope|sphere3|hyperball|line_gauss|plane_gauss|space_gauss|hyperspace_gauss)/CA-[A-Za-z0-9-]+)\.html"', lambda m: m.group(0).split("rules/", 1)[0].removesuffix("de/").removesuffix("ru/").removesuffix("zh/") + source + m.group(1) + '.json"', html)
        if name.endswith("rules/index.html"):
            html = re.sub(r'href="([a-z0-9_]+/(?:interval|triangle|square|tetra|cube|pyramid|sphere|ball|prism|disk|tesseract|pentatope|sphere3|hyperball|line_gauss|plane_gauss|space_gauss|hyperspace_gauss)/CA-[A-Za-z0-9-]+)\.html"', lambda m: 'href="' + source + m.group(1) + '.json"', html)
        html = html.replace(' · <a href="'+ "'+ATLAS.links.zip+'" +'">'+ "'+t('linkZip')+'" +'</a>', '')
        html = html.replace(' · <a href="'+ "'+ATLAS.links.data+'" +'">'+ "'+t('linkData')+'" +'</a>', '')
        path.write_text(html, encoding="utf8")


def load_rule_images_manifest(pr_dir):
    """Load and validate rule-images/manifest.json from an extracted PR preview."""
    img_dir = pr_dir / "rule-images"
    manifest_path = img_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("rules"), list):
        return None
    rules = []
    for item in raw["rules"]:
        if not isinstance(item, dict):
            continue
        rid = item.get("id")
        dom = item.get("domain")
        deg = item.get("degree")
        pts = item.get("points")
        qual = item.get("quality")
        light = item.get("light")
        dark = item.get("dark")
        if not (isinstance(rid, str) and SAFE_RULE_ID.match(rid)):
            continue
        if dom not in DOMAIN_LABEL:
            continue
        if not (isinstance(deg, int) and not isinstance(deg, bool) and isinstance(pts, int) and not isinstance(pts, bool)):
            continue
        if not (isinstance(qual, str) and SAFE_QUALITY.match(qual)):
            continue
        if not (isinstance(light, str) and SAFE_IMAGE_NAME.match(light) and (img_dir / light).is_file()):
            continue
        if not (isinstance(dark, str) and SAFE_IMAGE_NAME.match(dark) and (img_dir / dark).is_file()):
            continue
        rules.append({
            "id": rid,
            "domain": dom,
            "degree": deg,
            "points": pts,
            "quality": qual,
            "light": light,
            "dark": dark,
        })
    if not rules:
        return None
    omitted = raw.get("omitted", 0)
    if not isinstance(omitted, int) or isinstance(omitted, bool) or omitted < 0:
        omitted = 0
    return {"rules": rules, "omitted": omitted}


def format_rule_block(rule, img_base, version):
    """Format one rule heading and light/dark <picture> block for a PR comment."""
    label = DOMAIN_LABEL[rule["domain"]]
    heading = "#### `%s` — %s, degree %d, %d nodes (%s)" % (
        rule["id"], label, rule["degree"], rule["points"], rule["quality"]
    )
    alt = "%s: %s, degree %d, %d nodes (%s), angle coordinates, regular domain" % (
        rule["id"], label, rule["degree"], rule["points"], rule["quality"]
    )
    light_url = "%s/%s?v=%s" % (img_base, rule["light"], version)
    dark_url = "%s/%s?v=%s" % (img_base, rule["dark"], version)
    return "\n".join([
        heading,
        "",
        "<picture>",
        '  <source media="(prefers-color-scheme: dark)" srcset="%s">' % dark_url,
        '  <img src="%s" alt="%s" width="460">' % (light_url, alt),
        "</picture>",
    ])


def preview_url(root, number, sha):
    # Pages can still serve the cached index at the unversioned URL after a deploy.
    return root + "/pr-preview/pr-%d/?v=%s" % (number, sha[:12])


def format_rule_images(p, root):
    """Build the optional image section of the live preview comment."""
    info = p.get("rule_images")
    if p.get("omitted") or not info or not info.get("rules"):
        return None
    n = p["number"]
    version = p["sha"][:12]
    url = root + "/pr-preview/pr-%d/" % n
    img_base = url + "rule-images"
    rules = info["rules"]
    lines = ["### Proposed cubature rules (angle coordinates, regular domain)"]
    shown = rules[:INLINE_RULE_LIMIT]
    extra = rules[INLINE_RULE_LIMIT:]
    for rule in shown:
        lines.append("")
        lines.append(format_rule_block(rule, img_base, version))
    if extra:
        lines.append("")
        lines.append("<details>")
        lines.append("<summary>Show %d more rule(s)</summary>" % len(extra))
        for rule in extra:
            lines.append("")
            lines.append(format_rule_block(rule, img_base, version))
        lines.append("")
        lines.append("</details>")
    if info.get("omitted", 0) > 0:
        lines.append("")
        lines.append("_%d additional rule(s) omitted._" % info["omitted"])
    return "\n".join(lines)


def assemble(dest, manifest):
    # A previous main artifact is valid while a newer main build is running.
    print("Finding main site artifact...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        candidates = list(pool.map(lambda event: artifact_for("main", "site-main", event),
                                   ("push", "workflow_dispatch", "schedule")))
    candidates = [c for c in candidates if c]
    if not candidates:
        raise RuntimeError("No main site artifact: run the Cubature Atlas workflow on main first")
    artifact, run = max(candidates, key=lambda pair: pair[1]["created_at"])
    remaining = LIMIT - extract(artifact, dest, LIMIT)
    main_points = MainPointChunks(dest)
    result = []
    prs = pages(repo_path() + "/pulls?state=open&per_page=100")
    # Prefer recently updated PRs, but never let a preview block the main site.
    prs = [pr for pr in sorted(prs, key=lambda p: p["updated_at"], reverse=True)
           if (pr["head"].get("repo") or {}).get("full_name") == os.environ["GITHUB_REPOSITORY"]]
    print("Finding artifacts for %d open PRs (up to 4 requests concurrently)..." % len(prs), flush=True)
    def find_preview(pr):
        head = pr["head"]
        started = time.monotonic()
        print("Checking PR #%d (%s)..." % (pr["number"], head["sha"][:7]), flush=True)
        found = artifact_for(head["ref"], "site-preview", "pull_request", head["sha"])
        print("Checked PR #%d: %s (%.1f s)" % (pr["number"], "found" if found else "no artifact", time.monotonic() - started), flush=True)
        return found

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(find_preview, pr) for pr in prs]
        found_artifacts = [future.result() for future in futures]
    for pr, found in zip(prs, found_artifacts):
        head = pr["head"]
        print("Assembling PR #%d (%s)..." % (pr["number"], head["sha"][:7]), flush=True)
        if not found:
            print("No current preview artifact for PR", pr["number"])
            continue
        artifact, run = found
        n = pr["number"]
        entry = {"number": n, "sha": head["sha"], "run": run["html_url"]}
        pr_dir = dest / "pr-preview" / ("pr-%d" % n)
        size, limited = extract_preview(artifact, pr_dir, remaining, main_points)
        remaining -= size
        if limited:
            print("::warning::PR %d preview omitted: insufficient Pages space" % n)
            if size:
                entry["omitted"] = False
                entry["size_limited"] = True
            else:
                entry["omitted"] = True
        if not entry.get("omitted"):
            repair_preview_links(pr_dir, head["sha"])
            if not (pr_dir / "index.html").exists() and not entry.get("size_limited"):
                entry["images_only"] = True  # rule-only PR: no site preview
            rule_images = load_rule_images_manifest(pr_dir)
            if rule_images:
                entry["rule_images"] = rule_images
        result.append(entry)
    manifest.write_text(json.dumps(result), encoding="utf8")
    print("Combined site bytes:", LIMIT - remaining)


def sync_comment(endpoint, comments, marker, body):
    """Create, update, or delete a bot comment identified by marker."""
    old = next((c for c in comments
                if c["user"]["login"] == "github-actions[bot]" and marker in c["body"]), None)
    if body is None:
        if old:
            api(repo_path() + "/issues/comments/" + str(old["id"]), "-X", "DELETE")
        return
    if old:
        if old["body"] != body:
            api(repo_path() + "/issues/comments/" + str(old["id"]), "-X", "PATCH", "-f", "body=" + body)
    else:
        api(endpoint, "-X", "POST", "-f", "body=" + body)


def comment(manifest):
    root = os.environ["PAGE_URL"].rstrip("/")
    for p in json.loads(manifest.read_text(encoding="utf8")):
        n = p["number"]
        endpoint = repo_path() + "/issues/%d/comments" % n
        current = api(repo_path() + "/pulls/%d" % n)
        if current["state"] != "open" or current["head"]["sha"] != p["sha"]:
            continue
        url = preview_url(root, n, p["sha"])
        if p.get("size_limited"):
            body = MARKER + "\nLive preview unavailable: GitHub Pages size limit."
        elif p.get("images_only"):
            body = MARKER + "\nRule images"
        elif p.get("omitted"):
            body = MARKER + "\nLive preview unavailable: GitHub Pages size limit."
        else:
            body = MARKER + "\n[Live preview](" + url + ")"
        body += " for commit `" + p["sha"][:7] + "` · [Build](" + p["run"] + ")"
        images = format_rule_images(p, root)
        if images:
            body += "\n\n" + images
        comments = pages(endpoint + "?per_page=100")
        sync_comment(endpoint, comments, MARKER, body)
        # Retire the separate bot comment on PRs published before consolidation.
        sync_comment(endpoint, comments, RULE_IMAGES_MARKER, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--comment", action="store_true")
    args = parser.parse_args()
    if args.comment:
        comment(args.manifest)
    else:
        assemble(args.dest, args.manifest)
