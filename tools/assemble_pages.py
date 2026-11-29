"""Assemble Pages from build artifacts; never execute code from a PR artifact."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile
import zipfile

MARKER = "<!-- atlas-live-preview -->"
LIMIT = 1_000_000_000


class SiteSizeLimit(ValueError):
    pass


def api(endpoint, *args):
    return json.loads(subprocess.check_output(["gh", "api", endpoint, *args]))


def pages(endpoint):
    return [item for page in api(endpoint, "--paginate", "--slurp") for item in page]


def repo_path():
    return "repos/" + os.environ["GITHUB_REPOSITORY"]


def artifact_for(branch, name, event, sha=None):
    query = ["-X", "GET", "-f", "branch=" + branch, "-f", "event=" + event,
             "-f", "status=success", "-f", "per_page=30"]
    if sha:
        query += ["-f", "head_sha=" + sha]
    runs = api(repo_path() + "/actions/workflows/atlas.yml/runs", *query)["workflow_runs"]
    for run in runs:
        if (run.get("head_repository") or {}).get("full_name") != os.environ["GITHUB_REPOSITORY"]:
            continue
        artifacts = api(repo_path() + "/actions/runs/" + str(run["id"]) + "/artifacts")["artifacts"]
        for artifact in artifacts:
            if artifact["name"] == name and not artifact["expired"]:
                return artifact, run
    return None


def extract(artifact, dest, remaining, preview=False):
    """Reject paths, symlinks and oversized archives before writing any file."""
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["gh", "api", repo_path() + "/actions/artifacts/" +
                        str(artifact["id"]) + "/zip"], stdout=archive, check=True)
        archive.seek(0)
        with zipfile.ZipFile(archive) as z:
            seen = set()
            total = 0
            selected = []
            for info in z.infolist():
                p = PurePosixPath(info.filename)
                mode = info.external_attr >> 16
                if (p.is_absolute() or ".." in p.parts or not p.parts or
                        "\\" in info.filename or p.parts[0] == "pr-preview" or
                        stat.S_ISLNK(mode) or p in seen):
                    raise ValueError("Unsafe artifact path: " + info.filename)
                seen.add(p)
                if preview and not (info.filename in ("index.html", "de/index.html", "404.html",
                        "rules/index.html", "de/rules/index.html", ".nojekyll") or
                        (len(p.parts) == 2 and p.parts[0] == "data" and p.name.startswith("pts-") and p.suffix == ".json")):
                    continue
                selected.append(info)
                total += info.file_size
                if total > remaining:
                    raise SiteSizeLimit("Combined Pages site exceeds the 1 GB size limit")
            dest.mkdir(parents=True, exist_ok=True)
            z.extractall(dest, selected)
    return total


def repair_preview_links(dest, sha):
    """Keep legacy artifacts navigable after stripping redundant files."""
    import re
    source = "https://github.com/" + os.environ["GITHUB_REPOSITORY"] + "/blob/" + sha + "/rules/"
    for name in ("index.html", "de/index.html", "rules/index.html", "de/rules/index.html"):
        path = dest / name
        if not path.exists():
            continue
        html = path.read_text(encoding="utf8")
        html = re.sub(r'(?:"url"\s*:\s*"|href=")(?:de/)?rules/([a-z0-9_]+/(?:interval|triangle|square|tetra|cube)/CA-[A-Za-z0-9-]+)\.html"', lambda m: m.group(0).split("rules/", 1)[0].removesuffix("de/") + source + m.group(1) + '.json"', html)
        if name.endswith("rules/index.html"):
            html = re.sub(r'href="([a-z0-9_]+/(?:interval|triangle|square|tetra|cube)/CA-[A-Za-z0-9-]+)\.html"', lambda m: 'href="' + source + m.group(1) + '.json"', html)
        html = html.replace(' · <a href="'+ "'+ATLAS.links.zip+'" +'">'+ "'+t('linkZip')+'" +'</a>', '')
        html = html.replace(' · <a href="'+ "'+ATLAS.links.data+'" +'">'+ "'+t('linkData')+'" +'</a>', '')
        path.write_text(html, encoding="utf8")


def assemble(dest, manifest):
    # A previous main artifact is valid while a newer main build is running.
    candidates = [artifact_for("main", "site-main", event)
                  for event in ("push", "workflow_dispatch", "schedule")]
    candidates = [c for c in candidates if c]
    if not candidates:
        raise RuntimeError("No main site artifact: run the Cubature Atlas workflow on main first")
    artifact, run = max(candidates, key=lambda pair: pair[1]["created_at"])
    remaining = LIMIT - extract(artifact, dest, LIMIT)
    result = []
    prs = pages(repo_path() + "/pulls?state=open&per_page=100")
    # Prefer recently updated PRs, but never let a preview block the main site.
    for pr in sorted(prs, key=lambda p: p["updated_at"], reverse=True):
        head = pr["head"]
        if (head.get("repo") or {}).get("full_name") != os.environ["GITHUB_REPOSITORY"]:
            continue
        found = artifact_for(head["ref"], "site-preview", "pull_request", head["sha"])
        if not found:
            print("No current preview artifact for PR", pr["number"])
            continue
        artifact, run = found
        n = pr["number"]
        entry = {"number": n, "sha": head["sha"], "run": run["html_url"]}
        try:
            remaining -= extract(artifact, dest / "pr-preview" / ("pr-%d" % n), remaining, preview=True)
        except SiteSizeLimit:
            print("::warning::PR %d preview omitted: insufficient Pages space" % n)
            entry["omitted"] = True
        if not entry.get("omitted"):
            repair_preview_links(dest / "pr-preview" / ("pr-%d" % n), head["sha"])
        result.append(entry)
    manifest.write_text(json.dumps(result), encoding="utf8")
    print("Combined site bytes:", LIMIT - remaining)


def comment(manifest):
    root = os.environ["PAGE_URL"].rstrip("/")
    for p in json.loads(manifest.read_text(encoding="utf8")):
        n = p["number"]
        endpoint = repo_path() + "/issues/%d/comments" % n
        current = api(repo_path() + "/pulls/%d" % n)
        if current["state"] != "open" or current["head"]["sha"] != p["sha"]:
            continue
        url = root + "/pr-preview/pr-%d/" % n
        if p.get("omitted"):
            body = MARKER + "\nLive preview unavailable: GitHub Pages size limit."
        else:
            body = MARKER + "\n[Live preview](" + url + ")"
        body += " for commit `" + p["sha"][:7] + "` · [Build](" + p["run"] + ")"
        old = next((c for c in pages(endpoint + "?per_page=100")
                    if c["user"]["login"] == "github-actions[bot]" and MARKER in c["body"]), None)
        if old:
            if old["body"] != body:
                api(repo_path() + "/issues/comments/" + str(old["id"]), "-X", "PATCH", "-f", "body=" + body)
        else:
            api(endpoint, "-X", "POST", "-f", "body=" + body)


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
