"""Merge a pull request automatically if it only adds or improves rule files and every check passed.

Usage:
    python tools/auto_merge_rules.py --all-open              # check all open pull requests targeting main
    python tools/auto_merge_rules.py --sha <head sha>        # find the open pull request(s) of this commit
    python tools/auto_merge_rules.py --pr <number>           # one pull request
    add --dry-run to only print the decision

Run by .github/workflows/auto-merge-rules.yml after each check workflow of a pull request has finished.
The program talks to the GitHub REST API (directly over HTTPS with GH_TOKEN, or via `gh api` as fallback)
and never checks out or runs code of the pull request.

A pull request is merged (method rebase, guarded by its head commit) only if all of these hold:
    - it is open, not a draft, targets main and does not carry the label no-auto-merge;
    - its branch is in this repository (no fork) and its author is in AUTO_MERGE_AUTHORS;
    - every changed file is a rule/proof or a completed canonical Atlas search.jsonl ledger;
      unrelated JSON, family metadata, code, tools, texts and workflows are excluded;
    - search ledger rows cannot be removed; a new request or retry must be completed,
      and every listed result must be a newly added proven rule in the same PR;
      ledger PRs may contain only listed rules and their matching proofs;
    - no changed path belongs to a literature family on main, including the old path of a rename;
    - it adds at least one new rule file (.json) or improves at least one, and every other modified rule
      file is an improvement too; deleting superseded rules in the same pull request is fine, but a pull
      request that only deletes rules or changes their metadata is left to a person; a completed
      ledger-only search without a new rule is also eligible;
    - a modified rule file is an improvement if, compared with the file on main, domain and degree are
      the same, the quality is not worse (PI before PO) and it has fewer nodes, or the same number of
      nodes and a smaller sum of squared weights (the head of the pull request counts, that is after
      the L2 minimisation that CI may have committed);
    - every new or improved rule file comes with its .proof file in the same pull request (the proof job
      in CI proves every added or modified rule again);
    - the check runs build (Cubature Atlas), check (Verify atlas rules) and proofs (Interval proofs)
      exist for the head commit and succeeded, and no other check run or commit status failed or is pending.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import re
import subprocess
import sys
import threading

from rule_paths import ATLAS_FOLDERS, family_directories, path_identity, physical_domain
from search_request_schema import parse_ledger, request_key, validate_ledger

RULE_FILE = re.compile(r"^rules/(?:literature/[1-4]d/[A-Za-z0-9_.-]+/(?:sym|asym|interpolation)/[A-Za-z0-9_.-]+|literature/[1-4]d/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/(?:sym|asym)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/boundary_collocated/[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/[A-Za-z0-9_.-]+\.(json|proof)$")
REQUIRED_CHECKS = ["build", "check", "proofs"]
OK_CONCLUSIONS = {"success", "skipped", "neutral"}
OPT_OUT_LABEL = "no-auto-merge"
QUALITY_RANK = {"PI": 2, "PO": 1}
# A smaller sum of squared weights counts only if it is smaller by more than rounding noise.
SUM_W2_REL_MARGIN = 1e-12
BASE_BRANCH = "main"
API_HOST = "api.github.com"
DEFAULT_JOBS = 8

_THREAD_LOCAL = threading.local()


def _get_https_connection():
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(API_HOST, timeout=30)
        _THREAD_LOCAL.conn = conn
    return conn


def _reset_https_connection():
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
        _THREAD_LOCAL.conn = None


def _https_api(path, method, fields, token):
    url_path = "/" + path.lstrip("/")
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "User-Agent": "cubature-atlas-auto-merge",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    body = None
    if fields:
        body = json.dumps(fields).encode("utf-8")
        headers["Content-Type"] = "application/json"
    attempts = 2 if method == "GET" else 1
    if method != "GET":
        _reset_https_connection()
    for attempt in range(attempts):
        conn = _get_https_connection()
        try:
            conn.request(method, url_path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        except (http.client.HTTPException, OSError):
            _reset_https_connection()
            if attempt + 1 < attempts:
                continue
            raise
        if status >= 400:
            raise RuntimeError("gh api " + method + " " + path + " failed: HTTP " + str(status) + " " + raw)
        if not raw.strip():
            return None
        return json.loads(raw)


def gh_api(path, method="GET", fields=None):
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    has_proxy = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    if token and not has_proxy:
        return _https_api(path, method, fields, token)
    cmd = ["gh", "api", "-X", method, "-H", "Accept: application/vnd.github+json", path]
    for key, value in (fields or {}).items():
        cmd.append("-f")
        cmd.append(key + "=" + value)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("gh api " + method + " " + path + " failed: " + result.stdout + result.stderr)
    if not result.stdout.strip():
        return None
    return json.loads(result.stdout)


def gh_api_pages(path, key=None):
    items = []
    page = 1
    sep = "&" if "?" in path else "?"
    while True:
        data = gh_api(path + sep + "per_page=100&page=" + str(page))
        batch = data[key] if key else data
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def read_text_blob(repo, blob_sha):
    """Return UTF-8 text from a git blob, including files larger than 1 MB."""
    blob = gh_api("repos/" + repo + "/git/blobs/" + blob_sha)
    return base64.b64decode(blob["content"]).decode("utf-8")


def read_blob(repo, blob_sha):
    """Return the parsed JSON of a git blob."""
    return json.loads(read_text_blob(repo, blob_sha))


def main_blob_sha(repo, path):
    """Return the blob SHA on main, or None if main has no such path."""
    try:
        meta = gh_api("repos/" + repo + "/contents/" + path + "?ref=" + BASE_BRANCH)
    except RuntimeError as err:
        if "404" in str(err):
            return None
        raise
    return meta["sha"]


def read_main_rule(repo, path):
    """Return the parsed rule file on main, or None if main has no such file."""
    sha = main_blob_sha(repo, path)
    return None if sha is None else read_blob(repo, sha)


def read_main_ledger(repo, path):
    """Return parsed JSONL rows on main, or None for a missing ledger."""
    sha = main_blob_sha(repo, path)
    return None if sha is None else parse_ledger(read_text_blob(repo, sha))


def sum_w2(rule):
    return sum(float(row[-1]) ** 2 for row in rule["nodes"])


def improvement_problem(old, new):
    """Return why the new rule is not better than the old one (None: better)."""
    for key in ("domain", "degree"):
        if old.get(key) != new.get(key):
            return key + " changed from " + str(old.get(key)) + " to " + str(new.get(key))
    old_q = QUALITY_RANK.get(old.get("quality"), 0)
    new_q = QUALITY_RANK.get(new.get("quality"), 0)
    if new_q < old_q:
        return "quality worse: " + str(old.get("quality")) + " -> " + str(new.get("quality"))
    old_n = len(old["nodes"])
    new_n = len(new["nodes"])
    if (old.get("family") == new.get("family")
            and new.get("family") in ("embedded", "symmetric_embedded")):
        def pair_cost(rule):
            info = rule.get("embedding") or {}
            return (len(rule["nodes"]) + len(info.get("extra_nodes", [])),
                    info.get("points", float("inf")))
        a, b = pair_cost(old), pair_cost(new)
        if b < a:
            return None
        if b > a:
            return "more embedded evaluations or lower-rule nodes: %s -> %s" % (a,b)
        # At equal pair cost keep normal weight-quality tie breaker.
        old_n = new_n = a[0]
    if new_n < old_n:
        return None
    if new_n > old_n:
        return "more nodes: " + str(old_n) + " -> " + str(new_n)
    old_s = sum_w2(old)
    new_s = sum_w2(new)
    if new_s < old_s * (1.0 - SUM_W2_REL_MARGIN):
        return None
    return "same " + str(new_n) + " nodes and sum of w^2 not smaller: %.17g -> %.17g" % (old_s, new_s)


def is_search_path(name):
    """Recognize only canonical Atlas search ledgers, not aliases or arbitrary JSON."""
    if not name.startswith("rules/atlas/") or not name.endswith("/search.jsonl"):
        return False
    try:
        family, domain, _ = path_identity(name)
    except ValueError:
        return False
    folder = ATLAS_FOLDERS.get(family)
    return (folder is not None and domain not in ("interval", "line_gauss")
            and name == f"rules/{folder}/{physical_domain(domain)}/search.jsonl")


def ledger_completed_rows(old, new):
    """Validate terminal state and one current request per degree."""
    previous = {request_key(row): row for row in validate_ledger(old)}
    current = {request_key(row): row for row in validate_ledger(new)}
    if any(row["status"] != "searched" for row in current.values()):
        raise ValueError("search ledger contains an outstanding requested entry")
    if not previous.keys() <= current.keys():
        raise ValueError("search ledger entries were deleted")
    completed = []
    for degree, after in current.items():
        before = previous.get(degree)
        if before == after:
            continue
        if before is not None and before["status"] == "searched":
            # A user can request a retry with the same or different parameters
            # on the branch. A new CI run distinguishes it from editing the
            # already-completed record on main.
            if before.get("run_id") == after.get("run_id"):
                raise ValueError("changed search outcome lacks a new CI run_id")
        completed.append(after)
    if not completed:
        raise ValueError("no newly completed search request")
    if any(type(row.get("run_id")) is not int or row["run_id"] <= 0 for row in completed):
        raise ValueError("newly completed request lacks a positive CI run_id")
    return completed


def found_problem(row, name, filename, changed_rules, files_by_name, repo):
    """Match one relative result filename to the new rule and proof in this PR."""
    folder = name.rsplit("/", 1)[0] + "/"
    family, domain, _ = path_identity(name)
    rule_name = folder + filename
    if rule_name not in changed_rules or files_by_name[rule_name]["status"] != "added":
        return "listed result is not a newly added rule in this pull request"
    rule = read_blob(repo, files_by_name[rule_name]["sha"])
    if not isinstance(rule, dict):
        return "added rule is not an object"
    rule_id = rule_name.rsplit("/", 1)[-1][:-5]
    if files_by_name.get(rule_name[:-5] + ".proof", {}).get("status") not in ("added", "modified"):
        return "found result has no added or modified .proof in this pull request"
    if (rule.get("id") != rule_id or rule.get("family") != family
            or rule.get("domain") != domain or rule.get("degree") != row["degree"]):
        return "found rule ID, family, domain or degree disagrees with search request"
    if rule.get("status") != "proven":
        return "found rule is not proven"
    nodes = rule.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return "found rule has no nodes"
    count = len(nodes)
    if rule.get("points") != count:
        return "found rule node count disagrees with rule metadata"
    if family in ("embedded", "symmetric_embedded"):
        embedding = rule.get("embedding")
        if not isinstance(embedding, dict):
            return "found embedded rule lacks embedding metadata"
        extra = embedding.get("extra_nodes", [])
        if not isinstance(extra, list):
            return "found embedded rule has invalid lower-only nodes"
        count += len(extra)
    if count > row["max_points"]:
        return f"found rule has {count} evaluations above search cap {row['max_points']}"
    return None


def file_problems(files, repo=None):
    """Return the reasons why the changed files are not a pure rule change (empty list: fine).

    Without repo, modified rule files are not compared with main and count as problems."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    literature = {family for family, folder in family_directories(root / "rules")
                  if json.loads((folder/"family.json").read_text(encoding="utf8")).get("role") in ("literature", "gauss")}
    problems = []
    new_rules = set()
    modified_rules = {}
    present = set()
    ledgers = {}
    files_by_name = {f["filename"]: f for f in files}
    for f in files:
        name = f["filename"]
        old_name = f.get("previous_filename", "")
        if (name.endswith(("/search.json", "/search.jsonl"))
                or old_name.endswith(("/search.json", "/search.jsonl"))):
            if not is_search_path(name) or old_name or f["status"] not in ("added", "modified"):
                problems.append("not an added/modified canonical search ledger: " + name)
            else:
                ledgers[name] = f
            continue
        names = [f["filename"]]
        if f.get("previous_filename"):
            names.append(f["previous_filename"])
        for name in names:
            if not RULE_FILE.match(name):
                problems.append("not a rule file: " + name)
            else:
                try:
                    family, _, _ = path_identity(name)
                except ValueError:
                    problems.append("not a rule file: " + name)
                    continue
                if family in literature:
                    problems.append("literature family requires manual review: " + name)
        if f["status"] != "removed":
            present.add(f["filename"])
            if f["filename"].endswith(".json"):
                if f["status"] in ("added", "renamed"):
                    new_rules.add(f["filename"])
                elif f["status"] == "modified":
                    modified_rules[f["filename"]] = f.get("sha")
    if problems:
        return problems
    for name in sorted(modified_rules):
        if repo is None:
            problems.append("modified rule not compared with main: " + name)
            continue
        old = read_main_rule(repo, name)
        if old is None:
            new_rules.add(name)
            continue
        reason = improvement_problem(old, read_blob(repo, modified_rules[name]))
        if reason is None:
            new_rules.add(name)
        else:
            problems.append("modified rule is not better than on main (" + reason + "): " + name)
    listed_rules = set()
    for name, change in sorted(ledgers.items()):
        if repo is None:
            problems.append("search ledger not compared with main: " + name)
            continue
        try:
            old = read_main_ledger(repo, name)
            if change["status"] == "added" and old is not None:
                raise ValueError("added ledger already exists on main")
            if change["status"] == "modified" and old is None:
                raise ValueError("modified ledger does not exist on main")
            if old is None:
                old = []
            rows = ledger_completed_rows(old, parse_ledger(read_text_blob(repo, change["sha"])))
            for row in rows:
                for filename in row["result"]:
                    rule_path = name.rsplit("/", 1)[0] + "/" + filename
                    if rule_path in listed_rules:
                        raise ValueError("rule listed by more than one completed request")
                    listed_rules.add(rule_path)
                    reason = found_problem(row, name, filename, new_rules, files_by_name, repo)
                    if reason is not None:
                        problems.append(reason + ": " + rule_path)
        except (ValueError, KeyError, TypeError) as err:
            problems.append("invalid search ledger (" + str(err) + "): " + name)
    if ledgers:
        listed_proofs = {name[:-5] + ".proof" for name in listed_rules}
        allowed = set(ledgers) | listed_rules | listed_proofs
        for path in sorted(files_by_name.keys() - allowed):
            problems.append("unlisted rule or proof in search-ledger PR: " + path)
    if not new_rules and not problems:
        if not ledgers:
            problems.append("no new or improved rule file")
        elif len(ledgers) != len(files):
            problems.append("ledger-only completion cannot change unrelated rule or proof files")
    for name in sorted(new_rules):
        proof = name[:-len(".json")] + ".proof"
        if proof not in present:
            problems.append("rule without .proof in this pull request: " + name)
    return problems


def check_problems(repo, sha):
    """Return the reasons why the checks of the commit are not all green (empty list: fine)."""
    problems = []
    runs = gh_api_pages("repos/" + repo + "/commits/" + sha + "/check-runs?filter=latest", "check_runs")
    seen = {}
    for run in runs:
        name = run["name"]
        if run["status"] != "completed":
            problems.append("check run still " + run["status"] + ": " + name)
        elif run["conclusion"] not in OK_CONCLUSIONS:
            problems.append("check run " + name + ": " + str(run["conclusion"]))
        if run["status"] == "completed" and run["conclusion"] == "success":
            seen[name] = True
    for name in REQUIRED_CHECKS:
        if name not in seen:
            problems.append("required check missing or not successful: " + name)
    if problems:
        return problems
    status = gh_api("repos/" + repo + "/commits/" + sha + "/status")
    if status["statuses"] and status["state"] != "success":
        problems.append("commit status: " + status["state"])
    return problems


def decide(repo, pr, authors):
    """Return the list of reasons not to merge (empty list: merge)."""
    problems = []
    if pr["state"] != "open":
        problems.append("not open")
    if pr.get("draft"):
        problems.append("draft")
    if pr["base"]["ref"] != BASE_BRANCH:
        problems.append("base is " + pr["base"]["ref"])
    head_repo = pr["head"]["repo"]
    if head_repo is None or head_repo["full_name"] != repo:
        problems.append("branch is not in this repository")
    if pr["user"]["login"] not in authors:
        problems.append("author " + pr["user"]["login"] + " not in AUTO_MERGE_AUTHORS")
    for label in pr.get("labels", []):
        if label["name"] == OPT_OUT_LABEL:
            problems.append("label " + OPT_OUT_LABEL)
    if problems:
        return problems
    files = gh_api_pages("repos/" + repo + "/pulls/" + str(pr["number"]) + "/files")
    if len(files) >= 3000:
        return ["too many files to list completely"]
    try:
        problems.extend(file_problems(files, repo))
    except (RuntimeError, ValueError, KeyError) as err:
        return ["could not compare the rule files with main: " + str(err)]
    if problems:
        return problems
    problems.extend(check_problems(repo, pr["head"]["sha"]))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "jukzi/cubature_atlas"))
    parser.add_argument("--sha", help="head commit of the pull request")
    parser.add_argument("--pr", type=int, help="number of the pull request")
    parser.add_argument("--all-open", action="store_true", help="check all open pull requests targeting " + BASE_BRANCH)
    parser.add_argument("--dry-run", action="store_true", help="only print the decision")
    parser.add_argument("--merged-file", help="append the number of every merged pull request to this file")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="parallel API workers for eligibility checks")
    args = parser.parse_args(argv)
    authors = set(a.strip() for a in os.environ.get("AUTO_MERGE_AUTHORS", "jukzi").split(",") if a.strip())

    prs = {}
    if args.pr:
        prs[args.pr] = gh_api("repos/" + args.repo + "/pulls/" + str(args.pr))
    if args.sha:
        for pr in gh_api("repos/" + args.repo + "/commits/" + args.sha + "/pulls"):
            if pr["state"] == "open" and pr["head"]["sha"] == args.sha:
                prs[pr["number"]] = pr
    if args.all_open:
        for pr in gh_api_pages("repos/" + args.repo + "/pulls?state=open&base=" + BASE_BRANCH):
            if pr["state"] == "open":
                prs[pr["number"]] = pr
    if not prs:
        print("no open pull request found")
        return 0

    ordered_numbers = sorted(prs)
    to_check = []
    skipped_moved = {}
    for number in ordered_numbers:
        pr = prs[number]
        if args.sha and pr["head"]["sha"] != args.sha:
            skipped_moved[number] = pr["head"]["sha"]
        else:
            to_check.append(number)

    decisions = {}
    workers = max(1, min(args.jobs, len(to_check)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {number: pool.submit(decide, args.repo, prs[number], authors) for number in to_check}
            for number in to_check:
                decisions[number] = futures[number].result()
    else:
        for number in to_check:
            decisions[number] = decide(args.repo, prs[number], authors)

    for number in ordered_numbers:
        if number in skipped_moved:
            print("#" + str(number) + ": head moved on to " + skipped_moved[number] + ", skipped")
            continue
        pr = prs[number]
        problems = decisions[number]
        if problems:
            print("#" + str(number) + ": not merged")
            for p in problems:
                print("  - " + p)
            continue
        if args.dry_run:
            print("#" + str(number) + ": would merge (dry run)")
            continue
        try:
            gh_api("repos/" + args.repo + "/pulls/" + str(number) + "/merge", method="PUT",
                   fields={"merge_method": "rebase", "sha": pr["head"]["sha"]})
        except RuntimeError as err:
            # A parallel run may have merged it already; a conflict needs a rebase by hand.
            print("#" + str(number) + ": merge refused: " + str(err))
            continue
        print("#" + str(number) + ": merged")
        if args.merged_file:
            with open(args.merged_file, "a", encoding="utf-8") as fh:
                fh.write(str(number) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
