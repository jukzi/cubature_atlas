#!/usr/bin/env python3
"""Publish new Atlas rule JSONs in same-domain PRs of at most 10 rules.

Never change the searching working tree.

Requires Git and an authenticated GitHub CLI (gh). Run from the checkout.
The private index and persistent submission receipts live under Git's common
directory, never in the checked-out files.
"""
import argparse
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile

from rule_paths import path_identity


RULE = re.compile(
    r"^rules/(?:literature/[1-4]d/[A-Za-z0-9_.-]+/(?:sym|asym|interpolation)/[A-Za-z0-9_.-]+|literature/[1-4]d/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/(?:sym|asym)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/boundary_collocated/[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/"
    r"(CA-(?:C1|T2|C2|T3|C3|P3|S2|B3|H3|Q3|Y3|K3|W3|B2|C4|T4|B4|S3)-\d{2,}-\d+-(?:PI|PO|NI|NO)-[A-Za-z0-9]+(?:-[a-z])?)\.json$"
)


MAX_RULES_PER_PR = 10


class SubmissionError(RuntimeError):
    pass


def command(args, cwd=None, *, data=None, index=None, check=True):
    env = dict(os.environ)
    env.pop("GIT_INDEX_FILE", None)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    result = subprocess.run(args, cwd=cwd, env=env, input=data, capture_output=True)
    if check and result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise SubmissionError(f"{' '.join(args)}: {message or result.returncode}")
    return result


def git(root, *args, data=None, index=None, check=True):
    return command(["git", *args], root, data=data, index=index, check=check)


def output(result):
    return result.stdout.decode("utf-8", errors="replace").strip()


def gh(root, *args, data=None):
    return output(command(["gh", *args], root, data=data))


@dataclass(frozen=True)
class Snapshot:
    path: str
    content: bytes
    mtime_ns: int


def root_directory():
    return Path(output(git(None, "rev-parse", "--show-toplevel"))).resolve()


def git_common_dir(root):
    path = Path(output(git(root, "rev-parse", "--git-common-dir")))
    return (root / path).resolve()


@contextmanager
def locked(directory):
    """Serialize submitters, while never taking the search/index lock."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise SubmissionError("Another rule submission is running.") from error
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise SubmissionError("Another rule submission is running.") from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def read_state(path):
    if not path.exists():
        return {"submitted": {}, "pending": None}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state.get("submitted"), dict) or "pending" not in state:
        raise SubmissionError(f"Invalid submission receipt: {path}")
    return state


def write_state(path, state):
    # Atomic replacement also makes retry after an interrupted push safe.
    fd, name = tempfile.mkstemp(prefix="receipts-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=2, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def git_paths(result):
    return {os.fsdecode(p) for p in result.stdout.split(b"\0") if p}


def tree_files(root, ref):
    files = {}
    for entry in git(root, "ls-tree", "-r", "-z", ref, "--", "rules").stdout.split(b"\0"):
        if entry:
            info, path = entry.split(b"\t", 1)
            mode, kind, oid = info.split()
            if kind == b"blob":
                files[os.fsdecode(path)] = oid.decode("ascii")
    return files


def repository_name(root, override):
    if override is not None:
        return override
    remote = output(git(root, "remote", "get-url", "origin"))
    match = re.fullmatch(r"(?:https?://github\.com/|ssh://git@github\.com/|git@github\.com:)([^/]+/[^/]+?)(?:\.git)?/?", remote)
    if not match:
        raise SubmissionError("origin is not a github.com repository; supply --repo OWNER/REPO explicitly.")
    return match.group(1)


def pr_rule_paths(root, repo, number):
    names = gh(root, "api", "--paginate", f"repos/{repo}/pulls/{number}/files?per_page=100",
               "--jq", ".[].filename")
    return [path for path in names.splitlines() if RULE.fullmatch(path)]


def open_pr_paths(root, repo):
    prs = json.loads(gh(root, "pr", "list", "--repo", repo, "--state", "open", "--base", "main",
                        "--limit", "1000", "--json", "number"))
    if len(prs) >= 1000:
        raise SubmissionError("Too many open PRs to check safely.")
    paths = {}
    for pr in prs:
        number = pr["number"]
        for path in pr_rule_paths(root, repo, number):
            paths[path] = number
    return paths


def signature(st):
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def snapshot(root, path):
    match = RULE.fullmatch(path)
    if not match:
        return None
    target = root.joinpath(*PurePosixPath(path).parts)
    try:
        # Never follow a symlink outside the checkout.
        before = target.lstat()
        if not stat.S_ISREG(before.st_mode) or target.resolve() != target.absolute():
            return None
        content = target.read_bytes()
        after = target.lstat()
        if signature(before) != signature(after) or len(content) != before.st_size:
            raise ValueError("file is still changing")
        rule = json.loads(content)
        if not isinstance(rule, dict):
            raise ValueError("not a JSON object")
        family, domain, filename = path_identity(path)
        ident = PurePosixPath(filename).stem
        if family == "fully_symmetric":
            print(f"Skipping {path}: retired family; use minimal_fully_symmetric (file retained).")
            return None
        if (rule.get("id"), rule.get("family"), rule.get("domain")) != (ident, family, domain):
            raise ValueError("rule metadata does not match path")
        if rule.get("origin") == "literature":
            return None
        if family in ("boundary_collocated", "boundary_collocated_recursive"):
            method = str(rule.get("method", ""))
            replay = rule.get("reproduce") or {}
            command_line = str(replay.get("command", "")) if isinstance(replay, dict) else ""
            if (re.match(r"^\d+x\d+(?:x\d+)? tensor-product Gauss-Lobatto rule", method, re.I)
                    or re.search(r"(?:^|\s)--tensor(?:\s|$)", command_line)):
                print(f"Skipping {path}: retired Lobatto tensor-product fallback (file retained).")
                return None
        if not isinstance(rule.get("nodes"), list) or not rule["nodes"] or len(rule["nodes"]) != rule.get("points"):
            raise ValueError("incomplete nodes")
        return Snapshot(path, content, before.st_mtime_ns)
    except (OSError, ValueError, UnicodeError) as error:
        print(f"Skipping {path}: {error} (retry on next run).", file=sys.stderr)
        return None


def rule_key(path):
    match = RULE.fullmatch(path)
    if not match:
        return None
    try:
        family, domain, filename = path_identity(path)
    except ValueError:
        return None
    ident = PurePosixPath(filename).stem
    _, _, degree, points, quality, *_ = ident.split("-")
    return family, domain, int(degree), int(points), quality


def full_symmetry(domain, symmetry):
    if symmetry == "full":
        return True
    # The disk Best symmetric convention is D2 or a stronger even D_k.
    match = re.fullmatch(r"d(\d+)", str(symmetry)) if domain == "disk" else None
    return bool(match and int(match.group(1)) >= 2 and int(match.group(1)) % 2 == 0)


def rule_checksum(raw):
    # Match tools/rule_io.content_sha without importing repository code: the
    # script can be run from a stale checkout while inspecting remote main.
    data = json.loads(raw, parse_float=str, parse_int=str)
    rows = data["nodes"]
    if "weights" in data or not rows:
        raise ValueError("invalid packed rule")
    dim = int(data.get("dimension", len(rows[0])-1))
    if any(not isinstance(row, list) or len(row) != dim+1 for row in rows):
        raise ValueError("invalid packed rule dimension")
    core = {key: data.get(key) for key in ("domain", "degree", "quality")}
    core["nodes"] = [row[:-1] for row in rows]
    core["weights"] = [row[-1] for row in rows]
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class ProvenCatalog:
    """Only use matching certified rule files from immutable remote main."""

    def __init__(self, root, base, remote):
        self.root, self.base = root, base
        self.rows = []
        self.checked = {}
        for path in remote:
            key = rule_key(path)
            if key and path[:-5]+".proof" in remote:
                self.rows.append((key, path))
        self.rows.sort(key=lambda row: (row[0][3], -row[0][2], row[1]))

    def verified(self, path, key):
        if path not in self.checked:
            family, domain, degree, count, quality = key
            try:
                raw = git(self.root, "show", f"{self.base}:{path}").stdout
                rule = json.loads(raw)
                proof = json.loads(git(self.root, "show", f"{self.base}:{path[:-5]}.proof").stdout)
                ident = PurePosixPath(path).stem
                matches = (rule.get("id"), rule.get("family"), rule.get("domain"),
                           rule.get("degree"), rule.get("points"), rule.get("quality")) == (
                               ident, family, domain, degree, count, quality)
                if (matches and rule.get("status") == "proven"
                        and proof.get("id") == ident and proof.get("quality") == quality
                        and proof.get("sha") == rule_checksum(raw)
                        and proof.get("ok_stored") is True and proof.get("ok_exist") is True
                        and proof.get("exist", {}).get("quality_proved") == quality):
                    self.checked[path] = rule
                else:
                    self.checked[path] = None
            except (ValueError, KeyError, TypeError):
                self.checked[path] = None
        return self.checked[path]

    def dominates(self, path):
        target = rule_key(path)
        family, domain, degree, count, quality = target
        if family in ("embedded", "symmetric_embedded"):
            # A different upper degree is not a substitute for the requested
            # pair. Compare distinct evaluations including lower-only nodes.
            try:
                value = json.loads((Path(self.root) / path).read_text(encoding="utf8"))
                info = value["embedding"]
                target_cost = count+len(info.get("extra_nodes", [])), info["points"]
            except (OSError, ValueError, KeyError, TypeError):
                return None
            for key, other in self.rows:
                f, d, n, N, q = key
                if (f,d,n,q) != (family,domain,degree,quality) or N > target_cost[0]:
                    continue
                rule = self.verified(other, key)
                if rule and rule.get("embedding", {}).get("status") == "found":
                    info = rule["embedding"]
                    if (N+len(info.get("extra_nodes", [])), info["points"]) < target_cost:
                        return other
            return None
        for key, other in self.rows:
            f, d, n, N, q = key
            if d != domain or n < degree or N > count:
                continue
            strict = N < count or n > degree
            signed_cap = ((quality in ("PO", "NI") and q == "PI")
                          or (quality == "NO" and q in ("PI", "PO")))
            same_family = f == family and q == quality and strict
            best_pi = family == "minimal_pointcount_for_degree_n_PI" and q == "PI" and strict
            best_sym = family == "minimal_fully_symmetric" and q == "PI" and strict
            uniform = (family in ("theoretical_weights", "equal_weights") and d == "sphere"
                       and f in ("theoretical_weights", "equal_weights") and q == "PI" and strict)
            if not (same_family or best_pi or best_sym or signed_cap or uniform):
                continue
            rule = self.verified(other, key)
            if rule is None:
                continue
            # A symmetric signed rule competes with symmetric supports. An
            # asymmetric PI can be smaller and still not supply this family.
            # Keep the separately documented global PO saving policy intact.
            full = full_symmetry(d, rule.get("symmetry")) or f in (
                "minimal_fully_symmetric", "symmetric_equal_weights",
                "symmetric_theoretical_weights", "symmetric_embedded",
                "symmetric_interpolation", "symmetric_pointcount_for_degree_n_PO",
                "symmetric_pointcount_for_degree_n_NI", "symmetric_pointcount_for_degree_n_NO")
            if quality in ("NI", "NO") and family.startswith("symmetric_pointcount_for_degree_n_"):
                signed_cap = signed_cap and full
            if same_family or best_pi or signed_cap or uniform or (best_sym and full_symmetry(d, rule.get("symmetry"))):
                return other
        return None


def collect(root, state, remote, head, pending_paths, include_modified, base):
    paths = git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", "rules"))
    paths |= git_paths(git(root, "diff", "-z", "--name-only", "--no-renames", "--diff-filter=AM", "HEAD", "--", "rules"))
    selected = []
    observed = {}
    catalog = ProvenCatalog(root, base, remote)
    skipped = {"submitted": 0, "open_pr": 0, "main": 0, "modified": 0, "dominated": 0}
    for path in sorted(paths):
        if not RULE.fullmatch(path):
            continue
        if path in state["submitted"]:
            skipped["submitted"] += 1
            continue
        if path in pending_paths:
            skipped["open_pr"] += 1
            print(f"Skipping {path}: already in PR #{pending_paths[path]}.")
            observed[path] = {"existing_pr": pending_paths[path]}
            continue
        if path in remote and (not include_modified or remote[path] != head.get(path)):
            skipped["main"] += 1
            if path not in head:
                observed[path] = {"main_blob": remote[path]}
            continue
        if path in head and not include_modified:
            skipped["modified"] += 1
            continue
        item = snapshot(root, path)
        if item is not None:
            # Hash the captured bytes, not a path that searches could overwrite.
            oid = output(git(root, "hash-object", "--stdin", data=item.content))
            if oid != remote.get(path):
                better = catalog.dominates(path)
                if better is not None:
                    skipped["dominated"] += 1
                    observed[path] = {"dominated_by": better}
                    print(f"Skipping {path}: dominated by proven {better}.")
                    continue
                selected.append(item)
    return selected, skipped, observed


def remote_head(root, branch):
    ref = "refs/heads/" + branch
    text = output(git(root, "ls-remote", "--heads", "origin", ref))
    return text.split()[0] if text else None


def free_branch(root, ident):
    # A flat reference is essential: a pre-existing branch named "search"
    # cannot coexist with "search/CA-...".
    stem = "search-" + ident
    suffix = 1
    while True:
        branch = stem if suffix == 1 else f"{stem}-{suffix}"
        ref = "refs/heads/" + branch
        local = output(git(root, "for-each-ref", "--format=%(refname)", ref))
        remote = output(git(root, "ls-remote", "--heads", "origin", ref, ref+"/*"))
        if not local and not remote:
            return branch
        suffix += 1


def make_commit(root, directory, base, branch, title, snapshots):
    # Alternate index: no checkout, stash, reset, or git add on the main index.
    with tempfile.TemporaryDirectory(prefix="index-", dir=directory) as tmp:
        index = Path(tmp) / "index"
        git(root, "read-tree", base, index=index)
        records = []
        blobs = {}
        for item in snapshots:
            oid = output(git(root, "hash-object", "-w", "--stdin", data=item.content))
            blobs[item.path] = oid
            records.append(f"100644 {oid}\t{item.path}".encode("utf-8") + b"\0")
        git(root, "update-index", "-z", "--index-info", data=b"".join(records), index=index)
        tree = output(git(root, "write-tree", index=index))
        commit = output(git(root, "commit-tree", tree, "-p", base, "-m", title))
    changed = git_paths(git(root, "diff-tree", "-r", "-z", "--no-commit-id", "--name-only", base, commit))
    if changed != set(blobs):
        raise SubmissionError("Private index diff differs from the planned rule files; not pushing.")
    git(root, "update-ref", "refs/heads/" + branch, commit, "")
    return commit, blobs


def finish_pending(root, repo, path, state):
    """Idempotently complete a push/PR interrupted before its receipt was saved."""
    pending = state["pending"]
    branch, commit = pending["branch"], pending["commit"]
    records = json.loads(gh(root, "pr", "list", "--repo", repo, "--base", "main",
                            "--head", branch, "--state", "all", "--limit", "10",
                            "--json", "url,headRefName"))
    matches = [r for r in records if r["headRefName"] == branch]
    if matches:
        url = matches[0]["url"]
    else:
        existing = remote_head(root, branch)
        if existing and existing != commit:
            raise SubmissionError(f"Remote {branch} changed unexpectedly; not force-pushing.")
        if not existing:
            git(root, "push", "origin", f"{commit}:refs/heads/{branch}")
        files = sorted(pending["blobs"])
        listed = "\n".join(f"- {p}" for p in files)
        if len(listed) > 50000:
            listed = "\n".join(f"- {p}" for p in files[:200]) + "\n- … (see Files changed)"
        body = (f"Submit {len(files)} newly found rule JSON(s) from a stable snapshot. "
                "Normal atlas CI must independently check and prove them.\n\n" + listed)
        url = gh(root, "pr", "create", "--repo", repo, "--base", "main", "--head", branch,
                 "--title", pending["title"], "--body-file", "-", data=body.encode("utf-8"))
        if not url.startswith("https://"):
            raise SubmissionError(f"Could not confirm PR URL: {url}")
    for name, oid in pending["blobs"].items():
        state["submitted"][name] = {"blob": oid, "branch": branch, "pr": url}
    state["pending"] = None
    write_state(path, state)
    print(f"Submitted {len(pending['blobs'])} rules: {url}")
    return url


def submission_batches(snapshots):
    """Stable same-domain batches, oldest to newest, with a hard PR size cap."""
    groups = {}
    for item in snapshots:
        domain = rule_key(item.path)[1]
        groups.setdefault(domain, []).append(item)
    for domain in sorted(groups):
        group = sorted(groups[domain], key=lambda item: (item.mtime_ns, item.path))
        for start in range(0, len(group), MAX_RULES_PER_PR):
            yield group[start:start + MAX_RULES_PER_PR]


def execute(args):
    root = root_directory()
    repo = repository_name(root, args.repo)
    directory = git_common_dir(root) / "atlas-rule-submissions"
    receipt = directory / "receipts.json"
    with locked(directory):
        state = read_state(receipt)
        if state["pending"] is not None:
            if args.dry_run:
                print(f"Previous submission pending: {state['pending']['branch']} (run without --dry-run to resume).")
                return 0
            # A pre-upgrade in-flight batch may already have been pushed or
            # even created as a PR whose response was lost. Resume it unchanged
            # exactly once rather than potentially resubmit its files.
            pending = state["pending"]
            domains = {path_identity(name)[1] for name in pending["blobs"]}
            if len(pending["blobs"]) > MAX_RULES_PER_PR or len(domains) > 1:
                print("Resuming a legacy in-flight submission unchanged; "
                      "new PR batches will be same-domain and at most 10 rules.")
            finish_pending(root, repo, receipt, state)
        for number in args.remember_pr:
            for name in pr_rule_paths(root, repo, number):
                state["submitted"].setdefault(name, {"existing_pr": number})
            print(f"Remembered rule paths from PR #{number}.")
        if args.remember_pr and not args.dry_run:
            write_state(receipt, state)
        # Fetch only main; do not merge it into the active search checkout.
        git(root, "fetch", "--no-tags", "--no-write-fetch-head", "origin", "+refs/heads/main:refs/remotes/origin/main")
        base = output(git(root, "rev-parse", "refs/remotes/origin/main"))
        remote, head = tree_files(root, base), tree_files(root, "HEAD")
        open_paths = open_pr_paths(root, repo)
        selected, skipped, observed = collect(root, state, remote, head, open_paths, args.include_modified, base)
        # Also remember local copies that were submitted manually or merged
        # while this checkout was still searching. A later closed PR or a
        # deleted main rule must not resurrect the stale local copy.
        if observed and not args.dry_run:
            state["submitted"].update(observed)
            write_state(receipt, state)
        print(f"{len(selected)} new rules; skipped {skipped['submitted']} already submitted, "
              f"{skipped['open_pr']} in open PRs, {skipped['main']} already on remote main, "
              f"{skipped['modified']} existing tracked rules, {skipped['dominated']} proven-dominated.")
        if not selected:
            return 0
        for batch in submission_batches(selected):
            latest = max(batch, key=lambda rule: (rule.mtime_ns, rule.path))
            ident = PurePosixPath(latest.path).stem
            branch = free_branch(root, ident)
            title = f"Search: {ident}" + (f" and {len(batch)-1} other rules" if len(batch) > 1 else "")
            print(f"Branch: {branch}\n" + "\n".join(rule.path for rule in batch))
            if args.dry_run:
                continue
            commit, blobs = make_commit(root, directory, base, branch, title, batch)
            state["pending"] = {"branch": branch, "commit": commit, "title": title, "blobs": blobs}
            write_state(receipt, state)
            finish_pending(root, repo, receipt, state)
        if args.dry_run:
            print("Dry run: no commit, push or PR.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview all planned PRs without creating them.")
    parser.add_argument("--include-modified", action="store_true",
                        help="Also include edited tracked rules only if remote main has not changed them.")
    parser.add_argument("--by-domain", action="store_true",
                        help="Compatibility option; same-domain PRs of at most 10 rules are now the default.")
    parser.add_argument("--remember-pr", action="append", type=int, default=[], metavar="NUMBER",
                        help="Remember paths from an older PR, including closed ones; repeat as needed.")
    parser.add_argument("--repo", help="Override GitHub OWNER/REPO (default: origin).")
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (SubmissionError, OSError, ValueError, KeyError) as error:
        print(f"Rule submission stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
