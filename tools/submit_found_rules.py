#!/usr/bin/env python3
"""Publish new Atlas rule JSONs without changing the searching working tree.

Requires Git and an authenticated GitHub CLI (gh). Run from the checkout.
The private index and persistent submission receipts live under Git's common
directory, never in the checked-out files.
"""
import argparse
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


RULE = re.compile(
    r"^rules/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/"
    r"(CA-(?:C1|T2|C2|T3|C3|P3|S2|B3|W3|B2|C4|T4)-\d{2,}-\d+-(?:PI|PO|NI|NO)-[A-Za-z0-9]+(?:-[a-z])?)\.json$"
)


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
        family, domain, ident = match.groups()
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


def collect(root, state, remote, head, pending_paths, include_modified):
    paths = git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", "rules"))
    paths |= git_paths(git(root, "diff", "-z", "--name-only", "--no-renames", "--diff-filter=AM", "HEAD", "--", "rules"))
    selected = []
    observed = {}
    skipped = {"submitted": 0, "open_pr": 0, "main": 0, "modified": 0}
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
        selected, skipped, observed = collect(root, state, remote, head, open_paths, args.include_modified)
        # Also remember local copies that were submitted manually or merged
        # while this checkout was still searching. A later closed PR or a
        # deleted main rule must not resurrect the stale local copy.
        if observed and not args.dry_run:
            state["submitted"].update(observed)
            write_state(receipt, state)
        print(f"{len(selected)} new rules; skipped {skipped['submitted']} already submitted, "
              f"{skipped['open_pr']} in open PRs, {skipped['main']} already on remote main, "
              f"{skipped['modified']} existing tracked rules.")
        if not selected:
            return 0
        batches = [selected]
        if args.by_domain:
            batches = []
            domains = sorted({item.path.split("/")[2] for item in selected})
            for domain in domains:
                group = [item for item in selected if item.path.split("/")[2] == domain]
                group.sort(key=lambda item: (item.mtime_ns, item.path))
                for start in range(0, len(group), 10):
                    batches.append(group[start:start+10])
        for batch in batches:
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
    parser.add_argument("--dry-run", action="store_true", help="Preview the next PR without creating it.")
    parser.add_argument("--include-modified", action="store_true",
                        help="Also include edited tracked rules only if remote main has not changed them.")
    parser.add_argument("--by-domain", action="store_true",
                        help="Split the snapshot into separate same-domain PRs of at most 10 rules.")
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
