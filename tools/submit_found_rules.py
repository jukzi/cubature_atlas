#!/usr/bin/env python3
"""Publish new Atlas rule JSONs in same-domain PRs of at most 10 rules.

Never check out or modify tracked files. Stale untracked rules can be
removed from the search tree with a recoverable local snapshot.

Requires Git and an authenticated GitHub CLI (gh). Run from the checkout.
The private index and persistent submission receipts live under Git's common
directory, never in the checked-out files.
"""
import argparse
import hashlib
import math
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

from rule_paths import ATLAS_FOLDERS, family_directory, path_identity


RULE = re.compile(
    r"^rules/(?:literature/[1-4]d/[A-Za-z0-9_.-]+/(?:sym|asym|interpolation)/[A-Za-z0-9_.-]+|literature/[1-4]d/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/(?:sym|asym)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/boundary_collocated/[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/"
    r"(CA-(?:C1|T2|C2|T3|C3|P3|S2|B3|H3|Q3|Y3|K3|W3|B2|C4|T4|B4|S3|E1|E2|E3|E4)-\d{2,}-\d+-(?:PI|PO|NI|NO)-[A-Za-z0-9]+(?:-[a-z])?)\.json$"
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
    file_signature: tuple | None = None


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
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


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
        key = rule_key(path)
        if (rule.get("degree"), rule.get("points")) != key[2:4] or ("quality" in rule and rule["quality"] != key[4]):
            raise ValueError("rule degree, count or quality disagrees with filename")
        if not isinstance(rule.get("nodes"), list) or not rule["nodes"] or len(rule["nodes"]) != key[3]:
            raise ValueError("incomplete nodes")
        return Snapshot(path, content, before.st_mtime_ns, signature(before))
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
    match = re.fullmatch(r"d(\d+)", str(symmetry)) if domain in ("disk", "plane_gauss") else None
    return bool(match and int(match.group(1)) >= 2 and int(match.group(1)) % 2 == 0)


SYMMETRIC_FAMILIES = frozenset((
    "minimal_fully_symmetric", "symmetric_equal_weights", "symmetric_theoretical_weights",
    "symmetric_embedded", "symmetric_interpolation", "symmetric_pointcount_for_degree_n_PO",
    "symmetric_pointcount_for_degree_n_NI", "symmetric_pointcount_for_degree_n_NO",
    "boundary_collocated", "boundary_collocated_recursive",
))
EMBEDDED_FAMILIES = frozenset(("embedded", "symmetric_embedded"))


def count_for(rule, family, count):
    """The actual cost of a paired rule includes its lower-only evaluations."""
    if family in EMBEDDED_FAMILIES:
        info = rule.get("embedding", {})
        extra = info.get("extra_nodes", [])
        if info.get("status") != "found" or not isinstance(extra, list):
            raise ValueError("incomplete embedded rule")
        return count + len(extra)
    return count


def is_full_support(rule, family, domain):
    # A packed, certified main rule has a CI-checked symmetry field and
    # family. A local proposal is unpacked by checked_local: measure its
    # actual symmetry rather than trusting its provisional metadata.
    if "weights" not in rule and (family in SYMMETRIC_FAMILIES or full_symmetry(domain, rule.get("symmetry"))):
        return True
    # Axial symmetry cannot be inferred merely from a group order such as g8.
    # Fall back conservatively if numerical dependencies are unavailable.
    try:
        from atlas_symmetry import best_symmetric_rule
        from rule_io import unpack_rule
        internal = rule if "weights" in rule else unpack_rule(rule)
        return best_symmetric_rule(internal)
    except (ImportError, ValueError, KeyError, TypeError, ArithmeticError):
        return False


def may_clean(target, other):
    """Only exact-degree comparisons authorize removing a local file."""
    family, domain, degree, count, quality = target
    f, d, p, n, q = other
    if (d, p) != (domain, degree):
        return False
    if f == family and q == quality:
        # Embedded node count is its union cost, checked on the actual data.
        return family in EMBEDDED_FAMILIES or n < count
    signed_cap = ((quality in ("NI", "NO", "PO") and q == "PI")
                  or (quality == "NO" and q == "PO"))
    return (signed_cap and n <= count
            and family in ("minimal_pointcount_for_degree_n_"+quality,
                           "symmetric_pointcount_for_degree_n_"+quality))


def cleanup_dominates(target, target_rule, other, other_rule):
    if not may_clean(target, other):
        return False
    family, domain, _, count, quality = target
    f, _, _, n, q = other
    if f == family and q == quality:
        try:
            return count_for(other_rule, f, n) < count_for(target_rule, family, count)
        except (ValueError, KeyError, TypeError):
            return False
    # NI/NO symmetric families have an independent geometry requirement.
    # PO is subject to the atlas's documented global PI point-saving cap.
    if quality in ("NI", "NO") and family.startswith("symmetric_pointcount_for_degree_n_"):
        return is_full_support(other_rule, f, domain)
    return True


def checked_local(item, root=None):
    """Check a possible local winner from immutable bytes, not a live path.

    Submission itself still relies on CI. Cleanup is stricter: a malformed
    or numerically invalid local proposal cannot authorize deleting another.
    """
    try:
        import numpy as np
        import build_atlas as atlas
        from rule_io import unpack_rule
        rule = unpack_rule(json.loads(item.content))
        family, domain, degree, count, quality = rule_key(item.path)
        if (family not in ATLAS_FOLDERS or rule.get("origin") != "found"
                or rule.get("quality") != quality or rule.get("dimension") != atlas.DIM[domain]
                or len(rule["nodes"]) != count):
            return None
        tag = PurePosixPath(item.path).stem.split("-")[5]
        # Read current metadata rather than hard-coding the historical NI/NO
        # tags. A synthetic isolated policy test may omit the family folder.
        if root is not None:
            metadata = family_directory(Path(root)/"rules", family)/"family.json"
            if metadata.is_file():
                meta = json.loads(metadata.read_text(encoding="utf8"))
                if meta.get("id") != family or meta.get("tag") != tag:
                    return None
        # The stock builder performs the complete numerical, family and
        # quality check without requiring an interval proof.
        record = dict(rule, _path=item.path)
        if atlas._check_rule_data(family, tag, quality, domain, record,
                                  PurePosixPath(item.path).name, require_proof=False):
            return None
        x = np.asarray(rule["nodes"], float)
        if not math.isfinite(record["_res"]) or len(np.unique(x, axis=0)) != count:
            return None
        if family in SYMMETRIC_FAMILIES and not atlas.best_symmetric_rule(rule):
            return None
        return rule
    except (ImportError, OSError, ValueError, KeyError, TypeError, ArithmeticError):
        return None


class LocalCatalog:
    def __init__(self, snapshots, root=None):
        self.root = root
        self.rows = {}
        self.checked = {}
        for item in snapshots:
            key = rule_key(item.path)
            self.rows.setdefault((key[1], key[2]), []).append((key, item))
        for rows in self.rows.values():
            rows.sort(key=lambda row: (row[0][3], row[1].path))

    def winner(self, target, target_rule):
        key = rule_key(target.path)
        best = None
        best_cost = math.inf
        for other, item in self.rows.get((key[1], key[2]), ()):
            if item.path == target.path or not may_clean(key, other):
                continue
            if item.path not in self.checked:
                self.checked[item.path] = checked_local(item, self.root)
            rule = self.checked[item.path]
            if rule is not None and cleanup_dominates(key, target_rule, other, rule):
                if key[0] not in EMBEDDED_FAMILIES:
                    return item
                cost = count_for(rule, other[0], other[3])
                if cost < best_cost:
                    best, best_cost = item, cost
        return best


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
                if (matches and isinstance(rule.get("nodes"), list) and len(rule["nodes"]) == count
                        and rule.get("status") == "proven"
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

    def cleanup_winner(self, item, target_rule):
        target = rule_key(item.path)
        for key, path in self.rows:
            if not may_clean(target, key):
                continue
            rule = self.verified(path, key)
            if rule is not None and cleanup_dominates(target, target_rule, key, rule):
                return path
        return None

    def dominates(self, path, captured_rule=None):
        target = rule_key(path)
        family, domain, degree, count, quality = target
        if family in ("embedded", "symmetric_embedded"):
            # A different upper degree is not a substitute for the requested
            # pair. Compare distinct evaluations including lower-only nodes.
            try:
                value = captured_rule if captured_rule is not None else json.loads((Path(self.root) / path).read_text(encoding="utf8"))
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
            if quality in ("NI", "NO") and family.startswith("symmetric_pointcount_for_degree_n_"):
                signed_cap = signed_cap and is_full_support(rule, f, d)
            if same_family or best_pi or signed_cap or uniform or (best_sym and is_full_support(rule, f, d)):
                return other
        return None


def actual_receipt(record):
    # Previous versions recorded a mere dominance skip as "submitted".
    # Reconsider these harmless observations, but never resubmit a real PR.
    return not isinstance(record, dict) or set(record) != {"dominated_by"}


def collect(root, state, remote, head, pending_paths, include_modified, base):
    paths = git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", "rules"))
    paths |= git_paths(git(root, "diff", "-z", "--name-only", "--no-renames", "--diff-filter=AM", "HEAD", "--", "rules"))
    selected = []
    eligible = []
    protected = []
    stale = []
    observed = {}
    catalog = ProvenCatalog(root, base, remote)
    skipped = {"submitted": 0, "open_pr": 0, "main": 0, "modified": 0, "dominated": 0}
    for path in sorted(paths):
        if not RULE.fullmatch(path):
            continue
        if path in state["submitted"] and actual_receipt(state["submitted"][path]):
            skipped["submitted"] += 1
            protected.append(path)
            continue
        if path in pending_paths:
            skipped["open_pr"] += 1
            print(f"Skipping {path}: already in PR #{pending_paths[path]}.")
            observed[path] = {"existing_pr": pending_paths[path]}
            protected.append(path)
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
            # Hash captured bytes; a worker may already be replacing the path.
            oid = output(git(root, "hash-object", "--stdin", data=item.content))
            if oid != remote.get(path):
                eligible.append(item)
    # Already submitted/open candidates can still provide a checked smaller
    # local start. Only read their snapshots if an eligible same-degree file
    # might actually be dominated; old receipts otherwise remain O(1).
    by_degree = {}
    for item in eligible:
        key = rule_key(item.path)
        by_degree.setdefault((key[1], key[2]), []).append(key)
    local = list(eligible)
    for path in protected:
        key = rule_key(path)
        if key and any(may_clean(target, key) for target in by_degree.get((key[1], key[2]), ())):
            item = snapshot(root, path)
            if item is not None:
                local.append(item)
    local_catalog = LocalCatalog(local, root)
    for item in eligible:
        rule = json.loads(item.content)
        better = catalog.cleanup_winner(item, rule)
        winner = None if better else local_catalog.winner(item, rule)
        if better or winner:
            skipped["dominated"] += 1
            name = better or winner.path
            print(f"Skipping {item.path}: dominated by {'proven' if better else 'local checked'} {name}.")
            stale.append((item, winner, name))
            continue
        # Keep the older, broader proven-dominance submission policy (e.g.
        # an already proven higher degree), but do not delete those files.
        better = catalog.dominates(item.path, rule)
        if better is not None:
            skipped["dominated"] += 1
            print(f"Skipping {item.path}: dominated by proven {better} (file retained).")
            continue
        selected.append(item)
    return selected, skipped, observed, stale


def unchanged(root, item):
    path = root / item.path
    try:
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or path.resolve() != path.absolute()
                or signature(before) != item.file_signature):
            return False
        data = path.read_bytes()
        return data == item.content and signature(path.lstat()) == item.file_signature
    except OSError:
        return False


def tracked_now(root, path):
    return bool(git(root, "ls-files", "-z", "--cached", "--", path).stdout)


def remove_stale(root, item, winner, better, directory, state, remote, head, pending, dry_run):
    """Remove only an unchanged, unsubmitted, untracked Atlas proposal.

    Quarantine by atomic rename so an in-place writer racing our checks
    can never lose its bytes. If a replacement wins that race, restore it
    without overwriting anything; otherwise keep the recoverable copy.
    """
    path = item.path
    rule = json.loads(item.content)
    key = rule_key(path)
    if (key[0] not in ATLAS_FOLDERS or path.startswith("rules/literature/")
            or rule.get("origin") != "found" or rule.get("locked")
            or path in head or path in remote or path in pending
            or (path in state["submitted"] and actual_receipt(state["submitted"][path]))
            or tracked_now(root, path)):
        print(f"Retaining {path}: protected, tracked or already submitted.")
        return False
    if not unchanged(root, item) or (winner is not None and not unchanged(root, winner)):
        print(f"Retaining {path}: candidate or local winner changed during submission.")
        return False
    if dry_run:
        print(f"Would remove stale {path} (better {better}).")
        return False
    recovery = directory / "stale-rules"
    recovery.mkdir(exist_ok=True)
    slot = Path(tempfile.mkdtemp(prefix="rule-", dir=recovery))
    saved = slot / PurePosixPath(path).name
    target = root / path
    try:
        # Atomic within the worktree filesystem. EXDEV or a Windows open
        # handle is a safe retention, not a reason to unlink the file.
        os.replace(target, saved)
    except OSError as error:
        slot.rmdir()
        print(f"Retaining {path}: {error}.")
        return False
    # Rename itself can change ctime. Check every other signature component
    # plus exact bytes; a concurrent replacement or newly staged path is
    # restored with an exclusive hard link, never an overwriting rename.
    try:
        same = (signature(saved.lstat())[:-1] == item.file_signature[:-1]
                and saved.read_bytes() == item.content
                and not tracked_now(root, path)
                and (winner is None or unchanged(root, winner)))
    except (OSError, SubmissionError):
        same = False
    if not same:
        try:
            os.link(saved, target)
            saved.unlink()
            slot.rmdir()
            print(f"Retaining {path}: concurrent edit or staging detected.")
        except OSError:
            print(f"Concurrent edit preserved at {saved}; original path was not overwritten.", file=sys.stderr)
        return False
    # Keep the removed rule recoverable in the private Git directory. A
    # concurrent in-place writer still holding the old inode cannot lose data.
    try:
        (slot / "path.txt").write_text(path+"\n", encoding="utf-8")
    except OSError:
        # Even if the recovery note could not be written, the complete
        # original file remains safely available at the printed path.
        pass
    print(f"Removed stale {path} (better {better}); recoverable at {saved}.")
    return True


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
        selected, skipped, observed, stale = collect(root, state, remote, head, open_paths, args.include_modified, base)
        removed = sum(remove_stale(root, item, winner, better, directory, state, remote, head, open_paths, args.dry_run)
                      for item, winner, better in stale)
        # Also remember local copies that were submitted manually or merged
        # while this checkout was still searching. A later closed PR or a
        # deleted main rule must not resurrect the stale local copy.
        if observed and not args.dry_run:
            state["submitted"].update(observed)
            write_state(receipt, state)
        print(f"{len(selected)} new rules; skipped {skipped['submitted']} already submitted, "
              f"{skipped['open_pr']} in open PRs, {skipped['main']} already on remote main, "
              f"{skipped['modified']} existing tracked rules, {skipped['dominated']} dominated; "
              f"removed {removed} stale local rules.")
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
    parser.add_argument("--dry-run", action="store_true", help="Preview cleanup and PRs without deleting files or creating PRs.")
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
