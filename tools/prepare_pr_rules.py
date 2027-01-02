"""Prepare proposed rule files on a pull request: fast numerical check, L2 weight minimisation, and interval proofs.

Usage:
    python tools/prepare_pr_rules.py --base origin/main [--jobs 0] [--report interval_proofs.json] [--summary summary.md] [--changed-list files.txt]

Flow for rule files added or modified against --base:
  1. Fast numerical check (tools/build_atlas.py --base <base> --changed --numerical-only).
     Fails immediately if any proposed rule does not satisfy the moment equations numerically or has invalid metadata.
  2. For each changed rule that does not already have a matching valid .proof file (with status "proven" and matching symmetry):
     - Minimise the L2 norm of its weights (tools/minimize_l2.py --write), unless it is a validated exact copy, a literature or Gauss rule, an interval rule, or has negative weights.
     - Keep the pre-minimisation file if minimisation would change the rule's quality (e.g. pulling a PO rule inside the domain).
  3. Prove changed rules with interval arithmetic (tools/verify_rigorous.py --strict); retain only byte-identical strict proofs from the trusted base for pure interpolation metadata updates.
  Published literature files stay read-only; CI may add proof and status/symmetry metadata for new literature rules, never change their numbers.
  4. Set symmetry and status "proven" on prepared rules (preserving exact decimal tokens so the proof checksum is unchanged) and run the full changed-rule check.
  5. Measure affordable interpolation metrics on the final proved nodes (the independent backfill handles larger cases), then optionally write the changed rule/proof paths to --changed-list.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from rule_io import _Number, content_sha, exact_content_sha, dumps_rule, smallest_first, unpack_rule
from rule_paths import family_directory, path_identity, relocated_rule_path, legacy_rule_path, equivalent_rule_paths, negative_name_variants, NEGATIVE_TAGS

RULE_OR_PROOF_RE = re.compile(r"^rules/(?:literature/[1-4]d/[A-Za-z0-9_.-]+/(?:sym|asym|interpolation)/[A-Za-z0-9_.-]+|literature/[1-4]d/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/(?:sym|asym)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|atlas/boundary_collocated/[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/[A-Za-z0-9_.-]+\.(json|proof)$")
STATUS_LINE_RE = re.compile(r'^ "status": .*?(,?)$', re.M)
AFTER_STATUS_ANCHOR_RE = re.compile(r'^( "(?:symmetry|quality)": .*,)$', re.M)


def changed_rule_files(base):
    """Sorted absolute paths of rule JSON files added or modified against base (including untracked files)."""
    paths = set()
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=AM", base, "--", "rules"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    for line in out.splitlines():
        if line.endswith(".json") and os.path.basename(line) != "family.json":
            paths.add(os.path.abspath(os.path.join(ROOT, line)))
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "rules"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    for line in untracked.splitlines():
        if line.endswith(".json") and os.path.basename(line) != "family.json":
            paths.add(os.path.abspath(os.path.join(ROOT, line)))
    return sorted(paths)


READ_ONLY_ROLES = ("literature", "gauss")


def family_id(rule_path):
    """Directory name of the family of a rule file."""
    try:
        return path_identity(os.path.relpath(rule_path, ROOT))[0]
    except ValueError:
        return None


def family_role(rule_path):
    """Return the role of the rule's family from rules/<family>/family.json."""
    family = family_id(rule_path)
    if family is None:
        return None
    fam_path = family_directory(Path(ROOT)/"rules", family) / "family.json"
    if not os.path.exists(fam_path):
        return None
    with open(fam_path, encoding="utf8") as fh:
        return json.load(fh).get("role")


def should_minimize(role, domain, quality, family=None):
    """True if tools/minimize_l2.py should be run on this rule."""
    if role in ("literature", "gauss"):
        return False
    if family in ("boundary_collocated", "boundary_collocated_recursive", "theoretical_weights", "interpolation", "embedded", "symmetric_interpolation", "symmetric_embedded"):
        # Interpolatory cubature preserves its selected unisolvent nodes.
        return False
    if family in ("equal_weights", "symmetric_equal_weights", "symmetric_theoretical_weights"):
        return False
    if domain in ("interval", "sphere", "ball", "shell", "disk", "torus", "cylinder", "cone", "tesseract", "pentatope", "hyperball", "sphere3", "line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"):
        return False        # the nodes of a sphere rule must stay on the sphere, tools/minimize_l2.py has no such constraint
    return quality in ("PI", "PO")


def read_rule_proof_status(rule_path):
    """Read metadata and check the matching proof with a single exact JSON parse.

    The proof hash still binds every original decimal token, and the same
    stored/existence/quality/status checks are required. No result is cached
    across calls: changes to files remain visible.
    """
    proof_path = os.path.splitext(rule_path)[0] + ".proof"
    try:
        raw = Path(rule_path).read_text(encoding="utf8")
        data = unpack_rule(json.loads(raw, parse_float=_Number, parse_int=_Number))
        metadata = {k: data.get(k) for k in ("family","domain","quality","status","id")}
        if not os.path.exists(proof_path):
            return metadata, False
        sha = exact_content_sha(data)
        proof = json.loads(Path(proof_path).read_text(encoding="utf8"))
    except Exception:  # noqa: BLE001
        return None, False
    valid = (proof.get("sha") == sha and proof.get("ok_stored")
             and proof.get("ok_exist") and metadata["quality"] in ("PI","PO","NI","NO")
             and proof.get("exist", {}).get("quality_proved") == metadata["quality"]
             and metadata["status"] == "proven")
    return metadata, bool(valid)


def has_matching_proof(rule_path):
    """Stdlib-only check: True if rule_path has a matching valid .proof file and status 'proven'."""
    return read_rule_proof_status(rule_path)[1]


# Only exact, explicitly attributed copies of already-proven base rules may
# bypass L2 minimisation. Never trust a source file or sidecar from the PR.
# A missing source from these retired families is only historic provenance;
# it cannot confer exact-copy exemptions on a new or numerically changed rule.
RETIRED_SOURCE_FAMILIES = ("polyquad_wv", "fully_symmetric")
COPY_PROVENANCE_FIELDS = (
    "origin", "author", "source", "reference", "references", "license",
    "title", "citation", "doi", "copyright", "url",
)


def canonical_rule_path(path):
    """Require a canonical, repository-relative rule JSON path."""
    if not isinstance(path, str) or not re.fullmatch(RULE_OR_PROOF_RE, path):
        raise ValueError("copied_from must be a repository-relative rule JSON path")
    parts = path.split("/")
    if any(part in (".", "..") for part in parts) or not parts[-1].endswith(".json"):
        raise ValueError("copied_from must be a canonical rule JSON path")
    if not parts[-1].startswith("CA-"):
        raise ValueError("copied_from must name a rule, not family metadata")
    path_identity(path)
    return path


def base_file(base, path, *, aliases=True):
    """Read an immutable blob at the trusted comparison revision, not the worktree."""
    if base is None:
        raise ValueError("an explicit copy requires a trusted comparison revision")
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    command = ["git", "show", commit + ":" + path]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf8")
    if result.returncode and aliases:
        # A recorded source can refer to either side of the physical migration.
        for alternative in equivalent_rule_paths(path):
            if alternative == path:
                continue
            result = subprocess.run(["git", "show", commit + ":" + alternative], cwd=ROOT,
                                    capture_output=True, encoding="utf8")
            if result.returncode == 0:
                break
    result.check_returncode()
    return result.stdout


def base_rule_absent(base, path):
    """Distinguish a missing rule from an unreadable blob or invalid revision."""
    if base is None:
        raise ValueError("an explicit copy requires a trusted comparison revision")
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    candidates = equivalent_rule_paths(path)
    found = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", *candidates],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    return not any(f in candidates for f in found)


def exact_rule_core(raw):
    """Compare the original numeric tokens, not rounded floating-point values."""
    data = unpack_rule(json.loads(raw, parse_float=_Number, parse_int=_Number))
    core = [data[k] for k in ("domain", "degree", "quality", "nodes", "weights")]
    if not isinstance(core[1], _Number):
        raise ValueError("degree is not a JSON number")
    if any(not isinstance(v, _Number) for row in core[3] for v in row):
        raise ValueError("coordinates must be JSON numbers")
    if any(not isinstance(v, _Number) for v in core[4]):
        raise ValueError("weights must be JSON numbers")
    return core


def unchanged_proven_copy(rule_path, raw, target_path, base):
    """Allow metadata-only derived metrics on a previously admitted copy.

    Some historical sources were retired or had their provenance updated.
    A matching trusted base rule and its unchanged proof establish the prior
    admission; the PR must preserve every field and exact numeric token
    except interpolation and embedding.
    This does not admit a new copy, or bypass the target's strict proof.
    """
    try:
        prior_raw = base_file(base, target_path)
        prior_proof_raw = base_file(base, target_path[:-5] + ".proof")
        # Tag number tokens so neither changed precision nor a JSON string
        # containing the same token can compare equal.
        number = lambda token: ("number", token)
        prior = json.loads(prior_raw, parse_float=number, parse_int=number)
        current = json.loads(raw, parse_float=number, parse_int=number)
        prior.pop("interpolation", None)
        current.pop("interpolation", None)
        prior.pop("embedding", None)
        current.pop("embedding", None)
        if prior != current or not has_matching_proof(rule_path):
            return False
        return Path(rule_path).with_suffix(".proof").read_text(encoding="utf8") == prior_proof_raw
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return False



def negative_tag_rename_texts(raw, proof_raw, old_path, new_path):
    """The one authorized identity migration; preserve every other byte."""
    family, domain, old_name = path_identity(old_path)
    new_family, new_domain, new_name = path_identity(new_path)
    if ((family, domain) != (new_family, new_domain)
            or family not in NEGATIVE_TAGS
            or Path(old_path).parent != Path(new_path).parent
            or negative_name_variants(old_name, family) != (new_name, old_name)):
        raise ValueError("not a negative family tag rename")
    old_id, new_id = old_name[:-5], new_name[:-5]
    rule = json.loads(raw)
    proof = json.loads(proof_raw)
    if (rule.get("id") != old_id or rule.get("family") != family
            or rule.get("domain") != domain or rule.get("status") != "proven"
            or rule.get("quality") != NEGATIVE_TAGS[family][0]
            or proof.get("id") != old_id or proof.get("quality") != rule["quality"]
            or proof.get("sha") != content_sha(raw)
            or proof.get("ok_stored") is not True or proof.get("ok_exist") is not True
            or proof.get("exist", {}).get("quality_proved") != rule["quality"]):
        raise ValueError("source is not the matching proven negative rule")

    def rewrite(text, key, value, replacement):
        match = re.compile(r'(?m)^([ \t]*"' + key + r'"[ \t]*:[ \t]*)' + re.escape(json.dumps(value)))
        updated, count = match.subn(lambda m: m[1] + json.dumps(replacement), text)
        if count != 1:
            raise ValueError("expected exactly one " + key + " field")
        return updated

    new_raw = rewrite(raw, "id", old_id, new_id)
    new_proof = rewrite(proof_raw, "id", old_id, new_id)
    # Older proofs may still have the pre-directory-migration path.
    new_proof = rewrite(new_proof, "file", proof["file"], new_path)
    if content_sha(new_raw) != content_sha(raw) or exact_rule_core(new_raw) != exact_rule_core(raw):
        raise ValueError("rename changed mathematical data")
    return new_raw, new_proof


def trusted_negative_tag_rename(rule_path, base):
    """Trust only a literal old rule/proof pair at the comparison revision."""
    try:
        target = Path(rule_path)
        new_path = os.path.relpath(target, ROOT).replace(os.sep, "/")
        family, _, name = path_identity(new_path)
        variants = negative_name_variants(name, family)
        if len(variants) != 2 or name != variants[0]:
            return False
        old_path = str(Path(new_path).with_name(variants[1])).replace(os.sep, "/")
        if Path(ROOT, old_path).exists() or Path(ROOT, old_path).with_suffix(".proof").exists():
            return False
        try:
            base_file(base, new_path, aliases=False)
        except subprocess.CalledProcessError:
            pass
        else:
            return False
        old_raw = base_file(base, old_path, aliases=False)
        old_proof = base_file(base, old_path[:-5] + ".proof", aliases=False)
        raw, proof = negative_tag_rename_texts(old_raw, old_proof, old_path, new_path)
        return (target.read_text(encoding="utf8") == raw
                and target.with_suffix(".proof").read_text(encoding="utf8") == proof
                and has_matching_proof(target))
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return False


def interpolation_metadata_only(rule_path, base):
    """Reuse a trusted strict proof only for an actual valid metric change."""
    from add_interpolation import valid_metrics
    raw = Path(rule_path).read_text(encoding="utf8")
    target = os.path.relpath(rule_path, ROOT).replace(os.sep, "/")
    try:
        metrics = json.loads(raw).get("interpolation")
        if not valid_metrics(metrics):
            return False
        prior = json.loads(base_file(base, target))
        if prior.get("interpolation") == metrics:
            return False
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return False
    return unchanged_proven_copy(rule_path, raw, target, base)


def embedding_metadata_only(rule_path, base):
    """Reuse only an unchanged trusted upper proof, never a proof of the pair."""
    raw = Path(rule_path).read_text(encoding="utf8")
    target = os.path.relpath(rule_path, ROOT).replace(os.sep, "/")
    try:
        info = json.loads(raw).get("embedding")
        prior = json.loads(base_file(base, target))
        if not isinstance(info, dict) or prior.get("embedding") == info:
            return False
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return False
    return unchanged_proven_copy(rule_path, raw, target, base)


def certify_embeddings(paths, metadata_only=()):
    """Independently verify joint exactness; do not infer it from upper proof."""
    changed = []
    for path in paths:
        raw = Path(path).read_text(encoding="utf8")
        rule = json.loads(raw)
        info = rule.get("embedding")
        if not isinstance(info, dict) or info.get("status") != "found":
            continue
        claimed = (info.get("certificate") or {}).get("status") == "proven"
        required = rule.get("family") in ("embedded", "symmetric_embedded") or claimed
        if path in metadata_only and not required:
            # Backfill reports numerical evidence first. Bulk metadata PRs
            # never start thousands of expensive joint proofs implicitly.
            continue
        from embedding import replace_embedding_certificate
        from verify_embedding import certify
        result = certify(path, joint=True if required else None)
        # Numerical metadata may be useful even when shared-node existence
        # cannot yet be certified; only the dedicated family requires proof.
        if result.get("status") != "proven":
            if required:
                raise ValueError("%s: shared-node proof failed: %s" % (path, result.get("reason")))
            continue
        if result != info.get("certificate"):
            updated = replace_embedding_certificate(raw, result)
            if content_sha(raw) != content_sha(updated):
                raise ValueError("embedding edit changed upper rule core")
            Path(path).write_text(updated, encoding="utf8")
            changed.append(path)
        print("%s: shared-node embedding proven (%s)" % (path, result.get("mode")), flush=True)
    return changed


def validate_copied_rule(rule_path, base):
    """Return whether this is an explicit copy, or fail for an invalid declaration.

    The base sidecar is evidence of the source's admission to the atlas, not
    the target's proof. The normal strict proof and target family checks still
    run for the copy, and CI generates its own correctly named sidecar.
    """
    raw = Path(rule_path).read_text(encoding="utf8")
    target = json.loads(raw)
    if "copied_from" not in target:
        return False

    source_path = canonical_rule_path(target["copied_from"])
    target_path = os.path.relpath(rule_path, ROOT).replace(os.sep, "/")
    canonical_rule_path(target_path)
    if source_path == target_path:
        raise ValueError("a rule cannot declare itself as its copy source")

    # The target's own trusted upper proof and all its unchanged provenance
    # establish that this pre-existing copy was already admitted. The source
    # may since have edited its replay command or been replaced by a better
    # rule. A metadata-only backfill must not rewrite either historical
    # record, and new/changed copies still undergo the full validation below.
    if unchanged_proven_copy(rule_path, raw, target_path, base):
        return True
    try:
        source_raw = base_file(base, source_path)
    except subprocess.CalledProcessError:
        if (path_identity(source_path)[0] in RETIRED_SOURCE_FAMILIES
                and base_rule_absent(base, source_path)):
            # An absent retired source provides no evidence of exact copying.
            # Prepare and prove the target as an ordinary rule instead.
            return False
        raise
    source = json.loads(source_raw)
    proof = json.loads(base_file(base, source_path[:-5] + ".proof"))
    if source["id"] + ".json" not in negative_name_variants(source_path.rsplit("/", 1)[-1], path_identity(source_path)[0]) or source["family"] != path_identity(source_path)[0]:
        raise ValueError("copy source metadata does not match its path")
    if target["family"] == source["family"]:
        raise ValueError("a copy must belong to a different family")
    source_hash = content_sha(source_raw)
    if (source.get("status") != "proven" or proof.get("sha") != source_hash
            or proof.get("ok_stored") is not True or proof.get("ok_exist") is not True
            or proof.get("exist", {}).get("quality_proved") != source.get("quality")):
        raise ValueError("copy source is not proven with a matching base proof and quality")
    if content_sha(raw) != source_hash or exact_rule_core(raw) != exact_rule_core(source_raw):
        raise ValueError("copy differs from the source domain, degree, quality or exact nodes/weights")
    for key in ("dimension", "points") + COPY_PROVENANCE_FIELDS:
        if key in source and target.get(key) != source[key]:
            raise ValueError("copy must preserve source " + key)
    if source.get("method") and not str(target.get("method", "")).endswith(source["method"]):
        raise ValueError("copy must retain the source method as a suffix")
    if source.get("reproduce"):
        original = source["reproduce"]
        replay = target.get("reproduce", {})
        for key in original:
            if key == "command":
                command = replay.get(key, "")
                if command != original[key] and not command.startswith(original[key] + " && "):
                    raise ValueError("copy must retain the source reproduction command")
            elif replay.get(key) != original[key]:
                raise ValueError("copy must retain source reproduction " + key)
    return True


def copy_rule_text(source_raw, source_path, target_id, target_family):
    """Construct a proposed exact copy; callers choose the target ID and path.

    This helper only changes metadata and never writes files. CI independently
    validates the declaration against the base proof, even for hand-made copies.
    """
    canonical_rule_path(source_path)
    source = unpack_rule(json.loads(source_raw, parse_float=_Number, parse_int=_Number))
    old_method = source.get("method", "")
    source["id"] = target_id
    source["family"] = target_family
    source["copied_from"] = source_path
    source["method"] = "Exact copy of " + source_path + "; nodes and weights unchanged. " + old_method
    source["status"] = "proposed"
    if isinstance(source.get("embedding"), dict):
        source["embedding"] = dict(source["embedding"])
        source["embedding"].pop("certificate", None)
    new = dumps_rule(source)
    if content_sha(new) != content_sha(source_raw) or exact_rule_core(new) != exact_rule_core(source_raw):
        raise ValueError("copy changed the exact numeric data")
    return new


def is_proven_and_ready(rule_path):
    """True if rule_path already has a valid matching .proof file, status 'proven' and matching symmetry."""
    if not has_matching_proof(rule_path):
        return False
    from atlas_symmetry import rule_symmetry_key
    try:
        raw = Path(rule_path).read_text(encoding="utf8")
        data = unpack_rule(json.loads(raw))
    except Exception:  # noqa: BLE001
        return False
    if data.get("symmetry") != rule_symmetry_key(data):
        return False
    return True


def set_proven_status_text(text):
    """Return rule JSON text with status set to 'proven', preserving exact decimal tokens."""
    data = json.loads(text)
    if data.get("status") == "proven":
        return text
    line = ' "status": "proven"'
    if STATUS_LINE_RE.search(text):
        new = STATUS_LINE_RE.sub(lambda m: line + m.group(1), text, count=1)
    elif AFTER_STATUS_ANCHOR_RE.search(text):
        new = AFTER_STATUS_ANCHOR_RE.sub(lambda m: m.group(1) + "\n" + line + ",", text, count=1)
    else:
        raise ValueError("cannot find a field to place status after")
    if content_sha(new) != content_sha(text):
        raise ValueError("setting status changed the rule checksum")
    json.loads(new)
    return new


def finalize_rule_metadata(rule_path, *, new_literature=False):
    """Ensure symmetry matches the rule data and status is 'proven' without changing stored numbers."""
    if family_role(rule_path) in READ_ONLY_ROLES and not new_literature:
        return False
    from set_symmetry import symmetry_text
    text = Path(rule_path).read_text(encoding="utf8")
    try:
        new, _ = symmetry_text(text)
        new = set_proven_status_text(new)
    except ValueError:
        data = unpack_rule(json.loads(text, parse_float=_Number, parse_int=_Number))
        data["status"] = "proven"
        new = dumps_rule(data)
        if content_sha(new) != content_sha(text):
            raise ValueError("finalising rule metadata changed the rule checksum")
    if new_literature:
        before = unpack_rule(json.loads(text, parse_float=_Number, parse_int=_Number))
        after = unpack_rule(json.loads(new, parse_float=_Number, parse_int=_Number))
        for data in (before, after):
            data.pop("status", None)
            data.pop("symmetry", None)
        if before != after or exact_rule_core(text) != exact_rule_core(new):
            raise ValueError("finalising literature changed source data or provenance")
    if new != text:
        Path(rule_path).write_text(new, encoding="utf8", newline="\n")
        return True
    return False


def check_rule_quality_and_residual(rule_path, expected_quality):
    """Return (ok, message) checking that rule_path still satisfies moment equations and expected_quality."""
    import numpy as np
    import build_atlas
    data = unpack_rule(json.loads(Path(rule_path).read_text(encoding="utf8")))
    dom = data["domain"]
    n = data["degree"]
    X = np.array(data["nodes"], dtype=float)
    W = np.array(data["weights"], dtype=float)
    res = build_atlas.moment_residual(dom, n, X, W)
    marg = build_atlas.margin(dom, X)
    minw = float(W.min())
    q = build_atlas.quality(minw, marg)
    if res > build_atlas.RES_TOL:
        return False, "moment residual %.2e exceeds %.0e" % (res, build_atlas.RES_TOL)
    if q != expected_quality:
        return False, "quality changed from %s to %s" % (expected_quality, q)
    return True, "ok"


def minimize_rule_if_applicable(rule_path, time_limit=None, base=None):
    """Run tools/minimize_l2.py --write when applicable; restore original if quality or residual regresses."""
    rel = os.path.relpath(rule_path, ROOT)
    role = family_role(rule_path)
    data = unpack_rule(json.loads(Path(rule_path).read_text(encoding="utf8")))
    if "copied_from" in data and validate_copied_rule(rule_path, base):
        print("%s: skipping minimisation of validated exact copy" % rel, flush=True)
        return False
    domain = data.get("domain")
    quality = data.get("quality")
    family = data.get("family")
    if (data.get("embedding") or {}).get("status") == "found" or not should_minimize(role, domain, quality, family=family):
        print("%s: skipping minimisation (role=%s, family=%s, domain=%s, quality=%s)" % (rel, role, family, domain, quality), flush=True)
        return False
    before = Path(rule_path).read_text(encoding="utf8")
    cmd = [sys.executable, os.path.join(TOOLS, "minimize_l2.py"), rule_path, "--write"]
    if time_limit is not None:
        cmd.extend(["--time-limit", str(time_limit)])
    print("Minimising %s..." % rel, flush=True)
    # minimize_l2.py checks its own --time-limit only between iterations; on large cube rules (15,000 to
    # 44,000 nodes) a single iteration took hours and the job hit the 6-hour limit before the proof started.
    # A hard wall-clock limit keeps the original rule and goes on to the proof.
    wall = (3000.0 if time_limit is None else float(time_limit)) + 600.0
    try:
        res = subprocess.run(cmd, cwd=ROOT, timeout=wall)
    except subprocess.TimeoutExpired:
        print("%s: minimize_l2.py did not finish within %.0f s; keeping the original rule" % (rel, wall), flush=True)
        Path(rule_path).write_text(before, encoding="utf8", newline="\n")
        return False
    if res.returncode != 0:
        print("%s: minimize_l2.py exited with %d; restoring original rule" % (rel, res.returncode), flush=True)
        Path(rule_path).write_text(before, encoding="utf8", newline="\n")
        return False
    after = Path(rule_path).read_text(encoding="utf8")
    if after == before:
        return False
    ok, msg = check_rule_quality_and_residual(rule_path, quality)
    if not ok:
        print("%s: discarding minimised rule (%s); keeping original" % (rel, msg), flush=True)
        Path(rule_path).write_text(before, encoding="utf8", newline="\n")
        return False
    return True


def working_tree_rule_updates(new_literature=()):
    """Relative paths of rule/proof files modified or created in the working tree since HEAD."""
    paths = set()
    allowed = {os.path.relpath(f, ROOT).replace(os.sep, "/") for f in new_literature}
    allowed |= {f[:-5] + ".proof" for f in allowed if f.endswith(".json")}
    mod = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=AM", "--", "rules"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    new = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "rules"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    for line in mod.splitlines() + new.splitlines():
        if RULE_OR_PROOF_RE.match(line) and (line in allowed or family_role(os.path.join(ROOT, line)) not in READ_ONLY_ROLES):
            paths.add(line)
    return sorted(paths)



def is_new_literature(rule_path, base):
    """Only additions, not existing or relocated published files, may be prepared."""
    if family_role(rule_path) != "literature":
        return False
    path = os.path.relpath(rule_path, ROOT).replace(os.sep, "/")
    canonical_rule_path(path)
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    candidates = equivalent_rule_paths(path)
    # ls-tree also succeeds when a path is absent, unlike git show. Errors
    # therefore fail closed instead of being mistaken for a new file.
    found = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", *candidates],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    return not any(f in candidates for f in found)


def prepare_literature_from_report(report_path, paths):
    """Persist only the successful fresh strict results for explicitly new literature.

    This is called after verify_rigorous exits successfully. The report is
    produced by that same process, never read from a PR-supplied sidecar.
    """
    entries = json.loads(Path(report_path).read_text(encoding="utf8"))["rules"]
    by_path = {os.path.abspath(os.path.join(ROOT, e["file"])): e for e in entries}
    results = []
    for path in paths:
        raw = Path(path).read_text(encoding="utf8")
        data = unpack_rule(json.loads(raw))
        e = by_path.get(os.path.abspath(path))
        if (e is None or e.get("id") != data["id"] or e.get("sha") != content_sha(raw)
                or e.get("ok_stored") is not True or e.get("ok_exist") is not True
                or e.get("exist", {}).get("quality_proved") != data["quality"]):
            raise ValueError("no matching successful fresh strict proof for " + path)
        results.append((path, e))
    for path, e in results:
        Path(path).with_suffix(".proof").write_text(json.dumps(e, indent=1) + "\n", encoding="utf8", newline="\n")
        finalize_rule_metadata(path, new_literature=True)


def run_step(cmd):
    """Run a subprocess in ROOT and return its exit code."""
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="git revision to compare with (e.g. origin/main)")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes for verification and proofs (0 = auto)")
    ap.add_argument("--report", help="write interval proof report JSON to this path")
    ap.add_argument("--summary", help="append Markdown proof summary to this path")
    ap.add_argument("--changed-list", help="write working-tree modified/added rule and proof paths to this file")
    ap.add_argument("--minimize-time-limit", type=float, default=None, help="optional per-rule time limit in seconds for minimize_l2.py")
    ap.add_argument("--minimize-budget", type=float, default=5400.0,
                    help="total seconds for minimisation of all rules; later rules keep their original numbers (default: 5400)")
    ap.add_argument("--check-pending", action="store_true",
                    help="only check whether any changed rule is still missing a matching .proof (stdlib-only; prints pending=true/false)")
    args = ap.parse_args()

    files = smallest_first(changed_rule_files(args.base))
    renamed = {f for f in files if trusted_negative_tag_rename(f, args.base)}
    copies = set()
    for path in files:
        if path in renamed:
            continue
        try:
            if validate_copied_rule(path, args.base):
                copies.add(path)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            print("%s: invalid copy or rule data: %s" % (os.path.relpath(path, ROOT), exc), file=sys.stderr, flush=True)
            return 1
    if args.check_pending:
        pending = []
        for f in files:
            if not has_matching_proof(f):
                pending.append(os.path.relpath(f, ROOT))
                continue
            data = json.loads(Path(f).read_text(encoding="utf8"))
            if data.get("family") in ("embedded", "symmetric_embedded") and (data.get("embedding", {}).get("certificate", {}).get("status") != "proven"):
                pending.append(os.path.relpath(f, ROOT))
        if pending:
            for p in pending:
                print("pending proof: %s" % p, file=sys.stderr, flush=True)
            print("pending=true", flush=True)
        else:
            print("pending=false", flush=True)
        return 0

    if not files:
        print("no changed rule files against %s" % args.base, flush=True)
        if args.changed_list:
            Path(args.changed_list).write_text("", encoding="utf8")
        return 0

    # A pure interpolation metadata update keeps the exact previously proved
    # rule, status, every non-interpolation field and the identical sidecar.
    # The trusted main blob, not a proof supplied by the PR, is the evidence.
    metadata_only = [f for f in files if f in renamed or interpolation_metadata_only(f, args.base) or embedding_metadata_only(f, args.base)]
    proof_files = [f for f in files if f not in metadata_only]
    needs_prep = [f for f in proof_files if not is_proven_and_ready(f)]
    print("Changed rule files: %d (%d need preparation; %d retain exact trusted proofs)" %
          (len(files), len(needs_prep), len(metadata_only)), flush=True)

    # Step 1: fast numerical check on all changed rule files before any heavy work.
    print("Step 1/4: Fast numerical check...", flush=True)
    rc = run_step([
        sys.executable, os.path.join(TOOLS, "build_atlas.py"),
        "--base", args.base, "--changed", "--numerical-only", "--jobs", str(args.jobs),
    ])
    if rc != 0:
        print("Fast numerical check failed; skipping minimisation and interval proofs.", flush=True)
        return rc

    editable = [path for path in needs_prep if family_role(path) not in READ_ONLY_ROLES]
    def node_signature(raw):
        nodes = unpack_rule(json.loads(raw))["nodes"]
        return hashlib.sha256(json.dumps(nodes, separators=(",", ":")).encode("utf8")).digest()
    before_metrics = {}
    for path in editable:
        raw = Path(path).read_text(encoding="utf8")
        if json.loads(raw).get("interpolation") is not None:
            before_metrics[path] = node_signature(raw)
    new_literature = [path for path in needs_prep if is_new_literature(path, args.base)]

    # Step 2: minimise newly proposed / modified rules that are not yet proven.
    if editable:
        print("Step 2/4: Minimising %d rule(s)..." % len(editable), flush=True)
        started = time.time()
        for path in editable:
            if path in copies:
                print("%s: skipping minimisation of validated exact copy" % os.path.relpath(path, ROOT), flush=True)
                continue
            if time.time() - started > args.minimize_budget:
                print("%s: minimisation budget of %.0f s used up; keeping the original rule"
                      % (os.path.relpath(path, ROOT), args.minimize_budget), flush=True)
                continue
            minimize_rule_if_applicable(path, time_limit=args.minimize_time_limit, base=args.base)
    else:
        print("Step 2/4: No editable rules need minimisation.", flush=True)

    # Step 3: run interval proofs (and write .proof files when preparation was needed).
    print("Step 3/4: Running interval proofs...", flush=True)
    verify_cmd = [
        sys.executable, os.path.join(TOOLS, "verify_rigorous.py"),
        "--jobs", str(args.jobs), "--strict", "--fail-fast",
    ]
    if editable:
        verify_cmd.extend(["--update", "--read-only-literature"])
    # A fresh report is required for new literature even without --report.
    # Use a private, newly created report location; never consume stale data.
    report_tmp = tempfile.TemporaryDirectory() if new_literature else None
    report_path = str(Path(report_tmp.name) / "proofs.json") if report_tmp else args.report
    if report_path:
        verify_cmd.extend(["--report", report_path])
    if args.summary:
        verify_cmd.extend(["--summary", args.summary])
    # The Gauss product theorem is also applicable to a validated exact copy.
    # Prove the target's actual stored numbers anew, never reuse the source sidecar.
    gauss_files = [f for f in proof_files if family_id(f) == "gauss_legendre"]
    gauss_copies = [f for f in proof_files if f in copies and f not in gauss_files and
                    path_identity(json.loads(Path(f).read_text(encoding="utf8"))["copied_from"])[0] == "gauss_legendre"]
    general_files = [f for f in proof_files if f not in gauss_files and f not in gauss_copies]
    if gauss_files:
        rc = run_step([sys.executable, os.path.join(TOOLS, "verify_gauss_rules.py"), "--strict", "--jobs", str(args.jobs)] + gauss_files)
        if rc != 0:
            print("Interval proof of the Gauss rules failed; no files will be committed.", flush=True)
            return rc
    # Original Gauss files remain read-only. Only editable copies needing
    # preparation get a fresh sidecar; already-proven copies are rechecked
    # without rewriting their existing proof.
    for save, paths in (
        (True, [f for f in gauss_copies if f in editable]),
        (False, [f for f in gauss_copies if f not in editable]),
    ):
        if not paths:
            continue
        cmd = [sys.executable, os.path.join(TOOLS, "verify_gauss_rules.py"), "--strict",
               "--jobs", str(args.jobs), "--exact-copies-base", args.base]
        if save:
            cmd.append("--save")
        rc = run_step(cmd + paths)
        if rc != 0:
            print("Interval proof of the exact Gauss copies failed; no files will be committed.", flush=True)
            return rc
    if general_files:
        verify_cmd.extend(general_files)
        rc = run_step(verify_cmd)
        if report_tmp and args.report and Path(report_path).is_file():
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report_path, args.report)
        if rc != 0:
            print("Interval proof failed; no files will be committed.", flush=True)
            return rc

    if new_literature:
        try:
            prepare_literature_from_report(report_path, new_literature)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print("Cannot prepare new literature: " + str(exc), file=sys.stderr, flush=True)
            return 1
    if report_tmp:
        report_tmp.cleanup()
    if metadata_only:
        print("Reused %d unchanged successful proofs from the comparison revision." % len(metadata_only), flush=True)
        if args.report:
            report = Path(args.report)
            result = json.loads(report.read_text(encoding="utf8")) if report.is_file() else {"tool": "tools/prepare_pr_rules.py", "rules": []}
            result["rules"].extend(json.loads(Path(f).with_suffix(".proof").read_text(encoding="utf8")) for f in metadata_only)
            result["reused_metadata_only"] = [os.path.relpath(f, ROOT) for f in metadata_only]
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
        if args.summary:
            with open(args.summary, "a", encoding="utf8") as summary:
                summary.write("\nRetained %d strict proofs from the comparison revision (metadata-only edits or validated negative-tag renames).\n" % len(metadata_only))

    # Scan affordable newly proven rules. The full stock scan is deliberately
    # a separate resumable operation: do not make high-degree rule CI wait for
    # a large dense lower-degree solve.
    for path in editable:
        finalize_rule_metadata(path)
    scan_targets = [f for f in proof_files if has_matching_proof(f) and not
                    json.loads(Path(f).read_text(encoding="utf8")).get("embedding")]
    if scan_targets:
        try:
            subprocess.run([sys.executable, os.path.join(TOOLS, "add_embedding.py"),
                            "--seconds", "8", "--max-work", "2e7"] + scan_targets,
                           cwd=ROOT, timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired):
            print("Embedding scan deferred to the independent backfill.", flush=True)

    # The upper proof now exists. Verify any proposed lower weights on the
    # same exact upper nodes before publishing Embedded filter membership.
    try:
        embedding_updates = certify_embeddings([f for f in files if f not in renamed], metadata_only)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("Shared-node embedding verification failed: " + str(exc), file=sys.stderr, flush=True)
        return 1

    # Step 4: finalise metadata (symmetry and status 'proven') and run the full changed-rule check.
    if needs_prep or embedding_updates:
        print("Step 4/4: Finalising metadata and running full check on changed rules...", flush=True)
        rc = run_step([
            sys.executable, os.path.join(TOOLS, "build_atlas.py"),
            "--base", args.base, "--changed", "--jobs", str(args.jobs),
        ])
        if rc != 0:
            return rc
    else:
        print("Step 4/4: All changed rules already finalised.", flush=True)

    # Derive numerical reconstruction metrics from the final proved numbers.
    # Keep the ordinary rule CI fast; the separate backfill handles costly cases.
    from add_interpolation import valid_metrics, replace_interpolation
    for path, before_nodes in before_metrics.items():
        raw = Path(path).read_text(encoding="utf8")
        if node_signature(raw) != before_nodes:
            # The minimizer can move nodes. Never retain a condition measured
            # on a different node set, even if computing the new one is costly.
            updated = replace_interpolation(raw, None)
            if content_sha(updated) != content_sha(raw):
                raise ValueError('interpolation edit changed proved rule core')
            Path(path).write_text(updated, encoding="utf8")
    metric_targets = [f for f in proof_files if has_matching_proof(f) and not
                      valid_metrics(json.loads(Path(f).read_text(encoding="utf8")).get("interpolation"))]
    if metric_targets:
        cmd = [sys.executable, os.path.join(TOOLS, "add_interpolation.py"),
               "--max-work", "2e9", "--seconds", "75"] + metric_targets
        try:
            subprocess.run(cmd, cwd=ROOT, timeout=100, check=False)
        except (OSError, subprocess.TimeoutExpired):
            print("Interpolation calculation deferred to the independent backfill.", flush=True)
    if args.changed_list:
        updates = working_tree_rule_updates(new_literature + metric_targets + embedding_updates + scan_targets)
        Path(args.changed_list).write_text("\n".join(updates) + ("\n" if updates else ""), encoding="utf8")
        print("Updated/created files for commit: %d" % len(updates), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
