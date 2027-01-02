"""Read and write atlas rule JSON with one coordinate-and-weight row per node.

The file format has no separate weights array.  In Python the numerical tools
can continue to work with separate arrays returned by ``unpack_rule``.
"""
import hashlib
import json
from pathlib import Path


class _Number(str):
    """An original JSON number, kept as a token rather than rounded to float."""


def unpack_rule(data):
    if 'weights' in data:
        raise ValueError('rule files must contain combined node and weight rows')
    rows = data['nodes']
    dim = int(data['dimension']) if 'dimension' in data else (len(rows[0]) - 1 if rows else 0)
    if not isinstance(rows, list) or not all(isinstance(row, list) and len(row) == dim + 1 for row in rows):
        raise ValueError('each node must contain %d coordinates and a weight' % dim)
    result = dict(data)
    result['nodes'] = [row[:-1] for row in rows]
    result['weights'] = [row[-1] for row in rows]
    return result


def load_rule(path, **kwargs):
    return unpack_rule(json.loads(Path(path).read_text(encoding='utf8'), **kwargs))


def pack_rule(rule):
    """Return the file representation of an internal rule or candidate."""
    nodes, weights = rule['nodes'], rule['weights']
    if len(nodes) != len(weights):
        raise ValueError('nodes and weights have different lengths')
    result = dict(rule)
    result['nodes'] = [list(row) + [weight] for row, weight in zip(nodes, weights)]
    del result['weights']
    return result


def _compact(value):
    if isinstance(value, _Number):
        return str(value)
    if isinstance(value, list):
        return '[' + ', '.join(_compact(x) for x in value) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(json.dumps(k, ensure_ascii=False) + ': ' + _compact(v) for k, v in value.items()) + '}'
    return json.dumps(value, ensure_ascii=False)


def with_symmetry(rule):
    """Rule with the field "symmetry" set to the key of the symmetry group of its nodes and weights
    (tools/atlas_symmetry.py); placed after "quality" when the field is new."""
    if 'domain' not in rule or not rule.get('nodes'):
        return rule
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from atlas_symmetry import rule_symmetry_key
    key = rule_symmetry_key({'domain': rule['domain'], 'nodes': rule['nodes'], 'weights': rule['weights']})
    if 'symmetry' in rule:
        return dict(rule, symmetry=key)
    out = {}
    for k, v in rule.items():
        out[k] = v
        if k == 'quality':
            out['symmetry'] = key
    if 'symmetry' not in out:
        out['symmetry'] = key
    return out


def dumps_rule(rule):
    """Serialize an internal rule with separate node and weight arrays."""
    nodes, weights = rule['nodes'], rule['weights']
    if len(nodes) != len(weights):
        raise ValueError('nodes and weights have different lengths')
    dim = int(rule['dimension']) if 'dimension' in rule else (len(nodes[0]) if nodes else 0)
    if any(len(row) != dim for row in nodes):
        raise ValueError('wrong node dimension')
    rule = with_symmetry(rule)
    items = []
    for key, value in rule.items():
        if key == 'weights':
            continue
        if key == 'nodes':
            rows = [list(row) + [weight] for row, weight in zip(nodes, weights)]
            value_text = '[\n' + ',\n'.join('  ' + _compact(row) for row in rows) + '\n ]'
        else:
            value_text = _compact(value)
        items.append(' ' + json.dumps(key, ensure_ascii=False) + ': ' + value_text)
    return '{\n' + ',\n'.join(items) + '\n}\n'


def write_rule(path, rule):
    Path(path).write_text(dumps_rule(rule), encoding='utf8')


def content_sha(text):
    """Hash the exact stored decimal values in the existing proof canonical form."""
    data = unpack_rule(json.loads(text, parse_float=_Number, parse_int=_Number))
    return exact_content_sha(data)


def exact_content_sha(data):
    """Hash unpacked rule data parsed with exact decimal tokens (strings)."""
    core = {key: data.get(key) for key in ('domain', 'degree', 'quality', 'nodes', 'weights')}
    # A projective proof is bound to the exact witness as well as the decimals.
    # Its coefficients are tagged strings ('q:...'), so numeric-token parsing
    # cannot confuse a malformed numeric coefficient with a valid one.
    if 'projective_sphere_witness' in data:
        core['projective_sphere_witness'] = data['projective_sphere_witness']
    # New algebraic certificates are bound together with the numerical input.
    # Existing rules keep their original hashes. Preserve the JSON token type
    # (a number must not collide with a string in a declarative witness).
    if 'gaussian_sign_orbit_witness' in data:
        def ordered(value):
            if isinstance(value, dict):
                return {k: ordered(value[k]) for k in sorted(value)}
            if isinstance(value, list):
                return [ordered(v) for v in value]
            return value
        core['gaussian_sign_orbit_witness'] = _compact(ordered(data['gaussian_sign_orbit_witness']))
    blob = json.dumps(core, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf8')).hexdigest()[:16]


def points_of(path):
    """Number of nodes of a rule file, from its name CA-<domain>-<degree>-<points>-... (0 if unknown)."""
    import os
    import re
    m = re.match(r"CA-[A-Z0-9]+-\d+-(\d+)-", os.path.basename(str(path)))
    return int(m.group(1)) if m else 0


def smallest_first(files):
    """Rule files with the fewest nodes first, whatever the domain, so that cheap rules fail fast before long proofs start."""
    return sorted(files, key=lambda f: (points_of(f), str(f)))
