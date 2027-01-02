#!/usr/bin/env python3
"""Backfill numerical degree-(d−2) companions for existing proved rules.

Example: python tools/add_embedding.py --domain triangle --report embedding.jsonl
Preview without writes: add --dry-run. Use --seconds for a soft batch limit,
--retry-unavailable to retry skipped cases, or --apply-report FILE to write
previously measured entries only after checking their exact proof core hash.
Use --certify in a separate bounded pass to seek a joint shared-node
certificate for found companions; unavailable proofs are reported separately.

No node or upper weight is changed. The stored SHA and original decimal
bytes are preserved; the new metadata is not a joint interval proof. Every
proper-subset companion is independently checked against the stock moments.
The algorithm searches for small supports, not certified global minima.
"""
from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
import tempfile
import time

from embedding import compute, exact_json, replace_embedding, replace_embedding_certificate, validate
from add_interpolation import atomic_write, proved_rule
from build_atlas import DIM
from rule_io import content_sha, points_of


def _certify(path, raw):
    """Run the joint verifier on an exact temporary copy, never on a mutation
    of the shared checkout. A certificate is accepted only if it binds both
    exact decimal weight vectors and its upper-proof dependency, if any.
    """
    try:
        from verify_embedding import certify, valid_certificate
        with tempfile.TemporaryDirectory(prefix='atlas-embedding-') as tmp:
            probe = Path(tmp)/path.name
            probe.write_bytes(raw.encode('utf-8'))
            probe.with_suffix('.proof').write_bytes(path.with_suffix('.proof').read_bytes())
            result = certify(probe,joint=True)
            if result.get('status') == 'proven':
                updated = replace_embedding_certificate(raw,result)
                probe.write_bytes(updated.encode('utf-8'))
                if valid_certificate(json.loads(updated),path=probe):
                    return updated,result
                return raw,dict(status='unavailable',proved=False,reason='certificate did not bind exact pair input')
            return raw,result
    except (ImportError,OSError,ValueError,TypeError,ArithmeticError,MemoryError) as error:
        return raw,dict(status='unavailable',proved=False,reason=str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='*', type=Path, help='explicit rule JSONs (defaults to all in repository)')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='repository root')
    parser.add_argument('--domain', nargs='+', choices=sorted(DIM))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--force', action='store_true', help='recompute existing results')
    parser.add_argument('--retry-unavailable', action='store_true', help='also retry previously unavailable rules')
    parser.add_argument('--limit', type=int, help='maximum number of attempted rules')
    parser.add_argument('--seconds',type=float,help='soft deadline, checked between rules')
    parser.add_argument('--memory-mib',type=float,help='optional smaller workspace limit')
    parser.add_argument('--max-work',type=float,help='optional smaller factorization work budget; retry later')
    parser.add_argument('--trials',type=int,default=4,help='LP objectives and further deletion trial budget')
    parser.add_argument('--report',type=Path,help='append JSONL results (including exact upper core hash)')
    parser.add_argument('--apply-report',type=Path,help='apply matching measured records instead of recomputing')
    parser.add_argument('--certify',action='store_true',help='attempt joint shared-node certificate on found companions')
    args = parser.parse_args(argv)
    if any(v is not None and v <= 0 for v in (args.limit,args.seconds,args.memory_mib,args.max_work,args.trials)):
        parser.error('limits must be positive')
    if args.report and args.report.suffix != '.jsonl':
        parser.error('--report requires a .jsonl extension')
    if args.apply_report and args.files:
        parser.error('use either explicit files or --apply-report')
    root = args.root.resolve()
    known = {}
    if args.apply_report:
        with args.apply_report.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    entry = json.loads(line,parse_float=Decimal)
                    if isinstance(entry.get('embedding'), dict) and isinstance(entry.get('core_sha'), str):
                        known[entry['path']] = entry
                except (ValueError, KeyError, TypeError, AttributeError):
                    # Partial final line from an interruption is safe to ignore.
                    continue
        files = [root / path for path in known]
    else:
        files = args.files or list((root/'rules').rglob('CA-*.json'))
    files = sorted(set(files),key=lambda path:(points_of(path),str(path)))
    if args.report:
        args.report.touch(exist_ok=True)
    counters = dict(found=0,no_reduction=0,unavailable=0,not_applicable=0,existing=0,invalid=0,certified=0,proof_unavailable=0)
    attempted = 0
    deadline = time.monotonic() + args.seconds if args.seconds else float('inf')
    # Exact copies can be measured once per run; hash ties include all
    # coordinates, weights, domain, grade and quality, not just node count.
    cache = {}
    budget = None if args.memory_mib is None else int(args.memory_mib * 2**20)

    def record(path, status, **fields):
        if args.report:
            with args.report.open('a', encoding='utf-8') as stream:
                stream.write(exact_json(dict(path=path,status=status,**fields))+'\n')

    try:
        for path in files:
            if time.monotonic() >= deadline:
                print('Time budget reached; rerun to resume.',flush=True)
                break
            rel = path.resolve().relative_to(root).as_posix() if path.resolve().is_relative_to(root) else path.resolve().as_posix()
            try:
                if path.is_symlink() or not path.is_file() or not path.name.startswith('CA-'):
                    raise ValueError('not a regular rule file')
                original = path.read_bytes()
                raw = original.decode('utf-8')
                data = json.loads(raw)
                nc = data.get('family')=='newton_cotes' and data.get('domain')=='interval'
                # Preserve all high-precision signed interval weights for
                # the special exact companion path and its validation.
                if nc:
                    data = json.loads(raw,parse_float=Decimal)
                if args.domain and data.get('domain') not in args.domain:
                    continue
                existing = False
                if not args.force and isinstance(data.get('embedding'), dict):
                    status = data['embedding'].get('status')
                    if status in ('found','no_reduction','unavailable','not_applicable'):
                        if (status != 'unavailable' or not args.retry_unavailable) and not validate(data):
                            if args.certify and status == 'found':
                                from verify_embedding import valid_certificate
                                if not valid_certificate(data,path=path):
                                    # Existing lower weights may contain more precision than
                                    # Python floats. Certify the unmodified raw embedding.
                                    existing = True
                                else:
                                    counters['existing'] += 1
                                    continue
                            else:
                                counters['existing'] += 1
                                continue
                if args.limit and attempted >= args.limit:
                    break
                attempted += 1
                t0 = time.monotonic()
                data, _ = proved_rule(path, raw)
                if nc:
                    data = json.loads(raw,parse_float=Decimal)
                core = content_sha(raw)
                if existing:
                    # Even a non-NC literature companion may have more
                    # digits than float64. Reports must preserve them too.
                    result = json.loads(raw,parse_float=Decimal)['embedding']
                    updated = raw
                else:
                    if args.apply_report:
                        entry = known[rel]
                        if entry['core_sha'] != core:
                            raise ValueError('known embedding belongs to different upper coordinates/weights; recompute')
                        # Reports only supply numerical data, never trusted proof claims;
                        # run --certify to independently re-prove an imported pair.
                        result = dict(entry['embedding'])
                        result.pop('certificate',None)
                    else:
                        result = cache.get(core)
                        if result is None:
                            result = compute(data, budget=budget, max_work=args.max_work, trials=args.trials,
                                         trusted_interpolation=True)
                            # Do not let a temporary RAM shortage suppress a later retry.
                            if result['status'] != 'unavailable':
                                cache[core] = result
                    updated = replace_embedding(raw,result)
                proof_record = {}
                if args.certify and result['status'] == 'found':
                    updated,proof = _certify(path,updated)
                    proof_record['certificate_status'] = proof.get('status','unavailable')
                    if proof_record['certificate_status'] == 'proven':
                        counters['certified'] += 1
                        result = json.loads(updated,parse_float=Decimal)['embedding']
                    else:
                        counters['proof_unavailable'] += 1
                        proof_record['certificate_reason'] = proof.get('reason','shared-node proof unavailable')
                        if existing and (result.get('certificate') or {}).get('status') == 'proven':
                            # Only an obsolete claim is revoked, never the numerical data
                            # or either decimal weight vector. New failures are report-only.
                            updated = replace_embedding_certificate(updated,dict(status='unavailable',proved=False))
                            result = json.loads(updated,parse_float=Decimal)['embedding']
                if content_sha(updated) != core:
                    raise ValueError('upper proof hash changed')
                # Compare the exact decimal number values, not the
                # rounded floats of a signed high-order formula.
                new_data = json.loads(updated,parse_float=Decimal) if nc else json.loads(updated)
                expected = json.loads(exact_json(result),parse_float=Decimal) if nc else json.loads(exact_json(result))
                if new_data.get('embedding') != expected:
                    raise ValueError('metadata roundtrip failed')
                errors = validate(new_data)
                if errors:
                    raise ValueError('; '.join(errors))
                if not args.dry_run and updated != raw:
                    atomic_write(path,original,updated.encode('utf-8'))
                status = result['status']
                counters[status] += 1
                seconds = time.monotonic()-t0
                text = str(result.get('points','—'))
                reason = result.get('reason','')
                proof_text = ' joint='+proof_record['certificate_status'] if proof_record else ''
                print(f'{path.name}: {status} {text} ({seconds:.2f}s) {reason}{proof_text}',flush=True)
                record(rel,status,embedding=result,core_sha=core,id=data['id'],domain=data['domain'],
                       degree=data['degree'],points=data['points'],seconds=seconds,**proof_record)
            except (OSError,ValueError,KeyError,TypeError,ArithmeticError,IndexError) as error:
                print(f'{path.name}: invalid: {error}',flush=True)
                counters['invalid'] += 1
                record(rel,'invalid',reason=str(error))
    except KeyboardInterrupt:
        print('Interrupted; saved entries are retained.',flush=True)
        return 130
    print(', '.join(f'{v} {k}' for k,v in counters.items()),flush=True)
    return int(bool(counters['invalid'] or counters['unavailable'] or counters['proof_unavailable']))


if __name__ == '__main__':
    raise SystemExit(main())
