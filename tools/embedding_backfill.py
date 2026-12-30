#!/usr/bin/env python3
"""Pack/apply measured embedding metadata, without running any interval proofs.

The known-data file binds the exact upper-rule decimal hash and the bytes of
its successful proof sidecar. A claimed joint certificate is only retained
if it binds the packed lower weights and the current upper proof. The normal
PR CI independently recertifies claims. Numerical/unavailable results are
not exact-pair claims. Existing coordinates, weights, other metadata and
proof files may not be changed by this tool.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tempfile

from add_interpolation import atomic_write, proved_rule
from embedding import _field_span, replace_embedding, replace_embedding_certificate, validate
from rule_io import content_sha
from verify_embedding import valid_certificate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWN = ROOT/'tools/embedding_known.jsonl.gz'
DOMAINS = ('interval','triangle','square','disk','sphere','torus','tetra','cube',
           'pyramid','prism','cone','cylinder','shell','ball','sphere3',
           'tesseract','pentatope','hyperball')
STATUSES = ('not_applicable','unavailable','no_reduction','found')
FIELDS = ('status','degree','points','quality','weights','extra_nodes','certificate')


def compact(value):
    return json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(',',':'))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_path(root,name):
    if not isinstance(name,str) or '\\' in name:
        raise ValueError('invalid report path')
    rel = PurePosixPath(name)
    if (rel.is_absolute() or not rel.parts or rel.parts[0]!='rules' or '..' in rel.parts
            or not rel.name.startswith('CA-') or rel.suffix!='.json' or str(rel)!=name):
        raise ValueError('expected canonical rule path')
    path = root.joinpath(*rel.parts)
    if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
            or path.with_suffix('.proof').is_symlink()):
        raise ValueError('unsafe rule/proof path')
    return path


def read_rows(path,partial=False):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError:
                if not partial or line.endswith('\n'):
                    raise
                # Interrupted append at the end of a measurement log.
                break


def stripped(info):
    """Keep stable mathematical data, not machine-specific diagnostics."""
    if not isinstance(info,dict) or info.get('status') not in STATUSES:
        raise ValueError('invalid embedding status')
    out = {k:info[k] for k in FIELDS if k in info}
    if info.get('status')!='found' or not isinstance(out.get('certificate'),dict) or out['certificate'].get('status')!='proven':
        out.pop('certificate',None)
    return out


def certified(info):
    return isinstance(info,dict) and (info.get('certificate') or {}).get('status')=='proven'


def rating(info):
    """Prefer proven pairs, then fewer distinct evaluations/lower nodes.

    Here the upper count is the same for all variants of one stored rule.
    'Unavailable' never dominates a completed numerical scan.
    """
    if not isinstance(info,dict):
        return (-1,0,0)
    status = info.get('status')
    if status=='found':
        return (4 if certified(info) else 3,-len(info.get('extra_nodes',[])),-info['points'])
    return ({'not_applicable':2,'no_reduction':2,'unavailable':1}.get(status,-1),0,0)


def unchanged(old,new):
    """Check every non-embedding byte and exact JSON number token."""
    if content_sha(old)!=content_sha(new):
        return False
    number = lambda token: ('number',token)
    before = json.loads(old,parse_int=number,parse_float=number)
    after = json.loads(new,parse_int=number,parse_float=number)
    before.pop('embedding',None)
    after.pop('embedding',None)
    if before!=after:
        return False
    a,b,insertion,empty = _field_span(old,'embedding')
    c,d,_,_ = _field_span(new,'embedding')
    if c is None:
        return False
    if a is not None:
        return old[:a]==new[:c] and old[b:]==new[d:]
    # The only added bytes must be the new field (with its comma/newline).
    newline = '\r\n' if '\r\n' in old else '\n'
    expected = ('' if empty else ',')+newline+' "embedding": '
    return new[:insertion]==old[:insertion] and new[insertion:c]==expected and new[d:]==old[insertion:]


def bound_certificate(raw,proof_bytes,path):
    """Check certificate identity on a temporary exact decimal copy only."""
    with tempfile.TemporaryDirectory(prefix='embedding-known-') as tmp:
        p = Path(tmp)/path.name
        p.write_bytes(raw.encode('utf-8'))
        p.with_suffix('.proof').write_bytes(proof_bytes)
        return valid_certificate(json.loads(raw),path=p)


def verified_info(original,proof_bytes,path,info):
    """Validate lower numeric evidence and drop any stale certificate."""
    info = stripped(info)
    proposed = replace_embedding(original,info)
    if not unchanged(original,proposed):
        raise ValueError('non-embedding bytes changed')
    errors = validate(json.loads(proposed))
    if errors:
        raise ValueError('; '.join(errors))
    if certified(info) and not bound_certificate(proposed,proof_bytes,path):
        info.pop('certificate',None)
        proposed = replace_embedding(original,info)
    return info,proposed


def write_known(path,records):
    """Reproducible gzip stream, with no machine-specific header metadata."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:
        with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0,compresslevel=9) as output:
            for row in records:
                output.write((compact(row)+'\n').encode('utf-8'))


def pack(root,reports,out,exclude_nc=False):
    variants = defaultdict(list)
    counts = Counter()
    for report in reports:
        for row in read_rows(report,partial=True):
            try:
                safe_path(root,row['path'])
                if exclude_nc and '/newton_cotes_' in row['path']:
                    counts['separate_nc'] += 1
                    continue
                core = row['core_sha']
                if not isinstance(core,str) or not isinstance(row.get('embedding'),dict):
                    raise ValueError('missing measured data')
                variants[row['path'],core].append(row)
            except (ValueError,TypeError,KeyError):
                counts['invalid_report'] += 1
    packed = []
    for (name,expected_core),rows in sorted(variants.items()):
        try:
            path = safe_path(root,name)
            original = path.read_bytes().decode('utf-8')
            if content_sha(original)!=expected_core:
                counts['stale_core'] += 1
                continue
            proof_path = path.with_suffix('.proof')
            proofs = proof_path.read_bytes()
            proof = json.loads(proofs)
            proof_hash = sha(proofs)
            data = json.loads(original)
            if (proof.get('sha')!=expected_core or proof.get('id')!=data.get('id')
                    or proof.get('ok_stored') is not True or proof.get('ok_exist') is not True):
                raise ValueError('missing matching upper proof')
            best = None
            for row in rows:
                try:
                    if row.get('upper_proof_file_sha256',proof_hash)!=proof_hash:
                        counts['stale_proof'] += 1
                        continue
                    info = stripped(row['embedding'])
                    degree = data['degree']-2
                    if (degree<1 and info!={'status':'not_applicable'} or degree>=1
                            and (info.get('degree')!=degree or info['status']=='not_applicable')):
                        raise ValueError('incorrect lower grade')
                    if info['status']=='found' and not 0<info.get('points',0)<data['points']:
                        raise ValueError('incorrect lower count')
                    # Packing is not a second solver/verification pass. Full
                    # numerical validation takes place during apply and CI.
                    # A positive certificate claim must bind the exact data
                    # before it is allowed into the portable report, though.
                    if certified(info) and not bound_certificate(replace_embedding(original,info),proofs,path):
                        info.pop('certificate',None)
                        counts['stale_certificate'] += 1
                    if best is None or rating(info)>rating(best):
                        best = info
                except (ValueError,TypeError,KeyError,ArithmeticError):
                    counts['invalid_metadata'] += 1
            if best is None:
                continue
            packed.append(dict(path=name,core_sha=expected_core,
                               upper_proof_file_sha256=proof_hash,domain=data['domain'],embedding=best))
            counts[best['status']] += 1
            if certified(best):
                counts['certified'] += 1
        except (OSError,ValueError,TypeError,KeyError,ArithmeticError):
            counts['missing_or_invalid_upper'] += 1
    write_known(out,packed)
    print(f'Packed {len(packed)} exact matching records into {out.name} ({out.stat().st_size} bytes): {dict(counts)}')
    return counts


def apply(root,known,domain,dry_run=False):
    counts = Counter()
    seen = set()
    for row in read_rows(known):
        if row.get('domain')!=domain:
            continue
        name = row.get('path')
        if name in seen:
            raise ValueError('duplicate current path in known data: '+str(name))
        seen.add(name)
        try:
            path = safe_path(root,name)
            original_bytes = path.read_bytes()
            original = original_bytes.decode('utf-8')
            proof = path.with_suffix('.proof').read_bytes()
            # Refuse even a successful new proof until the report is refreshed;
            # the report was generated against the exact earlier proof input.
            if content_sha(original)!=row.get('core_sha') or sha(proof)!=row.get('upper_proof_file_sha256'):
                counts['stale'] += 1
                print(f'SKIP stale upper or proof: {name}')
                continue
            data,_ = proved_rule(path,original)
            if data['domain']!=domain:
                raise ValueError('domain mismatch')
            existing = data.get('embedding')
            info,updated = verified_info(original,proof,path,row['embedding'])
            if (data.get('family')=='embedded' or data.get('origin')=='literature') and isinstance(existing,dict) and existing.get('status')=='found':
                # Preserve published or explicitly constructed companions.
                # If we already applied precisely these calculated weights,
                # a proof may be upgraded without reserializing any digit.
                old_numeric = {k:v for k,v in existing.items() if k!='certificate'}
                new_numeric = {k:v for k,v in info.items() if k!='certificate'}
                if (old_numeric!=new_numeric or not certified(info)
                        or valid_certificate(data,path=path)):
                    counts['preserved_pair'] += 1
                    continue
                updated = replace_embedding_certificate(original,info['certificate'])
                if not bound_certificate(updated,proof,path) or not unchanged(original,updated):
                    counts['preserved_pair'] += 1
                    continue
            if certified(row['embedding']) and not certified(info):
                counts['stale_certificate'] += 1
            if isinstance(existing,dict) and not validate(data):
                effective = dict(existing)
                if certified(effective) and not valid_certificate(data,path=path):
                    effective.pop('certificate',None)
                if rating(effective)>=rating(info):
                    counts['existing'] += 1
                    continue
            if updated==original:
                counts['existing'] += 1
                continue
            if not dry_run:
                atomic_write(path,original_bytes,updated.encode('utf-8'))
                if path.with_suffix('.proof').read_bytes()!=proof:
                    raise RuntimeError(f'upper proof changed concurrently: {name}')
            counts['changed'] += 1
            counts[info['status']] += 1
            if certified(info):
                counts['certified'] += 1
        except (ValueError,OSError,ArithmeticError,KeyError,TypeError) as error:
            counts['invalid_or_missing'] += 1
            print(f'SKIP invalid/missing {name}: {error}')
    print(f'{domain}: {dict(counts)}',flush=True)
    return counts


def verify_diff(root,base='HEAD'):
    """Fail closed if anything other than existing rule embedding metadata changed."""
    cmd = ['git','diff','--name-only','-z',base]
    diff = subprocess.check_output(cmd,cwd=root).decode('utf8').split('\0')
    count = 0
    for name in filter(None,diff):
        path = safe_path(root,name)
        old = subprocess.check_output(['git','show',f'{base}:{name}'],cwd=root).decode('utf8')
        new = path.read_bytes().decode('utf8')
        if not unchanged(old,new):
            raise ValueError(f'changed non-embedding data: {name}')
        old_proof = subprocess.check_output(['git','show',f'{base}:{Path(name).with_suffix(".proof").as_posix()}'],cwd=root)
        if path.with_suffix('.proof').read_bytes()!=old_proof:
            raise ValueError(f'changed upper proof: {name}')
        data,_ = proved_rule(path,new)
        if not isinstance(data.get('embedding'),dict) or validate(data):
            raise ValueError(f'invalid embedded metadata: {name}')
        if certified(data['embedding']) and not valid_certificate(data,path=path):
            raise ValueError(f'stale embedded certificate: {name}')
        count += 1
    print(f'Checked {count} metadata-only changes; original rule bytes and sidecars unchanged.')
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    sub = p.add_subparsers(dest='command',required=True)
    create = sub.add_parser('pack',help='consolidate measured JSONL reports')
    create.add_argument('reports',nargs='+',type=Path)
    create.add_argument('--out',type=Path,default=DEFAULT_KNOWN)
    create.add_argument('--exclude-nc',action='store_true',help='leave Newton–Cotes to its exact decimal metadata backfill')
    update = sub.add_parser('apply',help='apply matching known data for one domain')
    update.add_argument('--known',type=Path,default=DEFAULT_KNOWN)
    update.add_argument('--domain',required=True,choices=DOMAINS)
    update.add_argument('--dry-run',action='store_true')
    check = sub.add_parser('verify-diff',help='ensure Git changes are embedding metadata only')
    check.add_argument('--base',default='HEAD')
    args = p.parse_args(argv)
    root = args.root.resolve()
    if args.command=='pack':
        pack(root,args.reports,args.out,args.exclude_nc)
    elif args.command=='apply':
        apply(root,args.known,args.domain,args.dry_run)
    else:
        verify_diff(root,args.base)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
