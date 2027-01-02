"""Convert the published MIT-licensed SO(3) rule to the Atlas unit S³.

Download the author's Paper3-Zenodo.zip from DOI 10.5281/zenodo.25584260.
Use the literal CSV quaternions (35 decimals), not a newly fitted rule.
"""
import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal as D, localcontext
from pathlib import Path
from zipfile import ZipFile

ZIP_MD5 = '6a417dbb290dd49435b1be13419e0b1f'
CSV_SHA256 = '305db6ba25ccc280f5086de8c060e7d961c94df106706ac843fc5ca8a479d991'
CSV = 'Rotation-300-Verification/python/Rotation-300-nodes.csv'
PI = D('3.141592653589793238462643383279502884197169399375105820974944592307816406286')
UID = 'CA-S3-19-600-PI-SCH26'
SOURCE = ('D. Schofield, Rigidity and Deformations of a 300-Point Degree-Nine Cubature Rule on SO(3) — Verification Software and Run Logs (2026), DOI 10.5281/zenodo.25584260 (MIT). Paper3-Zenodo.zip MD5 6a417dbb290dd49435b1be13419e0b1f, python/Rotation-300-nodes.csv. Two rational normalized rotation weights; explicit scalar-first Hamilton quaternion table, rounded to 35 decimal places.')
METHOD = ('Direct antipodal lift of the 300 published unit quaternions to S³, scalar-last coordinate order. Each quaternion and negative are weighted by π² times its published normalized SO(3) weight. Degree nine on SO(3) implies degree eighteen even polynomials on S³; antipodal cancellation gives degree nineteen. No fit or renormalization.')


def convert(archive, reference=217):
    if hashlib.md5(Path(archive).read_bytes()).hexdigest() != ZIP_MD5:
        raise ValueError('archive checksum disagrees with publisher')
    with ZipFile(archive) as z:
        data = z.read(CSV)
    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError('CSV hash disagrees with published checksum listing')
    src = list(csv.DictReader(io.StringIO(data.decode())))
    if len(src) != 300:
        raise ValueError('expected 300 published rotation rows')
    rows = []
    with localcontext() as ctx:
        ctx.prec = 70
        for row in src:
            q = [D(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]
            w = PI * PI * D(row['weight_num']) / D(row['weight_den'])
            for s in (1, -1):
                rows.append([format(v*s, 'f') for v in q]+[format(w, '.60f')])
    if len({tuple(map(D, r[:4])) for r in rows}) != 600:
        raise ValueError('duplicate quaternion after lift')
    rule = dict(id=UID, family='schofield_2026', domain='sphere3', dimension=4,
                degree=19, points=600, quality='PI', symmetry='g96', status='proposed',
                origin='literature', author='Dylan Schofield', source=SOURCE, method=METHOD,
                license='MIT; published data, unchanged except direct antipodal coordinate and physical weight conversion.')
    if reference is not None:
        rule['reference'] = reference
    rule['nodes'] = []
    head = json.dumps(rule, ensure_ascii=False, indent=1)
    return head[:head.rfind('[]')] + '[\n' + ',\n'.join('  ['+', '.join(row)+']' for row in rows) + '\n ]\n}\n'


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--reference',type=int,default=217)
    args=ap.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(convert(args.archive,args.reference),encoding='utf-8')
