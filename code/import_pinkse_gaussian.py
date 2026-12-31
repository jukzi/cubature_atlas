"""Evaluate the author's published binary320 tables in Atlas normalisation."""
import argparse, csv, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mpmath as mp
import numpy as np
from rule_io import _Number, write_rule
from atlas_symmetry import rule_symmetry_key
from rule_paths import new_literature_directory
SRC_COMMIT="bd2d53eb508bea6157eeb623e26bb6befb4eab42"
SRC_HASH="cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a"
D={2:"plane_gauss",3:"space_gauss",4:"hyperspace_gauss"}
# The replication CSVs explicitly credit these rows to the authors.
# Others may be "unrecorded" despite the package binary's source_id=0.
OWN={(2,17),(3,15),(4,9),(4,11),(4,15)}
UNREC={(2,3),(2,7),(2,15),(3,3),(3,13),(3,17),(4,3),(4,13),(4,17)}
PUBLISHED_SOURCES = {(4, 11): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=4,p=11,source_id=0. The author replication ledger marks credit as ours. Original deposit file hermite_d4_p11_q6_n193.mp.csv SHA256 30f4b0f8c50739838c00f1efcabb5334b5e203aedd9d403bdc5909b35704b07e. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d4_p11_q6_n193.csv.', (4, 9): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=4,p=9,source_id=0. The author replication ledger marks credit as ours. Original deposit file hermite_d4_p9_q5_n116.mp.csv SHA256 693d0bce4f53c293548f1451cda3146b7dd751955cabac3d3b9e27f09b1061a2. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d4_p9_q5_n116.csv.', (4, 3): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=4,p=3,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d4_p3_q2_n8.mp.csv SHA256 d48061e1012d9858df3277d4aee249fde4261b8bb2ebc47ef508a0eee5a09131. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d4_p3_q2_n8.csv.', (3, 15): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=3,p=15,source_id=0. The author replication ledger marks credit as ours. Original deposit file hermite_d3_p15_q8_n184.mp.csv SHA256 e00748b6c7dbff23f9a26c95370b1caacde2acffbad1a68c000d84512aa0cb4b. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d3_p15_q8_n184.csv.', (3, 13): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=3,p=13,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d3_p13_q7_n128.mp.csv SHA256 4286fd3e8bffef6504ff0997a4029c202e287399bb03278d4d471ad37584a48e. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d3_p13_q7_n128.csv.', (3, 3): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=3,p=3,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d3_p3_q2_n6.mp.csv SHA256 f84efa1dd4b19e80f0845de326aa5333d2f39dca16a8368c0d8428a435800008. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d3_p3_q2_n6.csv.', (2, 17): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=2,p=17,source_id=0. The author replication ledger marks credit as ours. Original deposit file hermite_d2_p17_q9_n55.mp.csv SHA256 94c83b7f7c98ecc126e9c1c0ed8d830eb3fb9e2d6c30d6ccfd1c081c87006462. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d2_p17_q9_n55.csv.', (2, 15): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=2,p=15,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d2_p15_q8_n44.mp.csv SHA256 ab21695d3d1206cb10dc8c279756e01ba87bcb6541fd55b0f48c21017fe2bb4f. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d2_p15_q8_n44.csv.', (2, 7): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=2,p=7,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d2_p7_q4_n12.mp.csv SHA256 02a7e0134243c37b212ed3909cd6d32c82841a9e9339f2b5f25ff9ee5658759f. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d2_p7_q4_n12.csv.', (2, 3): 'J. Pinkse, arXiv:2609.26840 (2026), data DOI 10.5281/zenodo.22881864; CC BY 4.0 dataset. Author package Quadriceps.jl commit bd2d53eb508bea6157eeb623e26bb6befb4eab42, data/rules80.bin SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a, GH,d=2,p=3,source_id=0. The author replication ledger marks the original creator as unrecorded; imported as published dataset, not attributed as Pinkse’s original discovery. Original deposit file hermite_d2_p3_q2_n4.mp.csv SHA256 f22f1e8ced3df8278e70c4e60f0b6d677be17b7e1399ca23149c1bc4533745f1. Replication source credit: https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/blob/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules/hermite_d2_p3_q2_n4.csv.'}
TARGETS = set(PUBLISHED_SOURCES)

def decode(chunk):
    b=int.from_bytes(chunk, 'little')
    if not b & ((1 << 319)-1):
        return mp.mpf(0)
    ex=(b >> 304)&0x7fff
    if not 0<ex<0x7fff:
        raise ValueError("unexpected binary320 number")
    m=(b&((1<<304)-1)) | (1<<304)
    x=mp.ldexp(mp.mpf(m),ex-16383-304)
    return -x if b>>319 else x

def token(x):
    return _Number(mp.nstr(x, 88, strip_zeros=False))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--file',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--targets',nargs='*')
    args=a.parse_args()
    chosen={tuple(map(int,t.split(':'))) for t in args.targets} if args.targets else TARGETS
    if not chosen<=TARGETS:
        raise ValueError('credit not independently checked')
    raw=args.file.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SRC_HASH:
        raise ValueError("unknown source data")
    header,_,payload=raw.partition(b'\n')
    assert header.startswith(b'QUADRICEPS1 fmt=1 endian=little') and b'float=binary320' in header
    meta=dict(t.split(b'=',1) for t in header.split()[1:])
    mp.mp.dps=110
    for i in range(int(meta[b'cells'])):
        fam,d,p,q,n,off,nb,sid=struct.unpack_from('<8q',payload,i*64)
        if fam!=0 or sid!=0 or (d,p) not in chosen:
            continue
        assert nb==n*(d+1)*40
        A=[[decode(raw[off+(j*(d+1)+k)*40:off+(j*(d+1)+k+1)*40]) for k in range(d+1)] for j in range(n)]
        assert abs(sum(row[-1] for row in A)-1)<mp.mpf('1e-68')
        moments=max(abs(sum(row[-1]*row[k]**2 for row in A)-1) for k in range(d))
        assert moments<mp.mpf('1e-68')
        X=[[token(v/mp.sqrt(2)) for v in row[:-1]] for row in A]
        W=[token(row[-1]*mp.pi**(mp.mpf(d)/2)) for row in A]
        K=rule_symmetry_key(dict(domain=D[d],nodes=X,weights=W))
        rid=f'CA-E{d}-{p:02}-{n}-PI-PK'
        info=dict(id=rid,family='pinkse_2026',domain=D[d],dimension=d,degree=p,points=n,quality='PI',symmetry=K,origin='literature',author='J. Pinkse (published dataset)',reference=31,source=PUBLISHED_SOURCES[d,p],method='Original 80-digit published binary320 values; standard-normal coordinates divided by sqrt(2) and normalized weights multiplied by pi^(d/2), the exact change to Atlas measure exp(-r^2). No fitting or rounding to binary64.',nodes=X,weights=W)
        folder=new_literature_directory(args.out,'pinkse_2026',D[d],K)
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(rid+'.json')
        write_rule(path,info)
        print(path, 'source second moment max',mp.nstr(moments,5),'sym',K,flush=True)
if __name__=='__main__':
    main()
