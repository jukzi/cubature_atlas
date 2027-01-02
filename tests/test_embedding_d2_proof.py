"""Partial sign-reflection orbit proof verifies both entire moment systems."""
import copy
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import tempfile
import sys
import unittest
from flint import ctx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import verify_embedding as emb
from embedding_d2_proof import joint_d2


class PartialD2Test(unittest.TestCase):
    # Cools–Haegemans 1986, Numer. Math. 49, 269–274, table 3.
    # This numerical fixture is a formerly failed joint proof case.
    table = [
     ('0.61237243569579452455','0.61237243569579452455','0.23271056693257727692','0'),
     ('0.89722713208351383648','0','0.18473391240694497010','0.14215570451817642810'),
     ('0.40126175978365540883','0','0.43135129932999870593','0.21509576563188458152'),
     ('0','0.94450688282747211708','0.12554284600207404942','0.051731754758548247178'),
     ('0','0.54025847691641886503','0.36374713519072433993','0.28522586693391129347'),
     ('0.81432362947000038351','0.54838440338450465693','0','0.053020959757194341156'),
     ('0.58191782784647823863','0.40072765768076745223','0','0.20834283001520862274'),
     ('0.36274233479782225729','0.81977144609192132379','0','0.12238828857896227131'),
     ('0','0','0','0.21816615649929119712')]
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'pair.json'

    def rule(self):
        union=[(float(xx),float(yy),float(w),float(u))
          for aa,bb,ww,uu in self.table
          for x,y,w,u in [tuple(map(Decimal,(aa,bb,ww,uu)))]
          for xx,yy in product((-x,x) if x else (x,),(-y,y) if y else (y,))]
        upper=[];shared=[];extra=[]
        for x,y,w,u in union:
            if u:
                if w:shared.append([len(upper),w])
                upper.append([x,y,u])
            elif w:
                extra.append([x,y,w])
        return dict(id='test',family='test',domain='disk',dimension=2,
                   degree=9,points=len(upper),quality='PI',nodes=upper,
                   embedding=dict(status='found',degree=7,points=len(shared)+len(extra),
                                  quality='PI',weights=shared,extra_nodes=extra))

    def test_partial_exact_pair_and_certificate_binding(self):
        rule=self.rule()
        self.path.write_text(json.dumps(rule))
        p=emb.certify(self.path,joint=True)
        self.assertEqual(p['mode'],'joint-d2-partial-krawczyk',p)
        self.assertEqual((p['equations'],p['unknowns']),(25,25))
        self.assertLess(p['dist'],1e-12)
        rule['embedding']['certificate']=p
        self.path.write_text(json.dumps(rule))
        self.assertTrue(emb.valid_certificate(rule,self.path))
        # Mutate one lower-only coordinate, one lower-only weight, a shared
        # index, and a node outside the disk. Each invalidates the cached
        # certificate and cannot be certified anew.
        for change in ('coordinate', 'weight', 'index', 'boundary'):
            with self.subTest(change=change):
                broken=copy.deepcopy(rule)
                lower=broken['embedding']
                if change=='coordinate':
                    lower['extra_nodes'][0][0]+=.001
                elif change=='weight':
                    lower['extra_nodes'][0][2]+=.001
                elif change=='index':
                    lower['weights'][0][0]=next(i for i in range(len(broken['nodes']))
                        if i not in {j for j,_ in lower['weights']})
                else:
                    lower['extra_nodes'][0][0]=1.01
                self.path.write_text(json.dumps(broken))
                self.assertFalse(emb.valid_certificate(broken,self.path))
                self.assertFalse(emb.certify(self.path,joint=True)['proved'])

    def test_orbit_support_and_geometry_rejected(self):
        rule=self.rule()
        self.path.write_text(json.dumps(rule))
        _,raw=emb.read_input(self.path)
        args=list(emb.validate_input(raw))
        with ctx.workprec(128):
            self.assertIsNotNone(joint_d2(*args))
            broken=copy.deepcopy(args)
            broken[4][0]=next(i for i in range(len(args[3])) if i not in args[4])
            self.assertIsNone(joint_d2(*broken))
            broken=copy.deepcopy(args)
            broken[-1]='PO'
            self.assertIsNone(joint_d2(*broken))
            broken=copy.deepcopy(args)
            broken[5][0]+=1
            self.assertIsNone(joint_d2(*broken))

    def test_rounded_axis_coordinates_and_weights(self):
        rule = self.rule()
        # A floating-point rotation can leave tiny nonzero coordinates on
        # an exact axis and one-ulp differences in sign-related weights.
        row = next(r for r in rule['nodes'] if 0 in r[:2])
        row[row[:2].index(0)] = 1e-16
        row[-1] += 1e-16
        self.path.write_text(json.dumps(rule))
        result = emb.certify(self.path, joint=True)
        self.assertEqual(result.get('mode'), 'joint-d2-partial-krawczyk', result)
        self.assertLess(result['dist'], 1e-12)

    def test_full_pair_still_certifies(self):
        # A regular four-axis rule of degree 3, with shared origin
        # and a degree-1 lower formula concentrated at that origin.
        import math
        r=math.sqrt(3/4)
        w=math.pi/6
        rule=dict(id='test',family='test',domain='disk',dimension=2,degree=3,
                  points=5,quality='PI',nodes=[[0,0,math.pi/3],[r,0,w],[-r,0,w],[0,r,w],[0,-r,w]],
                  embedding=dict(status='found',degree=1,points=1,quality='PI',weights=[[0,math.pi]]))
        self.path.write_text(json.dumps(rule))
        self.assertTrue(emb.certify(self.path,joint=True)['proved'])
        _,raw=emb.read_input(self.path)
        with ctx.workprec(128):
            self.assertIsNotNone(joint_d2(*emb.validate_input(raw)))


if __name__=='__main__':
    unittest.main()
