"""Strict joint axial orbit tests, independent of rule checkout state."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from fractions import Fraction as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from flint import ctx
from verify_embedding import certify, valid_certificate, read_input, validate_input
from embedding_axial_proof import joint_axial, reconstruct, groups

CONE_RAW = r'''
{
 "id": "CA-K3-05-15-PI-SEMB",
 "family": "symmetric_embedded",
 "domain": "cone",
 "dimension": 3,
 "degree": 5,
 "points": 15,
 "quality": "PI",
 "symmetry": "g8",
 "status": "proposed",
 "origin": "found",
 "author": "Cubature Atlas numerical search",
 "method": "Joint positive orthogonal-moment fit of embedded pair with shared physical nodes; minimize distinct evaluations before low-weight support reduction. Warm independent lower rule: CA-K3-03-6-PI-MPC (rules/atlas/asym/PI/cone/CA-K3-03-6-PI-MPC.json). Warm high rule: Bounded rotational D4 orbit search with analytic invariant-moment Jacobian, whitened moment basis, positive orbit masses and interior radii and heights.",
 "reproduce": {"script": "code/embedded_union_warm.py", "seed": [20261325, 42], "command": "python code/round_volume_search.py --domain cone --degree 5 --min-n 14 --max-n 33 --starts 2 --seconds 70 --seed 20261325 --out cone5 && python code/embedded_union_warm.py --upper rules/atlas/asym/PI/cone/CA-K3-05-15-PI-MPC.json --lower rules/atlas/asym/PI/cone/CA-K3-03-6-PI-MPC.json --degree 5 --seconds 12 --trial-seconds 2 --symmetric --out results"},
 "nodes": [
  [-9.540979117872439e-18, 0.0, 0.9943060297239776, 0.06230863828803148],
  [-3.469446951953614e-18, 0.0, 0.7160108922147358, 0.16915194265431488],
  [-1.2468324983583301e-17, 0.0, 0.2637566927545442, 0.06676245788684781],
  [-0.6693819468764877, 0.0, 0.875, 0.09314179637087625],
  [1.2296346879739713e-16, -0.6693819468764877, 0.875, 0.09314179637087625],
  [1.2296346879739713e-16, 0.6693819468764877, 0.875, 0.09314179637087625],
  [0.6693819468764877, 8.197564586493143e-17, 0.875, 0.09314179637087625],
  [-0.3536301884825587, -0.3536301884825588, 0.568298339106326, 0.06558825878402227],
  [-0.3536301884825587, 0.3536301884825588, 0.568298339106326, 0.06558825878402227],
  [0.3536301884825588, -0.3536301884825587, 0.568298339106326, 0.06558825878402227],
  [0.3536301884825588, 0.3536301884825587, 0.568298339106326, 0.06558825878402227],
  [-0.5981208477858896, -0.5981208477858897, 0.9612049407890224, 0.028513572936952346],
  [-0.5981208477858896, 0.5981208477858897, 0.9612049407890224, 0.028513572936952346],
  [0.5981208477858897, -0.5981208477858896, 0.9612049407890224, 0.028513572936952346],
  [0.5981208477858897, 0.5981208477858896, 0.9612049407890224, 0.028513572936952346]
 ],
 "embedding": {"degree": 3, "points": 6, "weights": [[0, 0.12444692533152922]], "status": "found", "quality": "PI", "extra_nodes": [[0.4889768587512278, 0.4889768587512279, 0.8333333333333334, 0.16424164009821002], [0.4889768587512278, -0.4889768587512279, 0.8333333333333334, 0.16424164009821002], [-0.48897685875122787, 0.48897685875122787, 0.8333333333333334, 0.16424164009821002], [-0.48897685875122787, -0.48897685875122787, 0.8333333333333334, 0.16424164009821002], [-6.3696877633523385e-18, 0.0, 0.42962583665848275, 0.2657840654722283]]}
}
'''
class AxialEmbeddedProofTests(unittest.TestCase):
    def write(self, root, raw):
        p=Path(root)/"candidate.json"
        p.write_text(raw)
        return p

    def test_exact_cone_partial_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.write(tmp,CONE_RAW)
            cert=certify(p,joint=True)
            self.assertTrue(cert["proved"],cert)
            self.assertEqual(cert["mode"],"joint-axis-signed-permutation-krawczyk")
            self.assertEqual((cert["equations"],cert["unknowns"],cert["group_order"]),(20,21,8))
            self.assertLess(cert["dist"],1e-12)
            r=json.loads(CONE_RAW)
            r["embedding"]["certificate"]=cert
            # Preserve exact decimal bytes for proof-input hash.
            p.write_text(CONE_RAW.replace('"embedding": {','"embedding": {"certificate": '+json.dumps(cert)+',',1))
            self.assertTrue(valid_certificate(r,path=p))
            p.write_text(p.read_text().replace('0.12444692533152922','0.12444692533152921',1))
            self.assertFalse(valid_certificate(r,path=p))

    def test_reject_incomplete_or_duplicate_union(self):
        with tempfile.TemporaryDirectory() as tmp,ctx.workprec(128):
            p=self.write(tmp,CONE_RAW)
            _,r=read_input(p)
            dom,n,X,W,ix,w,q,qlow=validate_input(r)
            G=next(groups(dom))[0]
            self.assertIsNotNone(reconstruct(X,W,ix,w,G))
            bad=list(ix)
            bad[0]=3  # a single transverse ring node cannot be a whole orbit
            self.assertIsNone(reconstruct(X,W,bad,w,G))
            X=list(X)
            X[-1]=X[0]
            self.assertIsNone(joint_axial(dom,n,X,W,ix,w,q,qlow))

    def test_reject_lower_mass_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.write(tmp,CONE_RAW.replace('0.12444692533152922','0.12544692533152922'))
            self.assertFalse(certify(p,joint=True)["proved"])

    def test_general_cylinder_midplane_reflection(self):
        # Degree3 interior axis+equatorial ring+centroid rule, with an
        # exact (normalized) lower first-degree midpoint companion.
        with ctx.workprec(128):
            a=F(19,20)
            X=[(F(0),F(0),a),(F(0),F(0),-a),(a,F(0),F(0)),(-a,F(0),F(0)),
               (F(0),a,F(0)),(F(0),-a,F(0)),(F(0),F(0),F(0))]
            volume=F(str(2*math.pi))
            wa=volume/(6*a*a)
            wr=volume/(8*a*a)
            W=[wa]*2+[wr]*4+[volume-2*wa-4*wr]
            result=joint_axial("cylinder",3,X,W,[6],[volume],"PI","PI")
            self.assertIsNotNone(result)
            self.assertEqual(result["group_order"],16)
            self.assertLess(result["dist"],1e-12)

if __name__=="__main__":
    unittest.main()
