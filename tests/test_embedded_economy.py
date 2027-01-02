"""Independent evaluations are an admission ceiling, not a proof tolerance."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
sys.path.insert(0, str(ROOT/"code"))
from embedded_economy import independent_limit, excess_message, pair_limit, check_changed
from rule_io import content_sha


class EmbeddedEconomyTests(unittest.TestCase):
    def pair(self, count=10, extra=0):
        return dict(id="CA-T2-07-10-PI-EMB", family="embedded", domain="triangle",
                    degree=7, quality="PI", points=count, embedding=dict(
                        degree=5, points=3+extra, quality="PI", status="found",
                        weights=[[0, .1],[1,.2],[2,.2]], extra_nodes=[[.1,.2,.3]]*extra))

    def test_limit_quality_higher_degree_and_missing_baseline(self):
        rows = [(("ordinary", "triangle", p, n, q), k)
                for k,p,n,q in (("bad-quality",7,1,"NO"),("low-only",5,4,"PI"),
                                ("higher",8,8,"PI"),("unproved",7,2,"PI"))]
        verified = lambda path,key: None if path=="unproved" else {"id":path}
        self.assertEqual(independent_limit(rows, verified, "triangle", 7), (12,"higher","low-only"))
        self.assertEqual(independent_limit(rows, verified, "triangle", 7, "NO","PI"), (5,"bad-quality","low-only"))
        self.assertIsNone(independent_limit(rows, verified, "triangle", 9))
        self.assertIsNone(independent_limit(rows[:2], verified, "triangle", 7))
        self.assertEqual(independent_limit(rows, verified, "triangle", 7, exclude="higher"),None)

    def test_symmetry_not_family_label(self):
        rows = [(("ordinary","triangle",7,5,"PI"),"asym"),
                (("ordinary","triangle",7,8,"PI"),"full"),
                (("ordinary","triangle",5,4,"PI"),"lower")]
        # Proof reader supplies stored data; actual symmetry predicate is
        # deliberately independent of the family label.
        def verified(p,key):
            return {"id":p, "nodes":[[0.,0.,.5]], "domain":"triangle","dimension":2}
        with patch("atlas_symmetry.best_symmetric_rule", side_effect=lambda r:r["id"]!="asym"):
            self.assertEqual(independent_limit(rows,verified,"triangle",7,symmetric=True),(12,"full","lower"))
        self.assertEqual(independent_limit(rows,verified,"triangle",7), (9,"asym","lower"))

    def test_union_cost_and_equal_allowed(self):
        limit=(12,"upper","lower")
        self.assertIsNone(excess_message(self.pair(10,2),limit))
        self.assertIn("13 distinct",excess_message(self.pair(10,3),limit))
        self.assertIsNone(excess_message(self.pair(10000),None))

    def test_independent_not_other_dedicated_pair(self):
        rows=[(("embedded","triangle",7,2,"PI"),"pair"),
              (("ordinary","triangle",5,4,"PI"),"lower")]
        self.assertIsNone(pair_limit(self.pair(),rows,lambda p,k:{"id":p}))

    def test_checkin_immutable_base_and_grandfather(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(*args):
                subprocess.run(["git","-C",str(root),*args],check=True,capture_output=True)
            run("init")
            def write(path,rule,proof=False):
                p=root/path
                p.parent.mkdir(parents=True,exist_ok=True)
                raw=json.dumps(rule)
                p.write_text(raw)
                if proof:
                    p.with_suffix(".proof").write_text(json.dumps(dict(id=rule["id"],quality="PI",
                        sha=content_sha(raw),ok_stored=True,ok_exist=True,exist={"quality_proved":"PI"})))
                return p
            family="minimal_pointcount_for_degree_n_PI"
            for degree,count in ((7,8),(5,4)):
                ident=f"CA-T2-{degree:02d}-{count}-PI-MPC"
                rule=dict(id=ident, family=family, domain="triangle",degree=degree,points=count,
                          quality="PI",status="proven",dimension=2,nodes=[[.1,.2,.3]]*count)
                write(f"rules/atlas/asym/PI/triangle/{ident}.json",rule,True)
            pair=self.pair(14)
            pair.update(id="CA-T2-07-14-PI-EMB",dimension=2,nodes=[[.1,.2,.3]]*14)
            historic=write("rules/atlas/asym/embedded/triangle/CA-T2-07-14-PI-EMB.json",pair)
            run("add",".")
            run("-c","user.name=Test","-c","user.email=test@example.com","commit","-m","base")
            # A certificate refresh is not a newly submitted pair.
            pair["embedding"]["certificate"]={"status":"proven"}
            historic.write_text(json.dumps(pair))
            self.assertEqual(check_changed(root,"HEAD",[historic]),[])
            # New candidate cannot hide the baseline by deleting working files.
            (root/"rules/atlas/asym/PI/triangle/CA-T2-07-8-PI-MPC.json").unlink()
            pair=self.pair(13)
            pair.update(id="CA-T2-07-13-PI-EMB",dimension=2,nodes=[[.1,.2,.3]]*13)
            new=write("rules/atlas/asym/embedded/triangle/CA-T2-07-13-PI-EMB.json",pair)
            messages=check_changed(root,"HEAD",[new])
            self.assertEqual(len(messages),1)
            self.assertIn("13 distinct embedded evaluations exceed 12",messages[0])

    def test_direct_solver_prunes_before_fitter(self):
        import embedded_search
        with tempfile.TemporaryDirectory() as tmp, \
                patch("embedded_economy.working_limit", return_value=(2,"upper","lower")), \
                patch.object(embedded_search,"candidate_sources",return_value=iter(())), \
                patch.object(embedded_search,"PairSystem") as fitter:
            self.assertIsNone(embedded_search.search("triangle",7,tries=3,seconds=1,rules=Path(tmp)))
            fitter.assert_not_called()


if __name__=="__main__":
    unittest.main()
