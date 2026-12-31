"""Orbit-reduced interval proof for the spherical shell and the torus."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orbit_domain_proof as od  # noqa: E402

RULES = {
    "shell": (4, [[0.6080683924164785, -0.5094049547897634, -0.6085409883944992, 0.1938989149828489], [-0.6080683924164785, -0.5094049547897634, -0.6085409883944992, 0.1938989149828489], [0.42075106752781366, -0.2358161332438091, 0.8589625853714274, 0.15227342977270628], [-0.42075106752781366, -0.2358161332438091, 0.8589625853714274, 0.15227342977270628], [0.7197485963010655, -0.04252654611007081, 0.17403472184466676, 0.4539338905420815], [-0.7197485963010655, -0.04252654611007081, 0.17403472184466676, 0.4539338905420815], [-0.5895252901290895, 0.7345920394776674, -0.28411987043751197, 0.207122203191814], [0.5895252901290895, 0.7345920394776674, -0.28411987043751197, 0.207122203191814], [0.0, -0.7331021339298687, 0.12883037619807972, 0.5287167065412636], [0.0, 0.15527494298073627, -0.6461443030169663, 0.5998381293560607], [0.0, 0.5709424202828081, 0.48557666471972255, 0.5221797163118651]]),
    "torus": (3, [[-2.6260505483737324, -0.9956388137167308, 0.58855343539484, 9.869604401089358], [2.6260505483737324, 0.9956388137167305, -0.58855343539484, 9.869604401089358], [0.5049872307023987, -1.3091575362681704, 0.8023728865590798, 9.869604401089358], [-0.5049872307023986, 1.3091575362681707, -0.8023728865590798, 9.869604401089358], [1.3232989167281084, -2.666763279923993, -0.2130719304111881, 9.869604401089358], [-1.3232989167281082, 2.666763279923993, 0.2130719304111881, 9.869604401089358], [1.4483529926091063, 1.0877423898616925, 0.9820402013515699, 9.869604401089358], [-1.4483529926091063, -1.0877423898616925, -0.9820402013515699, 9.869604401089358]]),
    "torus_pi": (2, [[1.5347801951262177, -0.571796746620658, -0.9321137979595041, 21.264240513213565], [1.5347801951262177, 0.571796746620658, 0.9321137979595041, 21.264240513213565], [-1.791787520279962, 2.3619485982895427, -0.26343925878104163, 18.21417709114386], [-1.791787520279962, -2.3619485982895427, 0.26343925878104163, 18.21417709114386]]),
}


class OrbitDomainProof(unittest.TestCase):
    def check(self, key, weight_factor=1.0):
        n, nodes = RULES[key]
        weights = [p[3] for p in nodes]
        weights[0] *= weight_factor
        return od.check(key.split("_")[0], n, [p[:3] for p in nodes], weights)

    def test_rules_are_proved(self):
        for key in RULES:
            stored, exist = self.check(key)
            self.assertTrue(stored["res_ok"], key)
            self.assertTrue(exist["proved"], (key, exist))

    def test_shell_boundary_frozen_coordinate_witness(self):
        import numpy as np

        # Two octahedral axis orbits on the actual inner/outer boundary.
        # Their masses 47/105 and 58/105 give <r^2> = 93/140.
        axes = np.vstack([np.eye(3), -np.eye(3)])
        X = np.vstack([axes/2, axes])
        W = od.VOLUME["shell"] * np.repeat([47/105/6, 58/105/6], 6)
        with patch.object(od, "inclusion", wraps=od.inclusion) as inclusion:
            stored, exist = od.check("shell", 3, X.tolist(), W.tolist())
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"], exist)
        self.assertEqual(exist["quality_proved"], "PI")
        self.assertEqual(exist["unknowns"], 2)
        self.assertTrue(all(slot[1] == -1 for slot in inclusion.call_args.args[1]))

    def test_broken_rule_is_rejected(self):
        for key in RULES:
            self.assertFalse(self.check(key, 1.001)[1]["proved"], key)

    def test_block_row_selection_matches_scalar_ill_conditioned(self):
        import numpy as np
        from flint import arb, ctx
        rng = np.random.default_rng(42)
        base = rng.normal(size=(72, 96))
        with ctx.workprec(400):
            rows = []
            for i, a in enumerate(base):
                row = [arb(float(v))*arb(10)**(-i//3) for v in a]
                if i:
                    row = [(x+y).mid() for x, y in zip(row, rows[-1])]
                rows.append(row)
            q = od.orthonormal_rows(rows)
            ref = od._orthonormal_rows_scalar(rows)
            np.testing.assert_allclose(q@q.T, np.eye(len(q)), atol=1e-12)
            np.testing.assert_allclose(q.T@q, ref.T@ref, atol=1e-12)
            self.assertIsNone(od.orthonormal_rows(rows[:-1]+[rows[-2]]))

    def test_precise_path_proves_without_the_float_attempt(self):
        with patch.object(od, "krawczyk", return_value=None):
            self.test_rules_are_proved()


if __name__ == "__main__":
    unittest.main()
