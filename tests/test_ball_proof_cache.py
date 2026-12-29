"""Only identical ball proof inputs may share one fresh proof within a run."""
import io
import json
import os
import sys
import unittest
from unittest.mock import patch, mock_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import verify_rigorous as vr
import ball_proof


def rule_text(rid="first", family="first_family", **changes):
    rule = dict(id=rid, family=family, domain="ball", degree=1, dimension=3,
                quality="PI", status="proposed", nodes=[[0.0, 0.0, 0.0, 4.1887902047863905]])
    rule.update(changes)
    return json.dumps(rule).encode("utf8")


class BallProofCacheTests(unittest.TestCase):
    def test_exact_key_checks_every_mathematical_input(self):
        raw = rule_text()
        key = vr.exact_ball_proof_key(raw)
        self.assertIsNotNone(key)
        self.assertEqual(key, vr.exact_ball_proof_key(rule_text("second", "another_family")))
        for raw2 in (
            rule_text(degree=2),
            rule_text(quality="NI"),
            rule_text(dimension=4),
            rule_text(nodes=[[0.0000000000000000000001, 0.0, 0.0, 4.1887902047863905]]),
            rule_text(nodes=[[0.0, 0.0, 0.0, 4.188790204786391]]),
            raw.replace(b"0.0", b"0.00", 1),
        ):
            self.assertNotEqual(key, vr.exact_ball_proof_key(raw2))
        self.assertIsNone(vr.exact_ball_proof_key(rule_text(domain="sphere")))
        self.assertIsNone(vr.exact_ball_proof_key(rule_text(proof_witness="other")))
        self.assertIsNone(vr.exact_ball_proof_key(rule_text(nodes=[["0.0", 0.0, 0.0, 4.1887902047863905]])))

    def test_actual_proof_once_and_distinct_sidecars(self):
        paths = ["/atlas/CA-B3-01-1-PI-MPC.json", "/atlas/CA-B3-01-1-PI-MSYM.json"]
        contents = [rule_text("CA-B3-01-1-PI-MPC", "minimal_pointcount_for_degree_n_PI"),
                    rule_text("CA-B3-01-1-PI-MSYM", "minimal_fully_symmetric")]
        reads = dict(zip(paths, contents))
        writes = {}
        original_open = open

        def open_file(path, mode="r", *args, **kwargs):
            if path in reads and mode == "rb":
                return io.BytesIO(reads[path])
            if isinstance(path, str) and path.endswith(".proof") and mode == "w":
                handle = mock_open()()
                writes[path] = handle
                return handle
            return original_open(path, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=open_file), patch.object(vr, "ROOT", "/atlas"), \
                patch.object(sys, "argv", ["verify_rigorous.py", "--strict", "--save", *paths]), \
                patch.object(vr, "JOBS", 1, create=True), \
                patch.object(ball_proof, "check", wraps=ball_proof.check) as proof:
            vr.main()
        self.assertEqual(proof.call_count, 1)
        self.assertEqual(set(writes), {vr.proof_path(path) for path in paths})
        reports = [json.loads("".join(c.args[0] for c in writes[vr.proof_path(path)].write.call_args_list))
                   for path in paths]
        for path, report, raw in zip(paths, reports, contents):
            self.assertEqual(report["id"], json.loads(raw)["id"])
            self.assertEqual(report["file"], os.path.basename(path))
            self.assertEqual(report["sha"], vr.content_sha(raw.decode("utf8")))
            self.assertTrue(report["ok_stored"] and report["ok_exist"])
        self.assertEqual(reports[0]["stored"], reports[1]["stored"])
        self.assertEqual(reports[0]["exist"], reports[1]["exist"])
        self.assertNotIn("proof_reused_from", reports[0])
        self.assertEqual(reports[1]["proof_reused_from"], reports[0]["id"])

    def test_distinct_inputs_and_failed_verdict_not_reused(self):
        # A mocked result makes it cheap to exercise incorrect inputs, too.
        stored = dict(res_ok=True, quality_exact="PI", margin_exact=1.0, res_bound=0.)
        exists = dict(proved=True, pos=True, neg=False, mode="test", dist=0., quality_proved="PI")
        raw = rule_text()
        changed = [rule_text(nodes=[[0.1, 0.0, 0.0, 4.1887902047863905]]),
                   rule_text(nodes=[[0.0, 0.0, 0.0, 4.188790204786391]]),
                   rule_text(quality="NI"), rule_text(degree=2)]
        cache = vr.BallProofCache()
        with patch.object(ball_proof, "check", return_value=(stored, exists)) as prove:
            for data in [raw, *changed, raw]:
                with patch("builtins.open", return_value=io.BytesIO(data)):
                    vr.check_rule("/atlas/rule.json", cache)
            self.assertEqual(prove.call_count, 5)
            # NI returned a PI verdict and must not enter the successful cache.
            with patch("builtins.open", return_value=io.BytesIO(changed[2])):
                vr.check_rule("/atlas/rule.json", cache)
            self.assertEqual(prove.call_count, 6)
            # A new run has no previously computed results.
            with patch("builtins.open", return_value=io.BytesIO(raw)):
                vr.check_rule("/atlas/rule.json", vr.BallProofCache())
            self.assertEqual(prove.call_count, 7)
            # A different domain must use its own proof dispatch.
            import verify_sphere
            with patch.object(verify_sphere, "bind"), \
                    patch.object(verify_sphere, "check", return_value=(stored, exists)) as sphere, \
                    patch("builtins.open", return_value=io.BytesIO(rule_text(domain="sphere"))):
                result = vr.check_rule("/atlas/rule.json", cache)
            self.assertEqual(sphere.call_count, 1)
            self.assertEqual(prove.call_count, 7)
            self.assertNotIn("proof_reused_from", result)

    def test_zero_budget_and_mutation_do_not_reuse_invalid_result(self):
        key = vr.exact_ball_proof_key(rule_text())
        res = dict(id="first", quality="PI",
                   stored=dict(res_ok=True, quality_exact="PI", margin_exact=1.0),
                   exist=dict(proved=True, pos=True))
        small = vr.BallProofCache(max_key_bytes=1)
        small.remember(key, res)
        self.assertIsNone(small.lookup(key))
        cache = vr.BallProofCache(max_key_bytes=len(key))
        cache.remember(key, res)
        res["stored"]["res_ok"] = False
        cached = cache.lookup(key)
        self.assertTrue(cached[1]["res_ok"])
        cached[1]["res_ok"] = False
        self.assertTrue(cache.lookup(key)[1]["res_ok"])


if __name__ == "__main__":
    unittest.main()
