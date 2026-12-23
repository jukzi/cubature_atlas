"""Offline regression checks for the validated Polyquad cache source templates."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "code/build_polyquad_wv_cache.py"
SPEC = importlib.util.spec_from_file_location("build_polyquad_wv_cache", SCRIPT)
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)

# Digests of the exact four local adapters used for stock-vs-cache comparisons.
LEGACY_SHA256 = {
    "hex": "06b9b72bcdef183a95578ea079e5274fd069bd819a468124b86c718b4f240470",
    "quad": "c1e1d512c13607036892922f6ac8ffe1f83fe0a90dee4fb04abc4da61cb4c10b",
    "tet": "8970388b34428fe14d4118eaf21bcd7d69e774a995c817b1ac0c62d4631bdf35",
    "tri": "085cd8e7a4522f1cd1b0817b531d1851f53247875ca2a477ca440fdc73f7eb7f",
}


class PolyquadCacheSourceTest(unittest.TestCase):
    def test_patch_exact(self):
        self.assertEqual(hashlib.sha256(BUILDER.PATCH.encode()).hexdigest(),
                         "4ea98ae066df12f2445fb8a3b8a077c9a5910a508da27bfea5e133e2a813f374")

    def test_drivers_exact_except_fallback_and_license(self):
        with tempfile.TemporaryDirectory() as work:
            stock = Path(work) / "stock binary"
            fallback = f'auto path=std::filesystem::path("{stock}");'
            for shape, expected in LEGACY_SHA256.items():
                with self.subTest(shape=shape):
                    original = BUILDER.legacy_driver(shape)
                    self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), expected)
                    generated = BUILDER.render_driver(shape, stock)
                    self.assertTrue(generated.startswith(BUILDER.LICENSE_HEADER))
                    self.assertEqual(generated.count(fallback), 1)
                    self.assertEqual(generated.removeprefix(BUILDER.LICENSE_HEADER)
                                     .replace(fallback, BUILDER.FALLBACK_LINE), original)


if __name__ == "__main__":
    unittest.main()
