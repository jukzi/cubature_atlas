"""Data download cache: exact byte compatibility with a single gzip member."""

import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas
import data_download as d


class DataDownloadTests(unittest.TestCase):
    def test_fragment_crc_and_single_member(self):
        rng = random.Random(827)
        raw = [rng.randbytes(n) for n in (0, 1, 7, 32768, 123456, 0)]
        out = d.gzip_from_fragments(map(d.fragment, raw))
        self.assertEqual(gzip.decompress(out), b"".join(raw))
        dec = zlib.decompressobj(31)
        self.assertEqual(dec.decompress(out) + dec.flush(), b"".join(raw))
        self.assertTrue(dec.eof)
        self.assertEqual(dec.unused_data, b"")

    def test_download_cache_revision_and_changed_nodes(self):
        def rule(name, n):
            return {"id": name, "nodes": [[0.1, 0.2]] * n, "weights": [1 / n] * n}

        large1 = rule("l1", 1000)
        large2 = rule("l2", 1200)
        small = rule("s", 3)
        by = {r["id"]: r for r in [large1, large2, small]}
        entries = [
            {
                "id": k,
                "n": len(r["nodes"]),
                "deg": 1,
                "url": "https://example.test/old/" + k,
            }
            for k, r in by.items()
        ]
        f = {
            "id": "test",
            "name": {"en": "éclair"},
            "rules": {"disk": entries},
            "description": {"en": "Exposé"},
        }
        light = {
            "families": [f],
            "refs": [{"name": "reference"}],
            "litcounts": {"disk": 10},
        }
        fams = [{"rules": list(by.values())}]

        def expected():
            return json.dumps(
                {
                    "families": [
                        f
                        | {
                            "rules": {
                                "disk": [
                                    e | {"pts": d.point_rows(by[e["id"]])}
                                    for e in entries
                                ]
                            }
                        }
                    ],
                    "refs": light["refs"],
                    "litcounts": light["litcounts"],
                },
                ensure_ascii=False,
            ).encode()

        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            (site / "data").mkdir(parents=True)
            with patch.object(build_atlas, "SITE", str(site)), patch.object(
                build_atlas, "blob_dir", return_value=str(Path(tmp) / "cache")
            ), patch.object(
                build_atlas, "point_format_version", return_value="stable"
            ), patch.object(
                d, "point_fragment", wraps=d.point_fragment
            ) as create:
                for i in range(3):
                    if i == 1:
                        for e in entries:
                            e["url"] = e["url"].replace("/old/", "/new/")
                        light["refs"][0]["name"] = "changed metadata"
                    if i == 2:
                        large1["nodes"][0] = [0.09, 0.2]
                    build_atlas.write_data_downloads(fams, light)
                    for p in (site / "data").glob("*.json.gz"):
                        packed = p.read_bytes()
                        self.assertEqual(gzip.decompress(packed), expected())
                        dec = zlib.decompressobj(31)
                        self.assertEqual(
                            dec.decompress(packed) + dec.flush(), expected()
                        )
                        self.assertFalse(dec.unused_data)
                    self.assertEqual(create.call_count, [2, 2, 3][i])

    def test_collision_falls_back_to_real_points(self):
        by = {"l": {"id": "l", "nodes": [[0.1]] * 1000, "weights": [0.001] * 1000}}
        f = {
            "id": "test",
            "rules": {"interval": [{"id": "l", "n": 1000, "deg": 1}]},
            "description": "\0ATLAS_POINT_FRAGMENT_0\0",
        }
        packed = d.gzip_from_fragments(
            d.data_fragments(
                [f],
                [],
                {},
                by,
                lambda r: self.fail("collision must not use a cache placeholder"),
            )
        )
        expected = f | {
            "rules": {
                "interval": [
                    {"id": "l", "n": 1000, "deg": 1, "pts": d.point_rows(by["l"])}
                ]
            }
        }
        self.assertEqual(
            json.loads(gzip.decompress(packed)),
            {"families": [expected], "refs": [], "litcounts": {}},
        )


if __name__ == "__main__":
    unittest.main()
