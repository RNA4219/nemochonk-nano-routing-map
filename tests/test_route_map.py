import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from route_map import aggregate


class MapTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.p = self.root / "manifest.jsonl"
        self.base = {"trace_id":"trace1","npy":"trace1.npy","phase":"prefill","domain":"ja","layer_ids":[3,8],
                     "provenance":{"model_revision":"synthetic","runtime_revision":"synthetic","run_id":"fixture-01","data_kind":"synthetic"}}
        self.data = np.array([[list(range(502, 512)), list(range(10))]], dtype=np.uint16)

    def put(self, records):
        self.p.write_text("\n".join(json.dumps(x) for x in records), encoding="utf-8")

    def test_counts_and_cli(self):
        np.save(self.root / "trace1.npy", self.data)
        np.save(self.root / "trace2.npy", self.data[:, :, ::-1])
        self.put([self.base, self.base | {"npy":"trace2.npy", "trace_id":"trace2", "phase": "decode", "domain":"code"}])
        x = aggregate(self.p, 512, 10, 2, 1)
        a = next(g for g in x["groups"] if g["scope"] == "all")
        self.assertEqual(a["routing_visits"], 40)
        self.assertEqual(a["layers"][0]["counts"][511], 2)
        self.assertEqual(a["layers"][0]["zero_observed"], list(range(502)))
        self.assertEqual(a["layers"][0]["low_observed"], list(range(502,512)))
        self.assertEqual([r["total_tokens"] for r in x["cumulative_coverage"]], [1,2])
        o = self.root / "out"
        r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "route_map.py"), str(self.p), str(o)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("synthetic:", r.stdout)
        self.assertTrue((o / "expert_counts.tsv").read_text().startswith("scope\tphase"))
        self.assertEqual(json.loads((o / "expert_map.json").read_text())["provenance"]["data_kind"], "synthetic")

    def test_invalid_rows(self):
        for v, msg in [
            (np.zeros((1,2,9),dtype="uint16"), "expected"),
            (np.zeros((1,2,10),dtype="float32"), "integer"),
            (np.zeros((1,2,10),dtype="uint16"), "duplicate"),
            (np.full((1,2,10),512,dtype="uint16"), "out of range"),
        ]:
            np.save(self.root / "trace1.npy", v)
            self.put([self.base])
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError,msg):
                aggregate(self.p,512,10,1)

    def test_bad_provenance_and_duplicate(self):
        np.save(self.root / "trace1.npy", self.data)
        for rows, msg in [
            ([self.base,self.base], "duplicate trace_id"),
            ([self.base,self.base | {"trace_id":"different"}], "duplicate npy"),
            ([self.base | {"layer_ids":[3,3]}], "unique"),
            ([self.base | {"provenance":{}}], "provenance"),
        ]:
            self.put(rows)
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError,msg):
                aggregate(self.p,512,10,100)


if __name__ == "__main__":
    unittest.main()
