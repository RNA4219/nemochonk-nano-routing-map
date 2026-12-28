import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import analyze_domain_localization as adl


class TestDomainLocalization(unittest.TestCase):
    def test_token_count_scale_invariance(self):
        rng = np.random.default_rng(42)
        c_ja = rng.integers(10, 500, size=(4, 32)).astype(np.float64)
        c_code = rng.integers(10, 500, size=(4, 32)).astype(np.float64)
        c_math = rng.integers(10, 500, size=(4, 32)).astype(np.float64)

        r1 = adl.analyze_localization(
            {"ja": c_ja, "code": c_code, "en_math": c_math},
            layer_ids=[0, 1, 2, 3],
        )
        # Scale domains by wildly different factors (1x, 100x, 7x): normalized localization must be identical!
        r2 = adl.analyze_localization(
            {"ja": c_ja * 1.0, "code": c_code * 100.0, "en_math": c_math * 7.0},
            layer_ids=[0, 1, 2, 3],
        )
        for l1, l2 in zip(r1["per_layer"], r2["per_layer"]):
            self.assertAlmostEqual(l1["jsd_bits"], l2["jsd_bits"], places=5)
            self.assertEqual(l1["shared_universal_experts"], l2["shared_universal_experts"])
            for d in ("ja", "code", "en_math"):
                self.assertEqual(l1["domains"][d]["spec50_count"], l2["domains"][d]["spec50_count"])
                self.assertAlmostEqual(l1["domains"][d]["spec50_mass_pct"], l2["domains"][d]["spec50_mass_pct"], places=3)

    def test_jsd_extremes_identical_vs_disjoint(self):
        # Layer 0: identical across all 4 domains -> JSD == 0, all experts shared
        # Layer 1: completely disjoint 4 experts per domain -> JSD == log2(4) == 2.0, 100% specialist mass
        E = 16
        counts = {d: np.zeros((2, E), dtype=np.float64) for d in ("ja", "code", "en_math", "tools_reasoning")}
        for di, d in enumerate(counts):
            counts[d][0, :] = 100.0
            counts[d][1, di * 4 : (di + 1) * 4] = 100.0

        rep = adl.analyze_localization(
            counts,
            layer_ids=[3, 7],
            mixer_by_layer={3: "linear_attention", 7: "full_attention"},
            spatial_bins=4,
        )
        l0, l1 = rep["per_layer"]
        self.assertAlmostEqual(l0["jsd_bits"], 0.0, places=5)
        self.assertEqual(l0["shared_universal_experts"], E)
        self.assertAlmostEqual(l1["jsd_bits"], math.log2(4), places=5)
        self.assertAlmostEqual(l1["nmi_pct"], 100.0, places=2)
        self.assertEqual(l1["shared_universal_experts"], 0)
        for d in counts:
            self.assertEqual(l1["domains"][d]["spec50_count"], 4)
            self.assertAlmostEqual(l1["domains"][d]["spec50_mass_pct"], 100.0, places=2)
        # Disjoint contiguous blocks must produce high spatial chi2!
        self.assertGreater(rep["spatial_clustering"]["ja"]["chi2_vs_uniform"], 10.0)
        # FULL layer (7) > adjacent LIN layer (3)
        fv = rep["mixer_comparison"]["full_vs_adjacent_linear"]
        self.assertEqual(fv["count_full_higher_than_adjacent_lin"], 1)
        self.assertGreater(fv["mean_diff_bits"], 1.5)

    def test_svg_and_markdown_render_and_cli(self):
        repo_root = Path(__file__).resolve().parents[1]
        em_path = repo_root / "results" / "expert_map.json"
        lm_path = repo_root / "metadata" / "layer_id_mapping.json"
        if not em_path.exists():
            self.skipTest("expert_map.json not present")

        with tempfile.TemporaryDirectory() as td:
            rc = adl.main(
                [
                    "--expert-map",
                    str(em_path),
                    "--layer-mapping",
                    str(lm_path),
                    "--out-dir",
                    td,
                ]
            )
            self.assertEqual(rc, 0)
            td_path = Path(td)
            data = json.loads((td_path / "domain_localization.json").read_text(encoding="utf-8"))
            self.assertEqual(data["config"]["num_layers"], 28)
            self.assertEqual(data["config"]["num_experts"], 512)
            fv = data["mixer_comparison"]["full_vs_adjacent_linear"]
            self.assertEqual(fv["count_full_higher_than_adjacent_lin"], 8)
            self.assertEqual(fv["total_full_layers"], 8)
            svg = (td_path / "domain_localization_heatmap.svg").read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg "))
            self.assertIn("</svg>", svg)
            self.assertIn("L34", svg)
            # Ensure no local absolute Windows/Linux home paths leak into JSON
            raw_json = (td_path / "domain_localization.json").read_text(encoding="utf-8")
            self.assertNotIn("C:\\", raw_json)
            self.assertNotIn("/home/", raw_json)


if __name__ == "__main__":
    unittest.main()
