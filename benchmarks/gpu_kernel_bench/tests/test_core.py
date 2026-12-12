import json
import unittest
from pathlib import Path
from benchmarks.gpu_kernel_bench.gkbench.config import validate
from benchmarks.gpu_kernel_bench.gkbench.metrics import logical_bytes, effective_bandwidth_gbs
from benchmarks.gpu_kernel_bench.gkbench.stats import median, mad, percentile

ROOT = Path(__file__).resolve().parents[1]
class CoreTests(unittest.TestCase):
    def test_profiles(self):
        for name in ("h20.json", "6000d.json"):
            cfg = json.loads((ROOT / "configs" / name).read_text())
            bindings = json.loads((ROOT / "configs" / cfg["bindings_file"]).read_text())
            cfg["backends"] = bindings
            self.assertEqual(validate(cfg), [])
        self.assertEqual(json.loads((ROOT / "configs/6000d.json").read_text())["hardware"]["expected_compute_capability"], [12,0])
    def test_traffic(self):
        self.assertEqual(logical_bytes(1024,256,2), 1024*256*4)
        self.assertAlmostEqual(effective_bandwidth_gbs(1024,256,1), 1.048576)
    def test_statistics(self):
        self.assertEqual(median([1,2,3,4,100]), 3)
        self.assertEqual(mad([1,2,3,4,100]), 1)
        self.assertEqual(percentile([1,2,3,4,5],95), 4.8)
if __name__ == "__main__": unittest.main()
