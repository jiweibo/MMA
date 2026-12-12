import json, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common import effective_bandwidth_gbs, median, mad, percentile
class Tests(unittest.TestCase):
    def test_profiles(self):
        for name,cc in (("h20.json",[9,0]),("6000d.json",[12,0])):
            c=json.loads((ROOT/"configs"/name).read_text())
            self.assertEqual(c["hardware"]["compute_capability"],cc)
            self.assertEqual(set(c["implementations"]),{"cuda","cute","triton","tilelang"})
    def test_stats(self):
        self.assertEqual(median([1,2,3,4,100]),3)
        self.assertEqual(mad([1,2,3,4,100]),1)
        self.assertEqual(percentile([1,2,3,4,5],95),4.8)
    def test_bandwidth(self):
        self.assertAlmostEqual(effective_bandwidth_gbs(1024,256,1),1.048576)
if __name__=="__main__": unittest.main()
