import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from reference_300_triplet import TRIPLET,MEDIUM,HIGH,reference_weights
from stability_200_triplet import planned_calls,TRIPLET as OLD

class Reference300Tests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual([(r["seed"],r["overlap"]) for r in TRIPLET],[(5781121,6),(711342,4),(5781121,6)])
        self.assertEqual([r["prompt"] for r in TRIPLET[:2]],[MEDIUM,HIGH])
        self.assertEqual([r["weighted_temporal_fusion"] for r in TRIPLET],[False,False,True])
        for r in TRIPLET:
            self.assertEqual((r["frames"],r["width"],r["height"],r["steps"],r["guidance"],r["negative"],r["loop"]),(300,1280,720,20,6.,"nsfw","R-P"))
        self.assertEqual([planned_calls(300,20,r["overlap"]) for r in TRIPLET],[600,500,600])
        self.assertEqual(planned_calls(),340)
        self.assertEqual(OLD[0]["guidance"],5.)
    def test_schedule(self):
        for i in range(20):
            weights=reference_weights(i)
            self.assertAlmostEqual(sum(weights),1.)
            self.assertTrue(all(x>=0 for x in weights))
        self.assertAlmostEqual(reference_weights(0)[0],.35)
        self.assertAlmostEqual(reference_weights(19)[0],.10)
