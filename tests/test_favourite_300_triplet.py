import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from favourite_300_triplet import TRIPLET,DIAGNOSTIC,NEGATIVE,HIGHERCAR,SIDETRACK,WALKING
from stability_200_triplet import planned_calls
class FavouriteTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual([r["seed"] for r in TRIPLET],[5781121,114,51124])
        self.assertEqual([r["prompt"] for r in TRIPLET],[HIGHERCAR,SIDETRACK,WALKING])
        for r in TRIPLET:
            self.assertEqual((r["frames"],r["width"],r["height"]),(300,1280,720))
            self.assertEqual((r["guidance"],r["negative"],r["overlap"]),(5.,NEGATIVE,4))
            self.assertEqual(planned_calls(r["frames"],r["steps"],r["overlap"]),500)
    def test_diagnostic(self):
        a,b=DIAGNOSTIC
        for key in ("prompt","negative","seed","frames","steps","guidance","overlap"):
            self.assertEqual(a[key],b[key])
        self.assertEqual((a["width"],a["height"],b["width"],b["height"]),(1280,720,720,1280))
        self.assertEqual(a["frames"],100)
        self.assertEqual(planned_calls(100,20,4),160)
