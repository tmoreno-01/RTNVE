import sys
import unittest
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from a1111_match_diagnostic import QUAD,midpoint_update
from stability_200_triplet import planned_calls
class A1111DiagnosticTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual([(r["kdiff"],r["frame_noise"],r["native_emphasis"]) for r in QUAD],
                         [(False,False,False),(True,False,False),(True,True,False),(True,True,True)])
        self.assertEqual(QUAD[0]["prompt"],"strange looking people, cars driving,( High angle view of people walking around new york city, cctv:1.2),  shattering, ripping apart, destruction, leaves, plants growing, tearing")
        for r in QUAD:
            self.assertEqual((r["seed"],r["guidance"],r["overlap"],r["negative"]),(114,5.,4,"nsfw, naked, duplicates, zoom, pan"))
            self.assertEqual((r["frames"],r["width"],r["height"],r["steps"]),(100,1280,720,20))
            for key in ("prompt","negative","seed","guidance","overlap"):
                self.assertEqual(r[key],QUAD[0][key])
            self.assertGreater(planned_calls(r["frames"],r["steps"],r["overlap"]),0)
    def test_midpoint(self):
        value,h=midpoint_update(2.,1.,None,2.,1.,None,0.)
        self.assertAlmostEqual(h,math.log(2))
        self.assertAlmostEqual(value,1.25)
        final,_=midpoint_update(value,3.,1.,1.,0.,h,None)
        self.assertEqual(final,3.)
