import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from sidetrack_temporal import TESTS,REGULAR_TESTS,LINEAR_TESTS,HIGH_RES_TESTS,final_preset,latent_shape,windows_for,planned_calls
from sidetrack_legacy_control import legacy_variant
class TemporalTests(unittest.TestCase):
    def test_coverage(self):
        for mode in (False,True):
            for s in range(20):
                w=windows_for(s,100,mode)
                self.assertEqual({i for row in w for i in row},set(range(100)))
                self.assertTrue(all(len(row)==16 for row in w))
            self.assertGreater(planned_calls(100,20,mode),160)
    def test_irregular(self):
        w=windows_for(0,100,True)
        gaps=[(w[(i+1)%len(w)][0]-w[i][0])%100 for i in range(len(w))]
        self.assertGreater(len(set(gaps)),1)
        self.assertEqual(sum(gaps),100)
        self.assertEqual(w,windows_for(0,100,True))
        self.assertNotEqual(w,windows_for(1,100,True))
    def test_prompt(self):
        for key in ("prompt","negative","seed","guidance","width","height"):
            self.assertEqual(TESTS[0][key],TESTS[1][key])

    def test_regular_only(self):
        self.assertEqual([r["overlap"] for r in REGULAR_TESTS],[4,8])
        self.assertTrue(all(not r["irregular"] for r in REGULAR_TESTS))
        self.assertEqual(planned_calls(100,20,False,4),160)
        for step in range(20):
            self.assertEqual({i for row in windows_for(step,100,False,4) for i in row},set(range(100)))

    def test_linear_test_isolates_schedule(self):
        ref=LINEAR_TESTS[0]
        for key,value in TESTS[0].items():
            if key not in ("name","filename"):
                self.assertEqual(ref[key],value)
        self.assertEqual(ref["beta_schedule"],"linear")
        self.assertEqual(ref["num_train_timesteps"],1000)
        self.assertEqual(planned_calls(100,20,False,8),240)

    def test_high_resolution_only_changes_dimensions_and_seed(self):
        ref=HIGH_RES_TESTS[0]
        for key,value in LINEAR_TESTS[0].items():
            if key not in ("name","filename","width","height","seed"):
                self.assertEqual(ref[key],value)
        self.assertEqual((ref["width"],ref["height"],ref["seed"]),(1536,864,1889))
        self.assertEqual(ref["width"]*9,ref["height"]*16)
        self.assertEqual(latent_shape(ref,100),(1,4,100,108,192))
        self.assertEqual(latent_shape(LINEAR_TESTS[0],100),(1,4,100,90,160))
        self.assertEqual(planned_calls(ref["frames"],ref["steps"],False,ref["overlap"]),240)

    def test_both_engines_share_high_resolution_parameters(self):
        ref=HIGH_RES_TESTS[0]
        legacy=legacy_variant(high_resolution=True)
        for key in ("width","height","seed","frames","overlap"):
            self.assertEqual(legacy[key],ref[key])
        self.assertEqual(legacy_variant()["overlap"],4)
        self.assertEqual(legacy_variant(True)["overlap"],8)
        self.assertEqual(legacy_variant(True)["seed"],114)

    def test_final_pairs(self):
        from favourite_300_triplet import SIDETRACK,NEGATIVE
        self.assertEqual(final_preset(1,"RTNVE")["prompt"],SIDETRACK)
        self.assertEqual(final_preset(1,"RTNVE")["negative"],NEGATIVE)
        names=set()
        for pair,seed in enumerate((114,731,1223),1):
            a=final_preset(pair,"A1111")
            b=final_preset(pair,"RTNVE")
            for k in ("prompt","negative","seed","frames","width","height","fps","steps","guidance","context","overlap","stride","loop"):
                self.assertEqual(a[k],b[k])
            self.assertEqual((b["seed"],b["frames"],b["width"],b["height"]),(seed,300,1280,720))
            self.assertEqual(latent_shape(b,300),(1,4,300,90,160))
            self.assertEqual(b["beta_schedule"],"linear")
            self.assertFalse(b["irregular"])
            self.assertTrue(b["weighted_temporal_fusion"])
            self.assertEqual((b["context"],b["overlap"],b["loop"]),(16,8,"R-P"))
            for step in range(20):
                self.assertEqual({i for w in windows_for(step,300,False,8) for i in w},set(range(300)))
            self.assertTrue(all(r["filename"].endswith("_300f_1280x720.mp4") for r in (a,b)))
            names.update((a["filename"],b["filename"]))
        self.assertEqual(len(names),6)
