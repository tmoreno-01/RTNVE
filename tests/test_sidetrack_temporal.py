import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from sidetrack_temporal import TESTS,REGULAR_TESTS,LINEAR_TESTS,windows_for,planned_calls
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
