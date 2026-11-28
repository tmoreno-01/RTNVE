import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from stability_200_triplet import TRIPLET, phase_weights, FUSION_WEIGHTS, planned_calls, StabilityController
from animatediff_long_context import uniform_contexts

class StabilityTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual([(r["dynamic_conditioning"],r["weighted_temporal_fusion"]) for r in TRIPLET],
                         [(False,False),(True,False),(True,True)])
        for r in TRIPLET:
            self.assertEqual((r["frames"],r["width"],r["height"],r["seed"],r["guidance"],r["steps"],r["loop"],r["overlap"]),
                             (200,1280,720,1223,5.,20,"R-P",4))
            self.assertEqual(r["prompt"],TRIPLET[0]["prompt"])
            self.assertEqual(r["negative"],TRIPLET[0]["negative"])
    def test_conditioning(self):
        for i in range(20):
            w=phase_weights(i)
            self.assertAlmostEqual(sum(w),1.)
            self.assertGreaterEqual(w[0],.19)
            self.assertTrue(all(x>=0 for x in w))
        self.assertEqual(phase_weights(0),(.8,.2,0.))
        self.assertAlmostEqual(phase_weights(19)[2],.6)
    def test_fusion_coverage(self):
        self.assertEqual(FUSION_WEIGHTS,FUSION_WEIGHTS[::-1])
        self.assertEqual(planned_calls(),340)
        for step in range(20):
            sums=[0.]*200
            for window in uniform_contexts(step,200,16,1,4,"R-P"):
                for frame,w in zip(window,FUSION_WEIGHTS):
                    sums[frame]+=w
            self.assertTrue(all(w>0 for w in sums))
    def test_weighted_controller_with_mock_unet(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in syntax-only CI")
        from types import SimpleNamespace
        class MockUNet:
            def forward(self,sample,timestep,**kwargs):
                return SimpleNamespace(sample=torch.ones_like(sample)*3)
        pos=[torch.zeros(1,77,4) for _ in range(3)]
        control=StabilityController(MockUNet(),20,pos,pos[0],True,True)
        sample=torch.zeros(2,4,20,2,2)
        result=control.forward(sample,0).sample
        self.assertTrue(torch.allclose(result,torch.full_like(sample,3)))
        self.assertEqual(control.step,1)
