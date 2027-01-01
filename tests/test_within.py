from unittest import TestCase
import numpy as np
from ecgathlon.c4.within import anchors, rotate, warp, stimuli, responses
from ecgathlon.c4.separate import (differences, evaluate_fields, exposure_counts,
                                   lower_ratio, decide)
from ecgathlon.synthetic import signal


class Engineering(TestCase):
    def test_axis(self):
        x = signal()
        y = rotate(x, 30)
        np.testing.assert_allclose(y[2],y[1]-y[0],atol=1e-7)
        np.testing.assert_allclose(y[3:6].sum(0),0,atol=1e-7)
        np.testing.assert_array_equal(y[6:],x[6:])
        np.testing.assert_allclose(rotate(y,-30),rotate(x,0),atol=1e-7)

    def test_warp(self):
        x = signal()
        c = anchors(x)
        np.testing.assert_allclose(warp(x,c,0),x,atol=1e-7)
        y = warp(x,c,16)
        np.testing.assert_array_equal(y[:,c],x[:,c])
        mask = np.min(abs(np.arange(5000)[:,None]-c),axis=1)>=60
        np.testing.assert_array_equal(y[:,mask],x[:,mask])
        with self.assertRaises(ValueError):
            warp(x,[30,60,80],12)
        with self.assertRaises(ValueError):
            stimuli(np.zeros_like(x))

    def test_memory_and_wrap(self):
        v = {k:[70,80,400,150] for k in stimuli(signal())}
        self.assertEqual(responses(v),(False,False))
        v['axis_plus'][3] = -150
        v['qrs_plus'][1] = 112
        self.assertEqual(responses(v),(True,True))
        v['qrs_plus'][1] = None
        self.assertEqual(responses(v),(True,False))


class Evidence(TestCase):
    def test_single_specialists(self):
        y = np.tile([[75,-30],[150,60]], (128,1,1))
        for col, field in enumerate(('qrs','axis')):
            x = y.copy()
            x[:,:,col] = 10
            out = evaluate_fields(y,x,family=5,seed=9)
            self.assertFalse(out[field]['passed'])
            self.assertTrue(out[('axis','qrs')[col]]['passed'])

    def test_bound(self):
        d = np.ones(512)
        self.assertLess(lower_ratio(.1*d,d,.01),.1)
        self.assertGreater(lower_ratio(d,d,.01),.8)
        y = np.array([[[80,179],[120,-179]]])
        x = np.full_like(y,np.nan,dtype=float)
        gain, gap = differences(y,x)
        self.assertAlmostEqual(gap[0,1],2/17)
        np.testing.assert_array_equal(gain,0)

    def test_exposure(self):
        flags=dict(qa=True,reason=False,anterior=False,instruct=False)
        self.assertEqual(exposure_counts(['a'],{'a':flags})['flagged'],1)
        with self.assertRaises(ValueError):
            exposure_counts(['a','a'],{'a':flags})
        with self.assertRaises(ValueError):
            exposure_counts(['b'],{'a':flags})

    def test_joint(self):
        f = dict.fromkeys(['qrs','axis'],dict(lower=.2,sign_p=.001))
        good = np.ones(128,bool)
        controls = dict.fromkeys(['constant','age_sex','blank'],good*10)
        self.assertTrue(decide(f,good,controls,good,good,family=5)['statistical_pass'])
        self.assertFalse(decide(f,good,controls,good,~good,family=5)['statistical_pass'])
