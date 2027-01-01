from unittest import TestCase
import numpy as np
from ecgathlon.c4 import verification as v
from ecgathlon.c4.scale_control import draw, visible_read, geometry
from ecgathlon.c4.interventions import FACTORS, render
from ecgathlon.synthetic import signal


def case(i):
    return dict(id=str(i),patient='p'+str(i),sex='F',age=42,
                alvo=dict(fc_bpm=67.5,qt_ms=400,eixo_qrs=90,qrs_ms=90+i))


class Verification(TestCase):
    def test_pairs(self):
        rows=[case(i) for i in range(11)]
        rows[-1]['alvo']['fc_bpm']=67.6
        p=v.draw_pairs(rows,seed=77)
        self.assertEqual(p,v.draw_pairs(rows[::-1],seed=77))
        self.assertEqual(len(p),5)
        self.assertEqual(len(set(sum(p,()))),10)
        for kw in [dict(count=6),dict(excluded=['p1'])]:
            with self.assertRaises(ValueError):
                v.draw_pairs(rows,seed=77,**kw)
        with self.assertRaises(ValueError):
            v.draw_pairs(rows+rows[:1],seed=77)

    def test_exact_and_ties(self):
        self.assertEqual(v.sign_flip([1,2,3,0],seed=3)['p'],.125)
        self.assertEqual(v.sign_flip([1,-1],seed=3)['p'],.75)
        self.assertEqual(v.sign_flip([0]*20,seed=3)['p'],1)
        self.assertEqual(v.sign_flip([1]*35,seed=3,draws=999)['p'],.001)
        self.assertFalse(v.specificity_pass(dict(mean=1,p=.0001),family=5))

    def test_swaps(self):
        y={r['id']:r['alvo'] for r in (case(0),case(30))}
        p=[('0','30')]
        z=v.contributions(p,y,y)[0]
        self.assertGreater(z,0)
        self.assertAlmostEqual(v.contributions(p,{'0':y['30'],'30':y['0']},y)[0],-z)
        self.assertEqual(v.contributions(p,{'0':{},'30':{}},y),[0])
        with self.assertRaises(ValueError):
            v.contributions(p*2,y,y)

    def test_joint(self):
        pred=np.tile([100,50,50,100,125,125,100],(44,1)).astype(float)
        pred[:4,1]=np.nan
        r=v.evidence([100]*44,pred,family=5)
        self.assertEqual(r['joint'],40)
        self.assertLess(r['lower'],.8)
        self.assertEqual(v.evidence([100],[[100]*7],family=5)['joint'],0)
        self.assertGreater(v.lower(44,44,.01),.8)

    def test_resolution(self):
        for w,s in FACTORS.values():
            self.assertAlmostEqual(geometry(w,s)[2],75)
        x=signal(75)
        for a,b in zip(draw(x,1,1),render(x,1,1)):
            np.testing.assert_equal(a,b)
        self.assertEqual(visible_read(draw(x,.5,.5))[1],visible_read(draw(x,1,1))[1])
        self.assertEqual(visible_read([np.full((1632,1120),255,np.uint8)]*4),[None]*4)

    def test_relative(self):
        self.assertEqual(v.relative(50,50),0)
        self.assertEqual(v.relative(100,50),100)
        self.assertEqual(v.relative(0,60),-150)
        with self.assertRaises(ValueError):
            v.relative(100,100)
