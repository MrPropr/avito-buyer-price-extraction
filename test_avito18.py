"""Checks on artificial data. No Avito dialogues required."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
from scipy import sparse
import avito18 as U


def batch():
    # Four buyer price anchors, two alternative spans at one of them, one repeated amount.
    d=NS(families=[(0,'total')]*4+[(0,'hour'),(1,'total')],
         money=np.array([100.,120.,120.,140.,130.,500.]))
    b=NS(a=np.arange(6),h=np.array([0,0,0,0,0,1]),n=3,rows=np.arange(3),
         doc=np.array([0,0,0,0,0,1]),ids=np.arange(6),
         ix=np.array([0,1,1,2,3,4,5]),lit=np.array([0,1,2,1,3,4,5]),
         gold=np.array([0,1,0,0,0,0.]),miss=np.array([0,0,1]),
         boundary=np.arange(14,dtype=float).reshape(7,2)/9,
         out=np.array([[1.,0.,1.],[1.,1.,0.],[1.,0.,0.]]),
         weight=np.array([1.,.65,1.]),x=np.eye(6,dtype=np.float32),
         lex=sparse.csr_matrix(np.ones((6,1),np.float32)))
    U.layout(d,b)
    U.censored(b,np.array(['120','NONE','outside']))
    return b


class TestU(unittest.TestCase):
    def test_conditional_maximum(self):
        b=batch()
        np.testing.assert_array_equal(b.g,[0,1,1,2,3,4])
        np.testing.assert_array_equal(b.eligible,[0,1,0,0,0])
        np.testing.assert_allclose(b.censor_weight,[0,.5,.5,0,.65])
        self.assertEqual(b.info,(1,1,1))

    def test_repetition_and_mass(self):
        b=batch()
        w=np.zeros(12)
        flat,events,_,_=U.infer(b,w,0.)
        self.assertAlmostEqual(events[0],events[1]+events[2])
        self.assertAlmostEqual(flat[1]+flat[2],events[1]+events[2])
        joint,_,_,_=U.infer(b,w,U.MIX)
        self.assertGreater(joint[3],joint[0])
        self.assertAlmostEqual(flat[4],joint[4])
        self.assertAlmostEqual(flat.sum(),joint.sum())

    def test_gradient(self):
        b=batch()
        w=np.linspace(-.25,.31,12)
        for mix in [0.,U.MIX]:
            _,der=U.objective(b,w,mix)
            eps=.001
            finite=np.array([(U.objective(b,w+v,mix)[0]-U.objective(b,w-v,mix)[0])/(2*eps)
                             for v in np.eye(len(w))*eps])
            np.testing.assert_allclose(der,finite,atol=4.e-5,rtol=6.e-5)

    def test_actions(self):
        for start,options,expected in [
            ('NONE',{},'NONE'),('NONE',{'1':.38},'NONE'),('NONE',{'1':.9},'1'),
            ('1',{'1':.20},'NONE'),('1',{'1':.4,'2':.45},'1'),
            ('1',{'1':.3,'2':.8},'2'),('1',{'2':.8},'1')]:
            self.assertEqual(U.route(start,options,.37),expected)

    def test_safe_changes(self):
        pool={m:{'1':.55} for m in ('U1','U2','U3','U4','U4_noT')}
        pool['U4_noT']['1']=.2
        a=U.select_row('NONE','NONE',pool,.37,True)
        self.assertEqual(a['U4'],'1')
        self.assertEqual(a['U_safe'],'NONE')
        b=U.select_row('NONE','NONE',pool,.37,False)
        self.assertEqual(b['U4'],'NONE')
        self.assertEqual(b['U_all'],'1')

    def test_output_metric(self):
        rows=[dict(target='12,5к',Stable='12500',vertical='Services'),
              dict(target='12',Stable='12',vertical='Services'),
              dict(target='NONE',Stable='NONE',vertical='Services')]
        s=U.L.performance(rows,['Stable'])[3]
        self.assertEqual((s['F1'],s['wrong'],s['C']),(.5,1,1))

    def test_expert_inputs_ignore_outcomes(self):
        d=NS(category=np.array([3,0]),support=np.array([2,1]),mult=np.ones(3),
             extra=np.ones((3,37)),sa=np.arange(3))
        p=np.array([.4,.3,.9])
        b=NS(doc=np.array([0,0,1]),ids=np.arange(3),span=np.arange(3),anchor=np.array([0,0,2]),
             guard=np.array([0,0,2]),p=p,q=p,zero=p,none=1-p,miss=p*.05,
             t0=p,t=p,u0=p,u1=p,u2=p,u3=p,role=p,form=p)
        old={k:U.stack_features(d,b,k) for k in (*U.SINGLE,'R_cal','Stable_T','U4_noT','U4')}
        b.t=b.t0=p*0
        for k,(prior,x) in old.items():
            new_prior,new=U.stack_features(d,b,k)
            self.assertEqual(np.array_equal(x,new),k not in ('U4','Stable_T'))
            self.assertTrue(np.array_equal(new_prior,prior))
            np.testing.assert_array_equal(x[-1],new[-1])


if __name__=='__main__':
    unittest.main()
