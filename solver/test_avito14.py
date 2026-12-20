"""Numerical, isolation and scenario checks for T. All dialogues are invented."""
import unittest
import itertools
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

import avito14 as T
from test_avito12 import toy


def check_grad(array, grad, evaluate, eps=1.e-5, tol=2.e-5):
    for ix in np.ndindex(array.shape):
        saved = array[ix]
        array[ix] = saved+eps
        plus = evaluate()
        array[ix] = saved-eps
        minus = evaluate()
        array[ix] = saved
        np.testing.assert_allclose(grad[ix],(plus-minus)/(2*eps),atol=tol)


class Numerics(unittest.TestCase):
    def test_gru(self):
        rng = np.random.default_rng(4)
        x,a,u,g = [rng.normal(size=shape)*.35 for shape in [(4,3,3),(3,6),(2,6),(4,2)]]
        h,cache = T.recurrent(x,a,u)
        for w,grad in zip((x,a,u),T.backward(g,cache,a,u)):
            check_grad(w,grad,lambda: (T.recurrent(x,a,u)[0]*g).sum())

    def test_path_derivatives(self):
        rng = np.random.default_rng(611)
        a,b = [softmax(rng.normal(size=(3,7)),axis=1) for _ in range(2)]
        c = b[:,6]*np.array([1,0,1])
        b[:,6] -= c
        w = rng.normal(size=(7,7))*.35
        z,g = rng.normal(size=(2,3))
        context = a,b,c
        pred,cache = T.chain(z,context,w)
        for v,grad in zip((z,w),T.chain_grad(g,context,cache)):
            check_grad(v,grad,lambda: T.chain(z,context,w)[0]@g)
        for h in range(3):
            mass,active = 0.,0.
            for i,j,k in itertools.product(range(7),repeat=3):
                q = a[h,i]*(b[h,k]+(k==6)*c[h])*np.exp(w[i,j]+w[j,k])
                if j==4:
                    q *= 6*np.exp(z[h])
                    if k!=6 or c[h]==0:
                        active += q
                mass += q
            self.assertAlmostEqual(expit(pred[h]),active/mass)

    def test_correction_vs_rejection(self):
        z = np.full(3,2.)
        b = SimpleNamespace(cues=np.zeros((3,2,7)),corrected=np.array([False,False,True]))
        b.cues[[0,1,2],1,[5,6,6]] = 12.
        p = expit(T.chain(z,T.state_inputs(b),np.zeros((7,7)))[0])
        np.testing.assert_allclose(p[:2],expit(2.))
        self.assertLess(p[2],.001)

    def test_unordered_inner_rows_with_empty_dialogue(self):
        b = SimpleNamespace(ids=np.array([2,5,7,13]),n=4,doc=np.array([2,2,3,0]))
        ids,scores = T.top(b,np.array([.1,.7,.9,.4]))
        np.testing.assert_array_equal(ids,[13,-1,5,7])
        np.testing.assert_allclose(scores,[.4,0.,.7,.9])


class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chats,cls.y,cls.parts = toy()
        fake,meta = T.grammar()
        cls.chats = chats
        raw = T.features(chats+fake)
        cls.d = T.hydrate(SimpleNamespace(**raw),chats,(fake,meta))

    def test_pair_gradients_and_offsets(self):
        d = self.d
        self.assertEqual((len(d.cf),len(d.probe)),(384,96))
        self.assertFalse(set(d.cf)&set(d.probe))
        x,skip = np.zeros((len(d.doc),64),T.F),np.zeros((len(d.doc),1),T.F)
        b = T.counterfactual_batch(d,np.arange(192)[::-1],x,skip)
        grad = T.head_gradient(b,T.init_heads(T.init_net(d,66)),True)
        for key in ['w','form','outside']:
            self.assertFalse(grad[key][:,:2].any())
            self.assertTrue(grad[key][:,2:].any())
        self.assertFalse(grad['trans'][0].any())
        self.assertTrue(grad['trans'][1].any())
        all_chats = self.chats+T.grammar()[0]
        for a,item,i,l,r in d.spans:
            s,t = all_chats[d.doc[a]].turns[i]
            self.assertFalse(s)
            self.assertEqual(t[l:r],d.names[item])

    def test_held_targets_cannot_change_fits(self):
        d,y = self.d,self.y
        tr = T.R.training_rows(self.parts,(0,))
        held = self.parts[0]
        text = T.fold_text(d,tr,held)
        corrupt = y.copy()
        corrupt[held] = 'fake target'
        with threadpool_limits(1):
            def forecast(labels):
                return list(T.train_heads(d,tr,held,labels,text,61))
            first,second = forecast(y),forecast(corrupt)
        self.assertEqual([r[0] for r in first],list(T.EPOCHS))
        for a,b in zip(first,second,strict=True):
            for j in (1,2,3):
                np.testing.assert_array_equal(a[j],b[j])

    def test_no_outer_label_in_inner_tuning(self):
        d,y,parts = self.d,self.y,self.parts
        blocks = {}
        for omit,tr,held in T.job_list(parts,{},'repeat'):
            rows = held[d.serv[held]]
            b = T.Sample(d,rows)
            counts = np.bincount(b.doc,minlength=b.n)+2.
            z = np.tile((1./counts)[T.layout(b)][None,:,None],(3,1,4))
            p,out,null = np.split(z,[len(b.ids),len(b.ids)+b.n],axis=1)
            blocks[omit] = SimpleNamespace(rows=rows,train=tr,a=b,p=p,out=out,null=null)
        altered = y.copy()
        altered[parts[0]] = 'other target'
        def tune(labels):
            masked,slices = T.tuning_inputs(d,blocks,parts,(0,),labels)
            self.assertTrue(all(v is None for v in masked[parts[0]]))
            return T.tune(d,masked,slices)
        self.assertEqual(tune(y),tune(altered))
        blocks[(0,1)].train = np.r_[blocks[(0,1)].train,parts[0]]
        with self.assertRaises(AssertionError):
            tune(y)


if __name__=='__main__':
    unittest.main()
