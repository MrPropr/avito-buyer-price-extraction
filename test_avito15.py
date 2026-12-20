"""Tests for R+. Synthetic conversations only, without a private corpus."""
from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import avito15 as U
from test_avito12 import toy


def synthetic(d,folds):
    blocks = {}
    for omit,rows in U.R.jobs(folds,{},'repeat'):
        if len(omit)>2:
            continue
        ids = np.flatnonzero(np.isin(d.dc,rows))
        doc = np.searchsorted(rows,d.dc[ids])
        spans = np.zeros(len(d.dc),int)
        spans[d.literal] = np.arange(len(d.literal))
        p = (.20+(ids%5)*.15)/np.bincount(doc)[doc]
        mass = np.bincount(doc,weights=p,minlength=len(rows))
        best = U.S.ranked(p,ids,doc,len(rows))[:,0]
        initial = np.where(rows%3==0,best,-1)
        fixed = np.column_stack([initial,initial])
        if len(omit)==1:
            fixed = np.column_stack([fixed,initial,best])
        b = dict(ids=ids,rows=rows,features=p[:,None],q=p,zero=p,full=p,
            full_none=.99-mass,full_missing=np.full(len(rows),.01),span=spans[ids],
            teacher=np.column_stack([p,p])*(d.v[d.dc[ids]]==U.FOCUS)[:,None],fixed=fixed)
        b['frame'] = U.R.framing(d,b,b,fixed,'full')
        blocks[omit] = b
    return blocks


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chats,cls.y,cls.folds = toy()
        t = U.T.hydrate(SimpleNamespace(**U.T.features(chats)),chats,([],[]))
        cls.d = U.describe(U.input_view(t,chats))
        cls.blocks = synthetic(cls.d,cls.folds)

    def test_excluded_outcomes_are_invisible(self):
        altered = self.y.copy()
        altered[self.folds[0]] = 'held-label-changed'
        with threadpool_limits(limits=1):
            a,b = [U.experiment(self.d,y,self.folds,self.blocks,(0,)) for y in (self.y,altered)]
        for key in a[0]:
            np.testing.assert_array_equal(a[0][key],b[0][key])
        self.assertEqual(a[1:],b[1:])
        v = a[0]
        v.update(surfaces=self.d.names[v['ids_in']],offsets=self.d.offsets[v['spans']])
        rows,changes = U.records(self.d.chats,v,1)
        self.assertEqual(len(rows),len(self.folds[0]))
        self.assertTrue(changes)
        self.assertTrue(all('target' not in r for r in rows))

    def test_double_exclusion_and_mask(self):
        items,labels,*_ = U.inner(self.d,self.folds,self.blocks,(2,),self.y)
        self.assertEqual(len(items),4)
        for b,rows,block in items:
            self.assertIs(b,self.blocks[tuple(sorted((2,block)))])
            self.assertFalse(np.intersect1d(rows,self.folds[2]).size)
        self.assertTrue(all(t is None for t in labels[self.folds[2]]))
        train = U.join(items,self.d)
        with self.assertRaises(AssertionError):
            U.labels_for(self.d,train,U.point(self.d,train,0),self.y)

    def test_pair_features_are_antisymmetric_and_separate(self):
        rows = self.folds[0]
        v = U.join([(self.blocks[(0,)],rows,0)],self.d)
        for boundary in (False,True):
            a = U.compare(v,boundary)
            self.assertGreater(len(a.i),0)
            self.assertTrue(np.all((v.ac[a.i]==v.ac[a.k])==boundary))
            self.assertTrue(np.array_equal(v.doc[a.i],v.doc[a.k]))
            self.assertTrue(np.all(a.i!=a.k))
            np.testing.assert_allclose(a.offset,-U.ratio(v.prob[a.i],v.prob[a.k]))
            use,_,weight = U.labels_for(self.d,v,a,U.O.masked(self.y,rows))
            self.assertLessEqual(np.bincount(a.doc[use],weights=weight[use]).max(),1.+1.e-8)

    def test_template_overlap_rejected(self):
        c = self.d.chats[0]
        with self.assertRaises(AssertionError):
            U.Q.validate_split([c,c],np.array([0]),np.array([1]))

    def test_f1_utility_competing_actions_and_guard(self):
        v = SimpleNamespace(n=4,ids=np.arange(6),prob=np.array([.4,.2,.3,.5,.6,.3]),
                             lead=np.array([0,1,2,4]))
        base = np.array([-1,1,2,4])
        def data(i,doc,chance,k=None):
            point = SimpleNamespace(i=np.array(i),doc=np.array(doc))
            if k is not None:
                point.k = np.array(k)
            return point,np.repeat(np.array(chance)[:,None],5,axis=1)
        scores = [data([0],[0],[.45]),data([1,2,4],[1,2,3],[.15,.27,.95]),
                  data([2],[2],[.80],[3]),data([4],[3],[.9],[5])]
        view = U.proposal(v,base,scores,np.full(4,.74))
        np.testing.assert_allclose(view['gain'][0,0],.16)
        np.testing.assert_allclose(view['gain'][1,1],.44)
        np.testing.assert_allclose(view['gain'][2,2],.96)
        out,selected = U.ablate(base,view)
        np.testing.assert_array_equal(out['R+'],[0,-1,3,5])
        np.testing.assert_array_equal(selected,[0,1,2,3])
        self.assertEqual(out['No5'][0],-1)
        for i in range(4):
            self.assertEqual(out[U.ONLY[i]][i],out['R+'][i])
            self.assertNotEqual(out[U.WITHOUT[i]][i],out['R+'][i])
        scores[0][1][0,1:] = [.1,.95,.3,.6]
        view = U.proposal(v,base,scores,np.full(4,.74))
        self.assertEqual(U.decide(base,view)[0][0],-1)
        self.assertEqual(U.decide(base,view,guard=False)[0][0],0)

    def test_no_candidate_keeps_none(self):
        ids = np.full((1,4),-1,int)
        v = dict(ids=ids,allowed=np.zeros_like(ids,bool),net=np.ones((1,4)))
        out,key = U.decide(np.array([-1]),v)
        self.assertEqual((out[0],key[0]),(-1,-1))


if __name__=='__main__':
    unittest.main()
