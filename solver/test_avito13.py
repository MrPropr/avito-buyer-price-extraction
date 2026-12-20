"""S1–S5 isolation, derivatives and decisions on synthetic chats only."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import avito13 as S
from test_avito11 import chat
from test_avito12 import toy, fake


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chats, cls.y, cls.folds = toy()
        cls.d = S.Q.Pool(cls.chats)
        cls.m = S.Mentions(cls.d)

    def test_separate_mentions_and_field(self):
        c = chat(3, (False,'Пробег до 90000 км, лучше до 50000'),
                 (True,'Какой бюджет?'), (False,'50000'),
                 (True,'1. Имя\n2. Какая сумма нужна?'), (False,'1. Имя\n2. 40000'))
        th = S.P.Thread(c)
        def features(i, word):
            a = th.msg[i].index(word)
            return S.mention(th, i, a, a+len(word))[0]
        self.assertTrue(features(0,'50000')[6])
        self.assertFalse(features(2,'50000')[6])
        self.assertTrue(features(2,'50000')[0])
        self.assertTrue(features(4,'40000')[3])

    def test_pool_repeated_and_absent(self):
        d = S.Q.Pool([chat(3,(False,'Дам 200'),(False,'Дам 200')),
                      chat(7,(True,'300'),(False,'Понятно'))])
        a = S.View(d, np.arange(2))
        logits, deriv = a.pool(np.full(len(a.spans), 1000.))
        np.testing.assert_allclose(logits, 1000.)
        np.testing.assert_allclose(np.bincount(a.literal, weights=deriv), 1.)
        gold, missing = a.labels(d, np.array(['200','за пределами'], object))
        self.assertEqual(gold.sum(), 1.)
        np.testing.assert_array_equal(missing,[0,1])
        p, miss, null, _ = S.probabilities(logits, np.zeros(2), a.doc)
        np.testing.assert_allclose(np.bincount(a.doc, weights=p, minlength=2)+miss+null, 1.)

    def test_gradient_including_repeated_negatives(self):
        a = S.View(self.d, np.arange(60))
        g, miss = a.labels(self.d, S.O.masked(self.y, a.rows))
        pos = np.flatnonzero(g)
        neg = np.full(len(pos), np.flatnonzero(self.y[a.rows[a.doc]] == S.NONE)[0])
        rng = np.random.default_rng(13)
        x = rng.normal(size=(len(a.spans),5))
        w = rng.normal(size=5+a.out.shape[1])*.1
        def loss(w):
            return S.mention_loss(w,a,x,g,miss,(pos,neg),S.PAIR_WEIGHT)
        self.assertLess(check_grad(lambda w: loss(w)[0],lambda w: loss(w)[1], w), 3e-5)

    def test_held_text_labels_ignored(self):
        tr = S.R.training_rows(self.folds, (0,1))
        va = S.Q.unite(self.folds, (0,1))
        other = self.y.copy()
        other[va] = 'changed'
        with threadpool_limits(limits=1):
            one, two = [S.fit_text(self.m, y, tr, va) for y in (self.y, other)]
        self.assertGreater(one['n_pairs'], 0)
        for k in one:
            np.testing.assert_array_equal(one[k], two[k])

    def test_actions_and_uncertainty(self):
        ids = np.arange(5)
        cal = SimpleNamespace(ids=ids, doc=np.array([0,1,2,2,3]),
            v=dict(rtop=np.array([[0,-1],[1,-1],[2,3],[4,-1]]),
                   stop=np.array([0,1,2,4]),qtop=np.array([0,1,2,4]),p=np.array([-1,1,2,-1])))
        draws = np.array([[.8,.03,.2,.6,.8],[.7,.11,.11,.7,.1]])
        base = np.array([-1,1,2,-1])
        out = S.decide(cal, base, .74, draws)
        np.testing.assert_array_equal(out['chosen'],[0,-1,3,-1])
        self.assertGreater(out['mean'][3],0)
        self.assertLess(out['gain'][3],0)

    def test_calibration_frozen_before_outer_labels(self):
        blocks = {}
        for omit, va in S.R.jobs(self.folds,{},'repeat'):
            if len(omit)>2:
                continue
            b = fake(self.d,va)
            doc = np.searchsorted(va,self.d.dc[b['ids']])
            nr = np.bincount(doc,minlength=len(va))
            b['q'] = b['features'][:,0]
            b['text_span'] = b['span']
            top = S.ranked(b['q'],b['ids'],doc,len(va))[:,0]
            fixed = np.full((len(va),2),-1)
            b['fixed'] = np.column_stack([fixed,fixed[:,0],top]) if len(omit)==1 else fixed
            for key in ('full','paired','simple','zero'):
                b[key] = .67/nr[doc]
                b[key+'_none'] = .99-.67*(nr>0)
                b[key+'_missing'] = np.full(len(va),.01)
            blocks[omit] = b
        changed = self.y.copy()
        changed[self.folds[0]] = 'unseen'
        with threadpool_limits(limits=1):
            a, b = [S.experiment(self.d,y,self.folds,blocks,(0,),13,3) for y in (self.y,changed)]
        for key in a[0]:
            np.testing.assert_array_equal(a[0][key],b[0][key])
        for key in a[2]:
            np.testing.assert_array_equal(a[2][key],b[2][key])
        so = self.d.v[self.folds[0]] != S.FOCUS
        np.testing.assert_array_equal(a[0]['R'][so],a[0]['S'][so])
        rows, candidates = S.records(self.d, blocks[(0,)], *a[:3])
        self.assertTrue(candidates)
        self.assertTrue(all('target' not in r for r in rows))

    def test_templates_must_be_disjoint(self):
        with self.assertRaises(AssertionError):
            S.Q.validate_split([self.chats[0],self.chats[0]], np.array([0]), np.array([1]))


if __name__ == '__main__':
    unittest.main()
