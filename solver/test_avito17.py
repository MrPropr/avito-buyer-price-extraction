"""Invented fixtures for R+++."""
import unittest
import numpy as np
import avito17 as W
from types import SimpleNamespace

class Tests(unittest.TestCase):
    def test_reject_weak_pair(self):
        self.assertEqual(W.choose('4','4','5',.4,.25,.6),'NONE')
        self.assertEqual(W.choose('NONE','4','5',.4,.60,.5),'NONE')

    def test_recover_exact_text(self):
        self.assertEqual(W.choose('NONE','5','5 000 ₽',.45,.9,.1),'5 000 ₽')
        self.assertEqual(W.choose('NONE','5','5 000 ₽',.45,.9,.1,gate=False),'NONE')

    def test_small_margin(self):
        self.assertEqual(W.choose('NONE','4','5',.4,.7,.60),'NONE')
        self.assertEqual(W.choose('4','4','5',.4,.7,.60),'4')
        self.assertEqual(W.choose('5','4','5',.4,.95,.53),'5')

    def test_preserve_outside_pair_and_pair_ablation(self):
        self.assertEqual(W.choose('8 000','8','80',.4,.95,.9),'8 000')
        self.assertEqual(W.choose('4','4','5',.4,.97,.3,gate=False),'5')
        self.assertEqual(W.choose('4','4','5',.4,.97,.3,gate=False,pair=False),'4')

    def test_relative_scales(self):
        self.assertAlmostEqual(W.relative(5000,5),0.)
        self.assertGreater(W.relative(5500,5),0.)
        self.assertLess(W.relative(5500,6),0.)
        self.assertFalse(W.relation(0,[5000])[1])

    def test_single_candidate(self):
        self.assertEqual(W.choose('NONE','10к','NONE',.42,.9,1.),'10к')
        self.assertEqual(W.choose('10к','10к','NONE',.42,.05,1.),'NONE')

    def test_nested_views(self):
        folds=[np.array([i]) for i in range(5)]
        chats=[SimpleNamespace(template=str(i)) for i in range(5)]
        d=SimpleNamespace(dc=np.arange(5),chats=chats)
        blocks={(0,):dict(row=np.array([0]),tag=np.array([0]))}
        for i in range(1,5):
            blocks[0,i]=dict(row=np.array([0,i]),tag=np.array([-1,i]))
        tr,va=W.views(d,folds,blocks,(0,))
        self.assertEqual(list(tr.tag),[1,2,3,4])
        self.assertEqual(list(va.tag),[0])

    def test_reject_seller_only(self):
        c=SimpleNamespace(uid='007',v='Services',turns=[(True,'900'),(False,'дорого')])
        b=dict(chat_id='007',vertical='Services',fold=0,**{W.BASE:'NONE'})
        arr=dict(row=[0],fold=[0],cut=[.4],top=['900'],runner=['NONE'],presence=[.95],
                 duel=[1.],basic_presence=[.99],basic_duel=[1.])
        with self.assertRaises(AssertionError):
            W.combine([b],arr,[c],[0],{(0,'Services'):1000})

    def test_support_uses_only_inner_groups_and_counts_once(self):
        folds=[np.array([i]) for i in range(5)]
        chats=[SimpleNamespace(template=str(t),v='Goods') for t in (0,2,2,3,4)]
        y=np.array(['2','4','3','NONE','5'],object)
        counts=W.support(chats,y,{'strict':folds},'strict')
        self.assertEqual(counts[1,'Goods'],2)
        y[0]='NONE'
        self.assertEqual(W.support(chats,y,{'strict':folds},'strict')[1,'Goods'],2)
        self.assertEqual(counts[1,'Transport'],0)
        self.assertEqual(W.MIN_GROUPS,784)

if __name__=='__main__':
    unittest.main()
