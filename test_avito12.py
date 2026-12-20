"""Synthetic isolation, probability, policy and cache tests for experiment R."""
import io
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito11 as Q
import avito12 as R
from test_avito11 import examples,chat


def toy():
    chats,y=examples()
    chats=[L.Dialog(c.uid,c.v,c.turns,c.group,str(j)) for j,c in enumerate(chats)]
    parts=np.array_split(np.arange(len(chats)),5)
    return chats,y,parts


def fake(d,rows):
    a,s=d.subset(rows)
    ids=np.unique(d.literal[s])
    spans=np.zeros(len(d.names),int)
    spans[d.literal[s]]=s
    return dict(rows=rows,ids=ids,span=spans[ids],features=np.full((len(ids),11),.25),
                document=np.full((len(rows),2),.67))


class Architecture(unittest.TestCase):
    def test_r1_inner_exclusion_plan(self):
        parts=np.array_split(np.arange(65),5)
        jobs=list(R.jobs(parts,dict(test=np.array([70]),val=np.array([71])),'strict'))
        self.assertEqual(len(jobs),26)
        self.assertEqual(len({key for key,_ in jobs}),26)
        for omit,rows in jobs:
            tr=R.training_rows(parts,omit)
            self.assertFalse(set(tr)&set(rows))
            if len(omit)>2:continue
            covered=[]
            for child,held in R.child_indices(parts,omit):
                self.assertTrue(set(omit)<set(child))
                self.assertFalse(set(R.training_rows(parts,child))&(set(rows)|set(held)))
                covered.extend(held)
            np.testing.assert_array_equal(np.sort(covered),tr)

    def test_r1_archive_whitelist_and_string_ids(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('predictions_strict.csv',
                'chat_id,vertical,fold,P,Guard,Q,top,calibrated,cut,target,error_P,rank_true\n'
                '007,Services,3,NONE,NONE,50,50,0.7,0.3,100,missed,2\n')
        rec=R.reference(buf,'strict')['007']
        self.assertEqual(rec['chat_id'],'007')
        self.assertTrue({'target','error_P','rank_true'}.isdisjoint(rec))

    def test_r2_context_and_repetition(self):
        c=chat(3,(True,'Бюджет?'),(False,'За 1200 сделаете к 17 часам?'),
                 (True,'За 1200 могу завтра'),(False,'Да, за 1200.'))
        d=Q.Pool([c])
        e=R.Evidence(d)
        a=list(d.names).index('1200')
        self.assertEqual(e.mult[a],2)
        self.assertTrue(e.maximum[a,12])
        self.assertFalse(e.maximum[a,21])
        self.assertTrue(e.maximum[list(d.names).index('17'),21])
        self.assertTrue(np.isfinite(e.local).all())

    def test_r3_probability_and_uncovered(self):
        chats=[chat(0,(False,'Дам 100'),(False,'Ещё раз 100')),
               chat(1,(False,'Не дорого?'),(True,'400')),
               chat(2,(False,'До 80 или 70')),
               chat(3,(False,'В наличии?'))]
        d=Q.Pool(chats)
        rows=np.arange(4)
        a=R.Choice(R.Evidence(d),fake(d,rows))
        y=np.array(['100','вне списка','NONE','NONE'],object)
        g,missing=a.labels(y)
        self.assertEqual(sum(g),1.)
        np.testing.assert_array_equal(missing,[0.,1.,0.,0.])
        p,u,n,_=a.normalize(np.full(len(a.ids),500.),np.arange(4))
        np.testing.assert_allclose(np.bincount(a.h,weights=p,minlength=4)+u+n,1.)
        np.testing.assert_array_equal(R.label_ids(d,y,rows),[0,-2,-1,-1])

    def test_r3_held_outcomes_do_not_change_scores(self):
        chats,y,parts=toy()
        d=Q.Pool(chats)
        e=R.Evidence(d)
        blocks={o:fake(d,v) for o,v in R.jobs(parts,{},'repeat')}
        with threadpool_limits(limits=1):
            x=R.rank_block(e,y,parts,blocks,(0,1))
            y[np.r_[parts[0],parts[1]]]='impossible'
            z=R.rank_block(e,y,parts,blocks,(0,1))
        for k in x:np.testing.assert_allclose(x[k],z[k])

    def test_r3_cold_triple_fit(self):
        chats,y,parts=toy()
        d=Q.Pool(chats)
        e=M.Events(L.Matrix(chats))
        with threadpool_limits(limits=1):
            omit,b,prior,cuts=next(R.triple_priors(e,y,parts))
            other,local=next(R.triple_local(d,y,parts))
        self.assertEqual(omit,other)
        va=Q.unite(parts,omit)
        tab=R.numeric_block(d,va,local,d.align(e.f)[b],prior)
        self.assertEqual(tab['features'].shape,(len(tab['ids']),11))
        records=R.m_records(e.f,va,prior,cuts)
        self.assertEqual(set(records),set(va))
        self.assertTrue(all(r['M'] in (r['best'],'NONE') for r in records.values()))
        self.assertTrue(all(not {'target','label'}&set(r) for r in records.values()))

    def test_r4_three_actions_and_guard(self):
        tab=dict(anchor=np.array([-1,2,3,4,5,6,-1]),guard=np.array([-1,2,3,4,-1,6,-1]),
                 strength=np.array([.52,.08,.60,.21,.21,.48,0.]),
                 top=np.array([1,2,7,4,5,8,-1]),current=np.array([0.,.08,.21,.21,.21,.41,0.]),
                 same=np.zeros(7,bool))
        modes=list(R.paths(tab,(.4,.2,.12)))
        np.testing.assert_array_equal(modes[0],[1,2,3,4,5,6,-1])
        np.testing.assert_array_equal(modes[-1],[1,-1,7,4,-1,6,-1])
        self.assertEqual(R.action('100','105'),'replace')
        self.assertEqual(R.action('100','NONE'),'reject')
        self.assertEqual(R.action('NONE','100'),'restore')
        np.testing.assert_array_equal(list(R.paths(tab,(.4,.2,.12),(False,)*3))[-1],tab['anchor'])

    def test_r5_small_or_unstable_gains_rejected(self):
        n=12
        tab=dict(anchor=np.full(n,-1),guard=np.full(n,-1),strength=np.full(n,.65),
                 current=np.zeros(n),top=np.arange(n),same=np.zeros(n,bool),block=np.arange(n)//3)
        y=np.full(n,-1)
        y[:3]=np.arange(3)
        _,active,_=R.fit_rule(tab,y,'Services',1,'full')
        self.assertFalse(any(active))
        _,active,_=R.fit_rule(tab,np.arange(n),'Services',1,'full')
        self.assertEqual(active,[True,False,False])
        self.assertAlmostEqual(R.metric(R.counts(np.array([-2,1,-1]),np.array([-1,1,2]))),.5)

    def test_r5_cache_mismatch_is_rejected(self):
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/'raw.zip'
            a.write_bytes(b'toy')
            p=Path(tmp)/'cache.zip'
            for key in ('wrong',Q.data_key(a)):
                with zipfile.ZipFile(p,'w') as z:
                    z.writestr('manifest.json',json.dumps(dict(version=1,raw=key)))
                with self.assertRaises(ValueError):R.check_cache(a,p,True)


if __name__=='__main__':
    unittest.main()
