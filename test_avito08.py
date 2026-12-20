"""Fast invariants for model N. All dialogues are synthetic."""
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import avito06 as L
import avito07 as M
import avito08 as N


def dialog(i,turns,v=N.FOCUS):
    return L.dialog(dict(chat_id=f'{i:04d}',vertical=v,payload=json.dumps(
        [dict(side=side,text=text) for side,text in turns])))


class Checks(unittest.TestCase):
    def test_consensus(self):
        r=dict(best='25к',second='20к')
        self.assertEqual(N.consensus(r,'25к',.1,.6,.02,.05),'NONE')
        self.assertEqual(N.consensus(r,'NONE',.99,.01,.04,.92),'20к')
        self.assertEqual(N.consensus(r,'25к',.1,.5,.46,.49),'25к')
        self.assertEqual(N.consensus(r,'NONE',.99,.98,.94,.01),'25к')

    def test_coverage(self):
        sample=[]
        for label,p1,p2,pred in [('8','8','6','8'),('6','8','6','8'),('5','8','6','8'),
                                  ('NONE','8','6','NONE'),('8','8','6','NONE')]:
            sample.append(dict(vertical=N.FOCUS,best=p1,second=p2,M=pred,N=pred))
            N.attach(sample[-1:],[label])
        r=N.ceilings(sample)
        self.assertEqual((r['first'],r['second'],r['outside']),(2,1,1))
        self.assertAlmostEqual(r['rank_ceiling'],4/7)
        self.assertAlmostEqual(r['pair_ceiling'],6/7)

    def test_archive_discards_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            record=dict(chat_id='007',vertical=N.FOCUS,fold=1,M='NONE',best='12,5к',
                        second='NONE',score=.1,second_score=0,threshold=.35,gate=.2,
                        target='12,5к',error_M='missed')
            L.save(Path(directory),'predictions_demo',[record])
            raw=N.inputs(directory,'demo')['007']
            self.assertNotIn('target',raw)
            self.assertNotIn('error_M',raw)
            self.assertEqual(raw['best'],'12,5к')
            self.assertEqual(raw['chat_id'],'007')

    def test_bridge_swap(self):
        d=N.Inputs(M.Events(L.Matrix([dialog(7,[(False,'За 1800?'),(True,'Нет, 2100'),
                                                (False,'Тогда 2000')])])))
        self.assertNotIn('2100',d.f.names)
        ab,sign=N.bridge(d,0,1)
        ba,back=N.bridge(d,1,0)
        np.testing.assert_allclose(ab,ba)
        np.testing.assert_allclose(sign,-back)

    def test_masked_outer_targets(self):
        chats=[];labels=[]
        for i in range(200):
            v=N.FOCUS if i>=140 else L.CATS[i%4]
            if i%7==0:
                turns=[(True,'Цена 4000'),(False,'Дорого')]
                label='NONE'
            elif i%5==0:
                turns=[(False,'Возьмете за '+str(500+i)+'?')]
                label=str(500+i)
            elif i%3:
                turns=[(False,'До '+str(500+i)+' руб'),(True,'Мало'),(False,'Могу 900')]
                label='900'
            else:
                turns=[(False,'На '+str(i+1)+' человек в 14 часов')]
                label='NONE'
            chats.append(dialog(i,turns,v))
            labels.append(label)
        d=N.Inputs(M.Events(L.Matrix(chats)))
        y=np.array(labels,object)
        tr,va=np.arange(140),np.arange(140,200)
        archive={}
        for i in va:
            a=list(d.f.names[d.f.groups==i])+['NONE','NONE']
            best,second=a[:2]
            archive[chats[i].uid]=dict(chat_id=chats[i].uid,vertical=N.FOCUS,M=best,
                best=best,second=second,score=0. if best=='NONE' else .55,gate=.65,
                second_score=0. if second=='NONE' else .25,fold=1,threshold=.35)
        def fit():
            train,test=N.propose(d,y,tr,d,va,128)
            assert np.isnan(train[d.f.positions(va)]).all()
            assert np.isnan(test[d.f.positions(tr)]).all()
            out=N.infer(d,y,tr,train,d,va,test,archive)
            N.check(out,[chats[i] for i in va])
            return out
        with threadpool_limits(limits=1):
            first=fit()
            y[va]=None
            self.assertEqual(first,fit())


if __name__=='__main__':
    unittest.main()

