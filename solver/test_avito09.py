"""Fast checks for nested splits and the two decisions in experiment 09."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import avito06 as L
import avito09 as O


def sample(i,accepted=False):
    name=str(i+100)
    return dict(chat_id=f'{i:04d}',vertical=O.FOCUS,best=name,second='NONE',fold=1,
                M=name if accepted else 'NONE',threshold=.34,score=.7 if accepted else .2,
                gate=.72 if accepted else .22,second_score=0.,Rank=name if accepted else 'NONE',
                N='NONE',target=name,error_M='missed')


class Checks(unittest.TestCase):
    def test_exclusion_in_nested_training(self):
        chats=[SimpleNamespace(uid=str(i)) for i in range(10)]
        parts=[np.arange(i,i+2) for i in range(0,10,2)]
        f=SimpleNamespace(names=np.arange(10),positions=lambda a:a)
        events=SimpleNamespace(f=f)
        y=np.asarray(['100']*10,object)
        def base(model,labels,tr,ev,va):
            self.assertEqual({i for i,v in enumerate(labels) if v is not None},set(tr))
            self.assertFalse(set(tr)&set(va))
            # Encode the fit set in the stub base predictions.
            return va,np.full((len(va),3),sum(2**int(i) for i in tr))
        def block(events,rows,idx,values):
            self.assertTrue(np.array_equal(rows,idx))
            return rows,values
        def predict(train,labels,held,fold,ablation):
            tr,s=train
            va,z=held
            self.assertFalse(set(tr)&set(va))
            self.assertEqual({i for i,v in enumerate(labels) if v is not None},set(tr))
            for i,encoded in zip(tr,s[:,0]):
                fitted={j for j in range(10) if int(encoded)&(1<<j)}
                self.assertTrue(fitted<set(tr))
                self.assertNotIn(i,fitted)
            self.assertTrue(np.all(z==sum(2**int(j) for j in tr)))
            return [dict(sample(int(i)),chat_id=chats[i].uid) for i in va],None
        with patch.object(O.L,'base_predict',base),patch.object(O.M,'Block',block),patch.object(O.M,'predict',predict):
            records=O.honest_pairs(events,y,parts)
        for k,part in enumerate(parts):
            selected=O.train_records(chats,parts,records,k)
            self.assertEqual({r['chat_id'] for r in selected},{str(i) for i in range(10) if i not in part})
            self.assertTrue(all(set(r)==set(O.COLS) for r in selected))

    def test_archive_filters_targets(self):
        with TemporaryDirectory() as folder:
            L.save(Path(folder),'predictions_demo',[sample(7)])
            r=O.archive_rows(folder,'demo')['0007']
            self.assertNotIn('target',r)
            self.assertNotIn('error_M',r)
            self.assertEqual(set(r),set(O.ARCHIVE_COLUMNS))

    def test_routes_and_ablations(self):
        for accepted,pr,pj,action in [
            (False,.41,'','recover'),(True,'',.61,'reject'),
            (False,.39,'','keep'),(True,'',.59,'keep')]:
            r=sample(1,accepted)
            r.update(p_recover=pr,p_reject=pj,tree_head=.1,blend_head=.1)
            O.decide(r)
            self.assertEqual(r['action'],action)
            self.assertEqual(r['O'],r['Rejection'] if accepted else r['Recovery'])
        empty=dict(sample(4),best='NONE')
        O.decide(empty)
        self.assertEqual(empty['action'],'no_candidate')
        self.assertEqual(empty['O'],'NONE')

    def test_predict_does_not_use_external_truth(self):
        rows=[sample(i,bool(i%2)) for i in range(160)]
        chats=[L.Dialog(r['chat_id'],O.FOCUS,((False,'За '+r['best']+'?'),),
                        str(i),str(i)) for i,r in enumerate(rows)]
        view=O.Representations(chats)
        train,held=rows[:140],rows[140:]
        truth={r['chat_id']:('NONE' if i%4<2 else r['best']) for i,r in enumerate(train)}
        with threadpool_limits(limits=1):
            predicted=O.predict(view,train,truth,view,held)
            for r in held:r.update(target='unseen',error_M='unseen')
            self.assertEqual(O.predict(view,train,truth,view,held),predicted)
        O.check(predicted,chats[140:])
        with self.assertRaises(AssertionError):
            O.predict(view,train,truth,view,train[:1])


if __name__=='__main__':
    unittest.main()

