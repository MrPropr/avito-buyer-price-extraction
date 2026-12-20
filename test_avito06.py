"""Fast regression checks for leakage, grouped splits and exact string scoring."""
import unittest
import json

import numpy as np
from threadpoolctl import threadpool_limits

import avito06 as m

class Checks(unittest.TestCase):
    def test_groups(self):
        def example(text):
            return m.dialog(dict(chat_id='007',vertical='Goods',
                                  payload=json.dumps([dict(side=False,text=text)])))
        context='Здравствуйте! Товар в наличии? Если я приеду сегодня вечером, отдадите за '
        self.assertEqual(example(context+'12000').template,example(context+'15000').template)
        self.assertNotEqual(example('12000').template,example('15000').template)
        self.assertEqual(example('12000').uid,'007')

    def test_metric(self):
        rows=[dict(vertical=v,target=t,pred=p) for v in m.CATS
              for t,p in [('12,5к','12,5к'),('8.5k','8k'),('NONE','NONE'),
                          ('шесть сотен','NONE'),('NONE','1 лям')]]
        results=m.performance(rows,['pred'])
        for row in results:
            self.assertAlmostEqual(row['F1'],1/3)
            self.assertEqual(row['T'],row['P'])

    def test_no_holdout_labels(self):
        chats=[]
        for n in range(210):
            text=('за '+str(n+101)+' заберу' if n%3 else 'пробег '+str(n+101))+' или '+str(n+104)+'?'
            chats.append(m.Dialog(str(n),m.CATS[n%4],((False,text),(True,'нет')),str(n),str(n)))
        y=np.array([str(n+101) if n%3 else m.NONE for n in range(len(chats))],object)
        f=m.Matrix(chats)
        train=np.arange(170)
        held=np.arange(170,210)
        with threadpool_limits(limits=1):
            a,inner,b,outer=m.first_stage(f,y,train,f,held,3,42,True)
            rows,cuts=m.decide(f,y,train,a,inner,f,held,b,outer,1)
            m.validate_sources(rows,chats)
            y[held]='invalid'
            aa,xx,bb,zz=m.first_stage(f,y,train,f,held,3,42,True)
            for old,new in [(a,aa),(b,bb),(inner,xx),(outer,zz)]:
                np.testing.assert_allclose(old,new,rtol=0,atol=1e-10)
            new_rows,new_cuts=m.decide(f,y,train,aa,xx,f,held,bb,zz,1)
            self.assertEqual(cuts,new_cuts)
            self.assertEqual([r['Ensemble'] for r in rows],[r['Ensemble'] for r in new_rows])

if __name__=='__main__':
    unittest.main()

