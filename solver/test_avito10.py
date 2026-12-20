"""Regression tests for experiment P, using only synthetic dialogues."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
import avito06 as L
import avito10 as P

def dialog(*messages,uid='000'):
    return L.Dialog(uid,'Services',messages,uid,uid)

def row(i):
    best=str(i+100)
    chosen='NONE' if i%2 else best
    return dict(chat_id=f'{i:03d}',vertical='Services',fold=1,M=chosen,
                best=best,second='NONE',score=.16 if i%2 else .59,
                gate=.2 if i%2 else .65,threshold=.34,second_score=0.,
                N=chosen,Rank=chosen,Recovery=chosen,O=chosen,
                target=best,error_O='ok')

class Checks(unittest.TestCase):
    def test_distant_price_question(self):
        c=dialog((True,'Какую цену хотите?'),(False,'Фотографии добавлю.'),
                 (True,'Есть документы?'),(False,'Да.'),(False,'8200'))
        _,info=P.Thread(c).extract('8200')
        self.assertEqual((info['price_turn'],info['mention_turn']),(1,5))
        self.assertGreater(info['price_link'],info['other_link'])
        self.assertEqual(info['role'],'answer')

    def test_competing_question(self):
        c=dialog((True,'Какой бюджет?'),(False,'Подумаю.'),(True,'Сколько человек?'),
                 (False,'12'),(True,'Какую цену хотите?'))
        _,info=P.Thread(c).extract('12')
        self.assertEqual(info['price_turn'],1)
        self.assertEqual(info['other_turn'],3)
        self.assertGreater(info['other_link'],info['price_link'])
        self.assertEqual(info['role'],'quantity')

    def test_ownership_and_source(self):
        for phrase,role in [('Мой бюджет 12,5к','own'),('Мне предложили 12,5к','reference'),
                            ('У вас в объявлении 12,5к?','tariff')]:
            c=dialog((True,'Здравствуйте!'),(False,phrase))
            _,info=P.Thread(c).extract('12,5к')
            self.assertEqual(info['role'],role)
            self.assertEqual(info['mention_turn'],2)
            self.assertEqual(info['occurrences'],1)
        c=dialog((True,'12,5к'),(False,'За 12,5к возьму'))
        _,info=P.Thread(c).extract('12,5к')
        self.assertEqual((info['role'],info['mention_turn'],info['occurrences']),('agreement',2,1))

    def test_preserve_rank_and_other_verticals(self):
        for base,prob,expected in [('NONE',.40,'101'),('NONE',.39,'NONE'),
                ('101',.29,'NONE'),('101',.30,'101'),('98',.02,'98')]:
            r=dict(row(1),second='98',Recovery=base,p_full=prob,role='own',price_turn='',
                   p_score=prob,p_owner=prob,p_link=prob)
            P.decide(r)
            self.assertEqual(r['P1'],expected)
            self.assertEqual(r['P'],expected if base=='NONE' else base)
            r['vertical']='Goods'
            P.decide(r)
            self.assertEqual(r['P'],base)
        r=dict(row(1),best='NONE')
        P.decide(r)
        self.assertEqual(r['P'],'NONE')

    def test_guard_and_reply(self):
        c=dialog((True,'Какую цену хотите?'),(False,'101'),(True,'Дорого.'))
        r=dict(row(1),p_full=.18,p_owner=.2,p_link=.25,p_score=.16,
               role='answer',price_turn=1,mention_turn=2,price_link=1.,other_link=0.)
        P.decide(r,c)
        self.assertEqual((r['P'],r['action'],r['Guard']),('101','dialogue','NONE'))
        r['role']='reference'
        r['p_full']=.81
        P.decide(r,c)
        self.assertEqual(r['P'],'NONE')
        r.update(role='own',score=.25)
        P.decide(r,c)
        self.assertEqual(r['P'],'NONE')

    def test_archive_ignores_truth(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'o.zip'
            data=io.StringIO()
            w=csv.DictWriter(data,fieldnames=list(row(1)))
            w.writeheader()
            w.writerow(row(1))
            with zipfile.ZipFile(path,'w') as z:z.writestr('predictions_demo.csv',data.getvalue())
            self.assertEqual(set(P.baseline(path,'demo')['001']),set(P.BASE))
            self.assertTrue({'target','error_O','low_miss'}.isdisjoint(P.BASE))

    def test_held_truth_invariance(self):
        rows=[row(i) for i in range(72)]
        chats=[dialog((True,'Бюджет?' if i%3 else 'Какой вес?'),
                      (False,r['best']),uid=r['chat_id']) for i,r in enumerate(rows)]
        view=P.Features(chats)
        tr,va=rows[:60],rows[60:]
        labels={r['chat_id']:('NONE' if i%3==0 else r['best']) for i,r in enumerate(tr)}
        with P.threadpool_limits(limits=1):
            res=P.predict(view,tr,labels,view,va)
            for r in va:r.update(target='unavailable',error_O='missed')
            self.assertEqual(res,P.predict(view,tr,labels,view,va))
        P.check(res,chats[60:])
        with self.assertRaises(AssertionError):
            P.predict(view,tr,labels,view,tr[:2])

if __name__=='__main__':
    unittest.main()
