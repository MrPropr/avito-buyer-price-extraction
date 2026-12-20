"""Q tests use synthetic dialogues and in-memory archives only."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

import avito06 as L
import avito11 as Q


def chat(uid,*turns):
    return L.dialog({'chat_id':str(uid),'vertical':L.CATS[int(uid)%4],
                     'payload':Q.json.dumps([{'side':r,'text':t} for r,t in turns])})


def examples():
    chats=[];gold=[]
    for i in range(240):
        name=str(130+i)+' ₽'
        alt=str(250+i)
        kind=(i//4)%5
        if kind==0:
            turns=[(True,'До какой суммы?'),(False,'У меня '+name),(True,'Хорошо')]
            target=name
        elif kind==1:
            turns=[(True,'Какой размер?'),(False,alt+' см'),(True,'Есть в наличии')]
            target='NONE'
        elif kind==2:
            turns=[(False,'Сосед просит '+alt),(True,'За сколько готовы?'),
                   (False,'Мой бюджет '+name),(False,'За '+name+' договоримся?')]
            target=name
        elif kind==3:
            turns=[(False,'Цена актуальна?'),(True,name)]
            target='NONE'
        else:
            turns=[(False,'Планировал '+name+' в сутки'),(True,'Подумаю')]
            target=name+' в сутки'
        chats.append(chat(i,*turns));gold.append(target)
    return chats,np.array(gold,object)


class Checks(unittest.TestCase):
    def test_q1_offsets_currencies_ranges_and_roles(self):
        c=chat(3,(True,'8500'),(False,'В пределах 7-9 тыс, либо 400₽/час.'),
               (False,'С меня 150 дирхам'),(False,'А за полтинник?'))
        d=Q.Pool([c])
        self.assertTrue({'9 тыс','7-9 тыс','400₽/час','150 дирхам','полтинник'}<=set(d.names))
        self.assertNotIn('8500',d.names)
        for j,(turn,u,v) in enumerate(d.offsets):
            self.assertFalse(c.turns[turn][0])
            self.assertEqual(d.names[d.literal[j]],c.turns[turn][1][u:v])

    def test_q2_q3_questions_and_units(self):
        c=chat(3,(True,'Какой бюджет?'),(False,'Пришлю фото'),(True,'Документы есть?'),
               (False,'Да, 800₽/час'),(True,'Дорого'))
        d=Q.Pool([c])
        trace=dict(zip(Q.TRACE,d.trace[0]))
        self.assertEqual((trace['unit'],trace['question'],trace['reply']),('time',1,5))
        c=chat(3,(True,'Бюджет?'),(True,'Сколько человек?'),(False,'12 человек'))
        d=Q.Pool([c])
        trace=dict(zip(Q.TRACE,d.trace[0]))
        self.assertEqual(trace['linked'],0)
        self.assertGreater(trace['other_strength'],trace['price_strength'])

    def test_q4_duplicate_mass_and_no_old_candidate(self):
        c=chat(3,(False,'За полтинник?'),(False,'Дам полтинник'))
        d=Q.Pool([c])
        a,s=d.subset(np.array([0]))
        self.assertEqual(len(a),2)
        self.assertEqual(len(d.names),1)
        signal=dict(a=a,s=s,offer=np.ones((2,5))*.85,form=np.zeros(len(s)),doc=np.array([[.92,.99]]))
        result=Q.assemble(d,np.array([0]),signal,np.array([],int),np.empty((0,6)))
        self.assertEqual(result['outputs']['Base'][0][0],'NONE')
        self.assertGreater(Q.winner(result)[1][0],.4)
        self.assertAlmostEqual(result['q'][0],result['contrib'].sum())
        self.assertAlmostEqual(result['offer_prob'].sum(),1.)

    def test_q4_train_and_mask(self):
        chats,y=examples()
        d=Q.Pool(chats)
        tr=np.arange(180);va=np.arange(180,240)
        train=Q.O.masked(y,tr)
        with threadpool_limits(limits=1):
            first=Q.learn(d,train,tr,va)
            y[va]='masked'
            second=Q.learn(d,Q.O.masked(y,tr),tr,va)
            with self.assertRaises(AssertionError):Q.learn(d,y,tr,va)
        for key in first:np.testing.assert_allclose(first[key],second[key])
        self.assertTrue((first['doc'][3::20,1]>=0).all())
        no_offer=np.setdiff1d(va,d.ac)
        self.assertTrue((first['doc'][no_offer-180,1]==0).all())
        ss=Q.M.Segments(d.anchor[first['s']])
        np.testing.assert_allclose(ss.sum(ss.probabilities(first['form'])[0]),1.)

    def test_q5_macro_cut_and_isolation(self):
        a=np.array(['1','2','3','4'],object)
        t=np.array(['1','2','NONE','NONE'],object)
        p=np.array([.9,.8,.07,.03])
        self.assertEqual(Q.threshold(p,a,t,'Services')[1],1.)
        self.assertAlmostEqual(Q.score(a,t),2/3)
        self.assertEqual(Q.classify('2','3'),'wrong')
        d=Q.Pool([chat(3,(False,'150')),chat(7,(False,'150'))])
        with self.assertRaises(AssertionError):
            Q.validate_split(d.chats,np.array([0]),np.array([1]))
        with self.assertRaises(AssertionError):
            Q.validate_split(d.chats,np.array([1]),np.array([1]),False)
        parts=[np.arange(2*i,2*i+2) for i in range(5)]
        jobs=list(Q.split_jobs(parts,{},False))
        self.assertEqual(len(jobs),15)
        for omitted,keys,tr,va in jobs:
            self.assertFalse(set(tr)&set(va))
            self.assertFalse(set(omitted)&set(keys))
            self.assertEqual(len(tr)+len(va),10)

    def test_q5_whitelist(self):
        with TemporaryDirectory() as tmp:
            archive=Path(tmp)/'test.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('predictions_strict.csv',
                    'chat_id,vertical,fold,M,O,Guard,P,target,error_P\n'
                    '007,Services,1,NONE,NONE,NONE,NONE,1200,missed\n')
            row=Q.external_archive(archive,'strict')['007']
            self.assertEqual(set(row),{'chat_id','vertical','fold','M','O','Guard','P'})

    def test_cold_fit_and_replay_one_nested_block(self):
        chats,y=examples()
        # Independent synthetic groups, one per conversation.
        chats=[L.Dialog(c.uid,c.v,c.turns,c.group,str(i)) for i,c in enumerate(chats)]
        d=Q.Pool(chats)
        e=Q.M.Events(L.Matrix(chats))
        blocks=np.array_split(np.arange(len(chats)),5)
        buf=io.BytesIO()
        with threadpool_limits(limits=1),zipfile.ZipFile(buf,'w') as z:
            omitted,rows,pred=next(Q.compute(d,y,e,d.align(e.f),blocks,{},False,z,'strict'))
        with zipfile.ZipFile(buf) as z:
            replay=next(Q.persisted(d,blocks,{},'strict',z))
        self.assertEqual(omitted,(0,1))
        self.assertEqual(omitted,replay[0])
        np.testing.assert_array_equal(rows,np.arange(96))
        np.testing.assert_array_equal(replay[1],rows)
        for k in ('features','score','q','lead'):
            np.testing.assert_array_equal(pred[k],replay[2][k])
        np.testing.assert_array_equal(Q.winner(pred)[0],Q.winner(replay[2])[0])

    def test_reject_invalid_cache_before_starting_baselines(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            source=dest/'data.zip'
            source.write_bytes(b'synthetic')
            cache=dest/'scores.zip'
            for digest,why in [('bad','do not match'),(Q.data_key(source),'Incomplete')]:
                with zipfile.ZipFile(cache,'w') as z:
                    z.writestr('manifest.json',Q.json.dumps({'version':1,'raw':digest}))
                with self.assertRaisesRegex(ValueError,why):
                    Q.run(source,dest=dest,signals=cache)
            self.assertFalse((dest/'baselines').exists())

    def test_archive_numeric_only(self):
        buf=io.BytesIO()
        fake={k:np.ones(2) for k in ('a','s','doc','form','offer')}
        with zipfile.ZipFile(buf,'w') as z:
            Q.store_block(z,'strict',(0,1),np.array([2,4]),np.array([1]),np.zeros((1,6)),fake)
        with zipfile.ZipFile(buf) as z:
            with np.load(io.BytesIO(z.read(Q.member('strict',(0,1)))),allow_pickle=False) as table:
                self.assertTrue(all(table[k].dtype.kind in 'iuf' for k in table.files))

if __name__=='__main__':
    unittest.main()
