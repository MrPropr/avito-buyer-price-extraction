"""Checks for the candidate-to-mention mapping and independence of held labels."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M


def chat(n,turns):
    return L.Dialog(f'{n:04d}',L.CATS[n%4],tuple(turns),str(n),str(n))

class ModelChecks(unittest.TestCase):
    def test_repeated_and_missing(self):
        f=L.Matrix([
            chat(1,[(True,'За 9?'),(False,'За 8к'),(True,'Нет'),(False,'Больше 8к нет')]),
            chat(2,[(True,'Можно за 14000'),(False,'Дорого')]),
            chat(3,[(False,'За 100?')])])
        e=M.Events(f)
        self.assertEqual(f.count[1],0)
        a=M.Block(e,np.arange(3),np.arange(len(f.names)),np.full((len(f.names),3),.25))
        present,match,gold=M.targets(a,np.array(['8к','не извлекается','NONE'],object))
        np.testing.assert_array_equal(present,[True,True,False])
        np.testing.assert_array_equal(gold,[True,True,False])
        self.assertEqual(match.sum(),2)
        self.assertEqual(set(e.offsets[match,0]),{1,3})
        self.assertEqual(len(a.basic),3)
        self.assertNotIn('9',f.names)
        self.assertNotIn('14000',f.names)
        self.assertEqual(list(f.names).count('8к'),1)
        boundary=M.apply_choice(a.format,a.word.group,np.zeros(a.format.shape[1]))
        scores=a.combine(np.array([.3,.5,.7]),boundary)
        np.testing.assert_allclose(scores,[.4,.4,.7])

    def test_latent_likelihood(self):
        group=np.array([0,0,0,1,1,2])
        x=np.array([[1.],[2.],[-1.],[1.],[-1.],[-2.]])
        gold=np.array([True,True,False,True,False,False])
        w=M.fit_choice(x,group,gold,1.,True)
        pred=M.apply_choice(x,group,w,True)
        self.assertTrue(np.all(M.Segments(group).sum(pred)<1))
        self.assertGreater(pred[:2].sum(),pred[2])
        self.assertGreater(pred[3],pred[4])
        self.assertLess(pred[-1],.5)

    def test_hard_weights(self):
        f=L.Matrix([chat(1,[(False,'230 или 310?')]),chat(2,[(False,'За 50')])])
        e=M.Events(f)
        a=M.Block(e,np.arange(2),np.arange(3),np.array([[.1]*3,[.8]*3,[.9]*3]))
        present,_,gold=M.targets(a,np.array(['230','NONE']))
        cw,rw=M.hard_examples(a,present,gold)
        self.assertGreater(cw[1],1.)
        self.assertGreater(rw[0],1.)

    def test_no_holdout_labels(self):
        chats=[];labels=[]
        for i in range(250):
            value=str(110+i)
            offer=i%3!=0
            turns=[(True,'Какой бюджет?' if offer else 'Сколько штук?'),
                   (False,'До '+value+' р или 90' if offer else value+' штук')]
            if i%5==0:turns.append((False,'Еще раз '+value+' р'))
            chats.append(chat(i,turns))
            labels.append(value+' р' if offer else 'NONE')
        y=np.array(labels,object)
        f=L.Matrix(chats)
        e=M.Events(f)
        tr=np.arange(180)
        va=np.arange(180,250)
        with threadpool_limits(limits=1):
            def run():
                a,x,b,z=L.first_stage(f,y,tr,f,va,3,139,True)
                out,cuts=M.predict(M.Block(e,tr,a,x),y,M.Block(e,va,b,z),1)
                M.check(out,[chats[i] for i in va])
                return out,cuts
            before=run()
            y[va]=None
            after=run()
            self.assertEqual(before,after)

if __name__=='__main__':
    unittest.main()

