"""Unit tests for deterministic R++ decisions. Examples are invented."""
import csv
import io
import unittest
import zipfile
from types import SimpleNamespace
import avito16 as V


def record(**override):
    d = dict(P='5000',R='5000',Q='5000',Guard='5000',same_core='0',
        Only2='5000',Only4='5000',Plain='5000',vertical='Services',fold='0',chat_id='007')
    return {**d,'R+':'5000',**override}


def archive(row):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f,fieldnames=list(row))
    w.writeheader()
    w.writerow(row)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        z.writestr('predictions_val.csv',f.getvalue())
    buf.seek(0)
    return buf


class Checks(unittest.TestCase):
    def test_unknown_labels_and_ids_are_not_inputs(self):
        old = record(target='5000',error_R='ok')
        new = record(target='NONE',error_R='extra')
        self.assertEqual(V.freeze(archive(old),archive(old),'val'),
                         V.freeze(archive(new),archive(new),'val'))
        self.assertNotIn('target',V.model_inputs(archive(old),archive(new),'val')[0])
        self.assertEqual(V.predict(old),V.predict(record(chat_id='different',fold='5')))

    def test_archive_mismatch_raises(self):
        for change in (dict(fold='2'),dict(R='5001'),dict(vertical='Goods')):
            with self.assertRaises(ValueError):
                V.freeze(archive(record()),archive(record(**change)),'val')

    def test_confirmation(self):
        self.assertEqual(V.predict(record(Only2='NONE'))['R++'],'5000')
        self.assertEqual(V.predict(record(Only2='NONE',Q='NONE'))['R++'],'NONE')
        self.assertEqual(V.predict(record(Q='NONE'))['R++'],'5000')
        self.assertEqual(V.predict(record(R='NONE',Only2='NONE',Only4='NONE'))['R++'],'NONE')

    def test_spelling_before_veto(self):
        result = V.predict(record(Only4='5000 ₽',Only2='NONE',Q='NONE'))
        self.assertEqual(result['R++'],'5000 ₽')
        self.assertEqual(result['action'],'boundary')

    def test_scale_and_same_core(self):
        self.assertTrue(V.equivalent('15','15000'))
        self.assertFalse(V.equivalent('15','14000'))
        self.assertFalse(V.equivalent('abc','abc'))
        self.assertEqual(V.predict(record(P='5'))['R++'],'5')
        v = V.predict(record(P='5000 р',same_core='1'))
        self.assertEqual(v['Wide'],'5000 р')
        self.assertEqual(v['R++'],'5000')

    def test_seller_is_never_a_price_source(self):
        row = {**V.predict(record()),'chat_id':'007','fold':'0','vertical':'Services'}
        c = SimpleNamespace(uid='007',v='Services',turns=[(True,'5000'),(False,'дорого')])
        with self.assertRaises(AssertionError):
            V.validate([row],[c])
        c.turns.append((False,'5000 подходит'))
        self.assertEqual(V.validate([row],[c]),[c])

    def test_exact_match_preserves_punctuation(self):
        row = {**V.predict(record()),'chat_id':'007','fold':'0','vertical':'Services'}
        V.score([row],{'007':'5000.'})
        self.assertEqual(row['error_R++'],'wrong')

    def test_rank_diagnostic_only_uses_exact_text_and_keeps_first_rank(self):
        rows = [dict(chat_id=k,vertical='Services',target=v) for k,v in
                [('007','5 000'),('008','5000'),('009','NONE')]]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('candidates_val.csv','chat_id,vertical,rank,literal\n'
                       '007,Services,1,5000\n007,Services,3,5 000\n007,Services,2,5 000\n'
                       '008,Services,1,5000.\n009,Services,1,5000\n')
        V.audit_ranks(rows,buf,'val')
        self.assertEqual([r['target_rank_R'] for r in rows],[2,0,''])


if __name__=='__main__':
    unittest.main()
