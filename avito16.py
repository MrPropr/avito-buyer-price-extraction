"""R++: conservative corrections to R. Decisions consume model outputs only."""
from __future__ import annotations
import csv
import io
import math
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import avito06 as L
import avito07 as M
import avito09 as O
import avito11 as Q
import avito12 as R
import avito13 as S
import avito15 as U

NONE,CATS = L.NONE,L.CATS
SPLITS = ('strict','repeat','test','val')
METHODS = ('P','Plain','R','R+','Form','Veto','Boundary','Wide','Confirm','R++')
KEYS = ('chat_id','vertical','fold','R')
LEFT = KEYS+('P','Guard','Q','Plain','same_core')
RIGHT = KEYS+('R+','Only2','Only4')


def table(source,filename,keys=None):
    with zipfile.ZipFile(source) as z,io.TextIOWrapper(
            z.open(filename+'.csv'),encoding='utf-8-sig',newline='') as stream:
        rows = csv.DictReader(stream,strict=True)
        if keys is None:
            return list(rows)
        return [{key:r[key] for key in keys} for r in rows]


def model_inputs(r12,r15,split):
    filename = 'predictions_'+split
    a,b = table(r12,filename,LEFT),table(r15,filename,RIGHT)
    index = {r['chat_id']:r for r in b}
    assert len(a)==len(b)==len(index)==len({r['chat_id'] for r in a})
    out = []
    for r in a:
        other = index[r['chat_id']]
        if not all(r[k]==other[k] for k in KEYS):
            raise ValueError('Fold, category, or R prediction mismatch')
        out.append({**r,**other})
    return out


@lru_cache(maxsize=16384)
def magnitude(text):
    value = O.amount(text)
    return value if math.isfinite(value) and value>0 else 0.


def equivalent(a,b):
    """Prices may be shortened by three powers of ten in chat. Never emit a computed amount."""
    x,y = magnitude(a),magnitude(b)
    if not x or not y:
        return False
    return any(math.isclose(x,y*k,rel_tol=1.e-8,abs_tol=1.e-8) for k in (.001,1.,1000.))


def predict(r):
    # Fields deliberately exclude identifiers, fold, validation outcomes and historical errors.
    p,base = r['P'],r['R']
    changed = p!=NONE and base!=NONE and p!=base
    same = r['same_core']=='1'
    tied = changed and not same and equivalent(p,base)
    broad = changed and (same or tied)
    form = p if broad else base
    veto = (base!=NONE and r['Only2']==NONE and NONE in (p,r['Guard'],r['Q']))
    move = r['Only4']!=base
    if move:
        assert NONE not in (base,r['Only4'])
    # Only one edit is allowed. A spelling expert has priority over a veto.
    if move:
        result,reason = r['Only4'],'boundary'
    elif tied:
        result,reason = form,'preserve'
    elif veto:
        result,reason = NONE,'reject'
    else:
        result,reason = base,'keep'
    confirm = r['Only4'] if move else NONE if veto else base
    wide = p if broad and not move else confirm
    return dict(P=p,Plain=r['Plain'],R=base,**{'R+':r['R+']},Form=form,
                Veto=NONE if veto else base,Boundary=r['Only4'],Wide=wide,Confirm=confirm,
                **{'R++':result},action=reason,same_core=int(same),equivalent=int(tied),
                veto_flag=int(veto),boundary_flag=int(move))


def freeze(r12,r15,split):
    return [dict(chat_id=r['chat_id'],vertical=r['vertical'],fold=r['fold'],**predict(r))
            for r in model_inputs(r12,r15,split)]


def score(rows,truth):
    assert len(rows)==len(truth)==len({r['chat_id'] for r in rows})
    for r in rows:
        t = truth[r['chat_id']]
        # Strict scoring preserves even annotation whitespace.
        assert t and t.strip()
        r['target'] = t
        for k in METHODS:
            r['error_'+k] = Q.classify(t,r[k])
    return L.performance(rows,METHODS)


def validate(rows,chats,folds=None):
    """The buyer substring must exist literally. No price is synthesized."""
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    assert {c.uid for c in chats}=={r['chat_id'] for r in rows}
    byid = {c.uid:c for c in chats}
    seen = {}
    ordered = []
    for r in rows:
        c = byid[r['chat_id']]
        ordered.append(c)
        assert r['vertical']==c.v
        fold = int(r['fold'])
        if folds is not None:
            assert 1<=fold<=5 and fold==folds[c.uid]
            assert fold==seen.setdefault(c.template,fold)
        else:
            assert fold==0
        for val in {r[k] for k in METHODS}:
            assert val and val.strip()==val
            if val!=NONE:
                assert any(not role and val in text for role,text in c.turns)
    return ordered


def paired(rows,chats):
    result = []
    for other in ('R++','Wide','Confirm','R+'):
        pairs = [dict(chat_id=r['chat_id'],target=r['target'],L=r['R'],M=r[other]) for r in rows]
        result.extend(dict(model=other,**entry) for entry in M.paired(pairs,chats))
    return result


def audit_ranks(rows,r12,name):
    """Post-scoring only. Rank 0 denotes an absent literal, blank denotes a negative chat."""
    positives = {r['chat_id']:r for r in rows if r['target']!=NONE}
    for r in rows:
        r['target_rank_R'] = 0 if r['target']!=NONE else ''
    with zipfile.ZipFile(r12) as z,io.TextIOWrapper(
            z.open('candidates_'+name+'.csv'),encoding='utf-8-sig',newline='') as stream:
        for item in csv.DictReader(stream,strict=True):
            row = positives.get(item['chat_id'])
            if row is not None and row['target']==item['literal']:
                rank = int(item['rank'])
                assert rank>0 and row['vertical']==item['vertical']
                row['target_rank_R'] = min(row['target_rank_R'] or rank,rank)


def report(dest,name,rows,chats,truth,r12):
    if name=='test':
        assert truth is None and all('target' not in r for r in rows)
        L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['R++']) for r in rows],chats,dest)
        L.save(dest,'answer_wide',[dict(chat_id=r['chat_id'],target_price=r['Wide']) for r in rows])
        assert len(rows)==3349
    else:
        metrics = score(rows,truth)
        audit_ranks(rows,r12,name)
        ref = {r['vertical']:r['F1'] for r in metrics if r['model']=='R'}
        for r in metrics:
            r['delta_R'] = r['F1']-ref[r['vertical']]
        L.save(dest,'summary_'+name,metrics)
        L.save(dest,'intervals_'+name,paired(rows,chats))
        if name!='val':
            fold_scores = [dict(fold=k,**m) for k in range(1,6) for m in L.performance(
                [r for r in rows if int(r['fold'])==k],METHODS)]
            L.save(dest,'folds_'+name,fold_scores)
        counts = Counter((r['vertical'],r['action'],r['error_R'],r['error_R++']) for r in rows)
        L.save(dest,'transitions_'+name,[dict(vertical=v,action=a,before=b,after=c,n=n)
                              for (v,a,b,c),n in sorted(counts.items())])
        R.write_rows(dest,'errors_'+name,[r for r in rows if r['error_R++']!='ok'],rows[0])
        print(name,'Macro-F1',{m['model']:round(m['F1'],6) for m in metrics
                              if m['vertical']=='Macro'},flush=True)
    L.save(dest,'predictions_'+name,rows)
    R.write_rows(dest,'changes_'+name,[r for r in rows if r['R']!=r['R++']],rows[0])
    L.save(dest,'services_'+name,[r for r in rows if r['vertical']=='Services'])


def package(dest):
    names = ['answer','answer_wide']
    for name in SPLITS:
        kinds = ['predictions','changes','services']
        if name!='test':
            kinds += ['summary','intervals','transitions','errors']
        if name in ('strict','repeat'):
            kinds += ['folds']
        names.extend(k+'_'+name for k in kinds)
    file = dest/'avito_16_results.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for item in names:
            z.write(dest/(item+'.csv'),item+'.csv')
    return S.seal(file)


def scratch(path,dest):
    """No pretrained parameters. Reuse only caches generated in this run."""
    prev = dest/'model12'
    r12 = R.run(path,prev,repeat=True)
    ranks = S.make_r_signals(path,prev/'avito_12_signals.zip',dest/'ranks',repeat=True)
    r15 = U.run(path,dest/'model15',ranks=ranks,repeat=True)
    return r12,r15


def run(path,dest='outputs/experiment_16',r12=None,r15=None):
    path,dest = Path(path),Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    if r12 is None and r15 is None:
        r12,r15 = scratch(path,dest)
    if r12 is None or r15 is None:
        raise ValueError('Provide both result archives, or neither')
    # Predictions are frozen before reading labels. Never match a test ID to another split.
    outputs = {name:freeze(r12,r15,name) for name in SPLITS}
    chats,y,parts,index = Q.dataset(path)
    for name in SPLITS:
        rows = outputs[name]
        if name in parts:
            expected = {chats[i].uid:k for k,part in enumerate(parts[name],1) for i in part}
            used = R.training_rows(parts[name],())
            chosen = validate(rows,[chats[i] for i in used],expected)
            truth = {chats[i].uid:y[i] for i in used}
        else:
            chosen = validate(rows,[chats[i] for i in index[name]])
            assert [c.uid for c in chosen]==[chats[i].uid for i in index[name]]
            truth = None
            if name=='val':
                truth = {r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
        report(dest,name,rows,chosen,truth,r12)
    return package(dest)
