"""Experiment 17. Nested two-price choice with residual correction, no external weights."""
from __future__ import annotations
import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito09 as O
import avito11 as Q
import avito12 as R
import avito13 as S
import avito16 as V

NONE, CATS = L.NONE, L.CATS
BASE = 'R++'
NEW = 'Stable'
FULL = 'R+++'
METHODS = (BASE,'Basic','Gate','Pair','Consensus',FULL,NEW)
GAP = .035
# Post-hoc sensitivity check. This is a planning heuristic, not a CI for the F1 score.
MIN_GROUPS = math.ceil((1.96*.5/GAP)**2)
CACHE_VERSION = 1
SPLITS = ('strict','repeat','test','val')

# A stateless view of the same spans as Q. No vocabulary, ID frequencies or target counts.
def norm(text):
    return ' '.join(Q.DIG.sub(' # ',text).lower().replace('ё','е').split())


def tokens(prefix,s):
    words = re.findall(r'[а-яa-z]+|[#?!₽]',s)
    return [prefix+w[:5] for w in words]+[prefix+x[:4]+'_'+y[:4] for x,y in zip(words,words[1:])]


OWNER = re.compile(r'бюдж|рассчитыва|располага|укладыва|уложи|смож[её]те|возьму|заберу|дам\b|готов.{0,8}(?:заплат|оплат|дать)|потяну|могу предложить|подойдет|устроит|давайте|на руках')
SELL = re.compile(r'отд(?:ать|ам|аю)|прод(?:ать|аю|ам)|выкуп|забер[её]те|скупк|сдать|выручить|возьм[её]те|оцените|покупаете|взяли бы')
LOOK = re.compile(r'сколько (?:стоит|выйдет|будет)|получается|по чем|почем|это за|в объявлен|у вас|написан|вы (?:говорили|сказали|предлагали)|правильно|цена такая')
INCIDENTAL = re.compile(r'залог|доплат|аванс|предоплат|доставк|комисс|скидк|купил|продал|раньше|наш[её]л|предл(?:ожили|агают)|считал|обошл|уже|там |други[хе]')
PREF = re.compile(r'на (?:что|сколько)|сумм|бюдж|цену|по цене|сколько (?:дадите|предложите|хотите)|хотел|ориентир|рассчит|предлагайте|ваш[аи] цен|за сколько|за какую|в пределах')
REACTION = re.compile(r'дорог|дешев|деш[её]во|маловато|слишком|не интерес|не готов|не смогу|не получится|нереаль|не продам|за такие|хорошо|договорил|торг|соглас|меньше|отдам|устроит|не устраив|могу предложить')
MEASURE = re.compile(r'^\s*(?:км|м[²2]?|см|мм|гб|gb|шт\w*|чел\w*|мес\w*|час\w*|тонн\w*|лет|год\w*|кг|литр\w*|раз\w*|дня|дней|день|мин\w*|этаж\w*)\b|^\s*[%:х×/]')
MONEY = re.compile(r'руб|тыс|тыщ|[₽$€]|млн|милли|[тркk]\b')
FEE = re.compile(r'(?:\bза|\bв|\bна|/)\s*(?:#\s*)?(?:час|км|м\b|сут|куб|шту|единиц|смен|месяц|день|чел|метр|кв)')
MARK = re.compile(r'\b(?:за|до|от|на|в|по|дам|цена|бюджет|нужно|максимум|хочу|давайте|хотя бы|сумму|есть|примерно|пределах|районе)\s*$')
SHORT = re.compile(r'[\d\s.,₽!?]+')
DIGITS = re.compile(r'\d+')
def relative(x,y):
    if x<=0 or y<=0:
        return 0.
    d=math.log10(x/y)
    return d-3*round(d/3)


def values(s):
    return [v['value'] for v in L.mentions(s,None) if v['value']>0]


def relation(x,nums):
    if not x or not nums:
        return [0.,0.,0.,0.,0.]
    ratios=[relative(x,n) for n in nums]
    d=min(ratios,key=abs)
    return [1.,abs(d)<1.e-7,abs(d)<.15,abs(d),d]


def context(c):
    parts = [L.MASK.sub(lambda m:' '*len(m[0]),s).lower().replace('ё','е') for _,s in c.turns]
    buyer = [i for i,(side,_) in enumerate(c.turns) if not side and parts[i].strip()]
    seller = [i for i,(side,_) in enumerate(c.turns) if side and parts[i].strip()]
    nums = [values(s) for s in parts]
    return parts,buyer,seller,nums


def attrs(c,ctx,i,u,w):
    parts,buy,sell,nums=ctx
    msg=parts[i]
    raw=msg[u:w]
    before=[j for j in sell if j<i]
    after=[j for j in sell if j>i]
    ask=' '.join(parts[j] for j in before[-2:])[-200:]
    reply=' '.join(parts[j] for j in after[:2])[:200]
    l,r=msg[:u],msg[w:]
    lc,rc=norm(l[-65:]),norm(r[:65])
    a,b=norm(ask),norm(reply)
    near=lc+' @ '+rc
    x=V.magnitude(raw)
    seller_nums=[n for j in before[-3:] for n in nums[j]]
    next_nums=[n for j in after[:3] for n in nums[j]]
    previous=[n for j in buy if j<i for n in nums[j]] + values(l)
    subsequent=values(r) + [n for j in buy if j>i for n in nums[j]]
    total=len(parts)
    digits=''.join(DIGITS.findall(raw))
    h=lambda pat,s: bool(pat.search(s))
    buyertext=' '.join(parts[j] for j in buy)
    sellertext=' '.join(parts[j] for j in sell)
    f=[*(c.v==cat for cat in CATS),len(buy),len(sell),total,len(buyertext),len(sellertext),
       i,total-i-1,i/max(1,total-1),len(msg),len(l.strip()),len(r.strip()),len(ask),len(reply),
       len(before),len(after),i-before[-1] if before else 0,after[0]-i if after else 0,
       len(nums[i]),sum(len(nums[j]) for j in buy),sum(len(nums[j]) for j in sell),
       len(previous),len(subsequent),len(seller_nums),len(next_nums),
       *relation(x,seller_nums),*relation(x,next_nums),*relation(x,previous),*relation(x,subsequent),
       math.log1p(x),len(digits),len(digits)-len(digits.rstrip('0')),len(raw),
       raw.isdecimal(),raw.endswith('.'),raw.endswith(('т','р','к','k')),h(MONEY,raw),
       bool(re.search(r'\d\s+\d',raw)),'.' in raw,',' in raw,
       r.startswith('.'),r.startswith(','),r.startswith(' '),r[:1].isalpha(),
       '?' in r[:40],bool(SHORT.fullmatch(msg)),h(MARK,lc),h(MEASURE,r),h(FEE,rc),h(FEE,norm(raw)),
       h(PREF,ask),h(REACTION,reply),h(SELL,buyertext),h(OWNER,buyertext),h(SELL,sellertext),
       h(OWNER,sellertext),h(LOOK,near),h(INCIDENTAL,near),h(OWNER,near),h(SELL,near),
       bool(re.search(r'(?:до|не больше|в пределах|не выше|примерно|макс\w*|в районе)\s*$',lc)),
       'дорог' in near, 'дорог' in b, 'нет' in b, '?' in a,
       h(PREF,a) and len(lc+rc)<18,h(REACTION,b) and '?' in rc]
    # Adjacent n-grams retain side and distance, but not the numeral.
    words=' '.join(tokens('L',lc)+tokens('R',rc)+tokens('Q',a[-80:])+tokens('A',b[:80]))
    shape=norm(raw)
    affix=' '.join(['z'+lc[-k:] for k in (4,8,14)]+['u'+rc[:k] for k in (4,8,14)]+
                   ['a'+shape,'c'+shape+rc[:4],'z'+lc[-4:]+'@'+rc[:4]])
    return f,words,affix


def make_pool(chats):
    names,dc,lit,coords,attributes,words,edges=[],[],[],[],[],[],[]
    for k,c in enumerate(chats):
        ref={}
        ctx=None
        for i,_,spans in Q.anchors(c):
            if ctx is None:
                ctx=context(c)
            for u,w,_ in spans:
                name=c.turns[i][1][u:w]
                if name not in ref:
                    ref[name]=len(names)
                    names.append(name)
                    dc.append(k)
                lit.append(ref[name])
                coords.append((i,u,w))
                x,t,s=attrs(c,ctx,i,u,w)
                attributes.append(x)
                words.append(t)
                edges.append(s)
    return dict(names=np.array(names),dc=np.array(dc),lit=np.array(lit),coords=np.array(coords),
                x=np.asarray(attributes,np.float32),words=np.array(words),edges=np.array(edges))


def load_pool(path,chats,folder):
    # Only store stateless inputs locally. Hash and version protect against stale caches.
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'contexts.npz'
    sig=str(CACHE_VERSION)+'-'+Q.data_key(path)
    if not f.exists():
        a=make_pool(chats)
        with f.with_suffix('.tmp').open('wb') as fp:
            np.savez_compressed(fp,signature=sig,**a)
        f.with_suffix('.tmp').replace(f)
    with np.load(f,allow_pickle=False) as t:
        if str(t['signature'])!=sig:
            raise ValueError('Stale contexts. Select a new output directory.')
        d=SimpleNamespace(**{k:t[k] for k in t.files})
    d.chats=chats
    d.names=d.names.astype(object)
    d.money=np.array([V.magnitude(s) for s in d.names])
    def vector(text):
        return HashingVectorizer(n_features=32768,tokenizer=str.split,token_pattern=None,
                    lowercase=False,alternate_sign=False).transform(text)
    d.lex=sp.hstack([vector(d.words),vector(d.edges)],format='csr')
    print('Price strings, spans, numeric features',len(d.names),*d.x.shape,flush=True)
    return d


def signals(d,parts,idx,name,ranks,path):
    """For a (k,j) block, R never saw the labels of either k or j."""
    out={}
    with zipfile.ZipFile(ranks) as z:
        if json.loads(z.read('manifest.json'))!=dict(version=1,raw=Q.data_key(path)):
            raise ValueError('Rank cache and dataset disagree')
        for omit,rows in R.jobs(parts,idx,name):
            if len(omit)>2:
                continue
            b=S.read_arrays(z,Q.member(name,omit))
            assert np.array_equal(rows,b['rows'])
            tr=R.training_rows(parts,omit)
            Q.validate_split(d.chats,tr,rows,bool(omit))
            ids=b['ids']
            assert np.array_equal(ids,np.flatnonzero(np.isin(d.dc,rows)))
            assert np.array_equal(ids,d.lit[b['span']])
            g=M.Segments(d.dc[ids])
            a=g.top(b['full'])
            alt=b['full'].copy()
            alt[a]=-1.
            j=g.top(alt)
            h=np.searchsorted(rows,g.ids)
            assert np.array_equal(rows[h],g.ids)
            sig=np.column_stack([b['full'],b['zero'],b['q']])
            assert np.allclose(g.sum(sig[:,0])+b['full_none'][h]+b['full_missing'][h],1.)
            for fixed in b['fixed'][:,:2].T:
                ok=fixed>=0
                assert np.array_equal(d.dc[fixed[ok]],rows[ok])
            out[omit]=dict(row=g.ids,count=g.count,ia=ids[a],ib=ids[j],
                    sa=b['span'][a],sb=b['span'][j],u=sig[a],v=sig[j]*(g.count>1)[:,None],
                    none=b['full_none'][h],missing=b['full_missing'][h],
                    anchor=b['fixed'][h,0],guard=b['fixed'][h,1])
    return out


def summarize(folder,split,rows,ordered,truth):
    files=[]
    def store(key,data,example=None):
        name=key+'_'+split
        if example is None:
            assert data
            L.save(folder,name,data)
        else:
            R.write_rows(folder,name,data,example)
        files.append(name+'.csv')
    if split=='test':
        assert truth is None
        L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r[NEW]) for r in rows],ordered,folder)
        files.append('answer.csv')
        (folder/'answer.txt').write_bytes((folder/'answer.csv').read_bytes())
    else:
        for r,t in zip(rows,truth,strict=True):
            assert t is not None and t.strip() and 'target' not in r
            r['target']=t
            for method in METHODS:
                r['error_'+method]=Q.classify(t,r[method])
        metrics=L.performance(rows,METHODS)
        bycat={r['vertical']:r['F1'] for r in metrics if r['model']==BASE}
        for r in metrics:
            r['delta']=r['F1']-bycat[r['vertical']]
        store('summary',metrics)
        print(split,[(r['model'],round(r['F1'],6),r['errors']) for r in metrics if r['vertical']=='Macro'],flush=True)
        # Uncertainty of the paired change, conditional on fixed predictions.
        comparisons=[]
        for method in METHODS[1:]:
            pairs=[dict(chat_id=r['chat_id'],target=r['target'],L=r[BASE],M=r[method]) for r in rows]
            comparisons.extend(dict(model=method,**x) for x in M.paired(pairs,ordered))
        store('intervals',comparisons)
        if split!='val':
            store('folds',[dict(fold=k,**r) for k in range(1,6) for r in L.performance(
                         [row for row in rows if row['fold']==k],METHODS)])
        store('errors',[r for r in rows if r['error_'+NEW]!='ok'],rows[0])
        counts=Counter((r['vertical'],r['action'],r['error_'+BASE],r['error_'+NEW]) for r in rows)
        store('transitions',[dict(vertical=v,action=a,before=b,after=c,n=n)
                             for (v,a,b,c),n in sorted(counts.items())])
    store('predictions',rows)
    store('services',[r for r in rows if r['vertical']=='Services'])
    store('changes',[r for r in rows if r[BASE]!=r[NEW]],rows[0])
    return files


def support(chats,y,parts,split):
    """Count distinct positive training templates in each category, never held rows."""
    folds=parts[split] if split in parts else parts['strict']
    counts={}
    for k in (range(1,6) if split in parts else [0]):
        ids=R.training_rows(folds,(k-1,) if k else ())
        groups={v:set() for v in CATS}
        for i in ids:
            assert y[i] is not None
            if y[i]!=NONE:
                groups[chats[i].v].add(chats[i].template)
        for v,g in groups.items():
            counts[k,v]=len(g)
    return counts


def evaluate(path,folder,data,results,r12,r15):
    chats,y,parts,idx=data
    tables={}
    for split in SPLITS:
        if split in parts:
            used=R.training_rows(parts[split],())
            folds={chats[i].uid:k for k,part in enumerate(parts[split],1) for i in part}
            arr=results[split]
        else:
            used=idx[split]
            folds=None
            arr=results['deploy']
        frozen=V.freeze(r12,r15,split)
        ordered=V.validate(frozen,[chats[i] for i in used],folds)
        counts=support(chats,y,parts,split)
        if split in parts:
            for k,held in enumerate(parts[split],1):
                fake=y.copy()
                fake[held]=NONE
                other=support(chats,fake,parts,split)
                assert all(other[k,v]==counts[k,v] for v in CATS)
        rows=combine(frozen,arr,chats,used,counts)
        assert len(rows)==len(used)
        tables[split]=(rows,ordered)
    # Do not open the validation key until all decisions have been made.
    labels={c.uid:t for c,t in zip(chats,y,strict=True) if t is not None}
    key={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
    files=[]
    for split,(rows,ordered) in tables.items():
        mapping=key if split=='val' else labels
        truth=None if split=='test' else [mapping[c.uid] for c in ordered]
        files.extend(summarize(folder,split,rows,ordered,truth))
    dest=folder/'avito_17_results.zip'
    with zipfile.ZipFile(dest.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for item in files:
            z.write(folder/item,item)
    return S.seal(dest)


def views(d,folds,blocks,omit):
    train=[]
    for child,rows in R.child_indices(folds,omit):
        b=blocks[child]
        assert set(child)>set(omit)
        used=R.training_rows(folds,child)
        assert not np.intersect1d(used,np.r_[rows,blocks[omit]['row']]).size
        train.append(R.subset(b,np.isin(b['row'],rows)))
    tr=R.concat(train)
    va=blocks[omit]
    for b,expected in [(tr,R.training_rows(folds,omit)),(va,None)]:
        assert len(b['row'])==len(set(b['row']))
        if expected is not None:
            assert np.array_equal(np.sort(b['row']),np.intersect1d(d.dc,expected))
    Q.validate_split(d.chats,np.sort(tr['row']),va['row'],bool(omit))
    return SimpleNamespace(**tr),SimpleNamespace(**va)


def safe(p):
    return logit(np.clip(p,.0005,.9995))


def light(x):
    # Compress lengths and counts without fitting a scaler across folds.
    return np.arcsinh(x)*.6


def design(d,b,duel,contextual=True):
    x,y=d.x[b.sa],d.x[b.sb]
    cat=x[:,:4]
    dual=b.count>1
    a,b2=b.u,b.v
    both=a+b2
    share=a/np.maximum(both,1.e-9)
    lock=np.column_stack([b.anchor<0,b.guard<0,b.ia==b.anchor,b.ia==b.guard,
                   (b.ib==b.anchor)&dual,(b.ib==b.guard)&dual])
    same=(d.coords[b.sa,0]==d.coords[b.sb,0])&dual
    span=same&(d.coords[b.sa,1]<d.coords[b.sb,2])&(d.coords[b.sa,2]>d.coords[b.sb,1])
    value1,value2=d.money[b.ia],d.money[b.ib]
    ratio=np.log10(np.maximum(value1,1.e-7)/np.maximum(value2,1.e-7))
    valid=(value1>0)&(value2>0)&dual
    rel=(ratio-3*np.round(ratio/3))*valid
    order=np.sign(b.sa-b.sb)
    eq=valid&(np.abs(rel)<1.e-7)
    change=light(x)-light(y)
    links=np.column_stack([span,same,order,valid,eq,rel,np.sign(rel),abs(rel),
                 np.abs(rel)<.10,eq*order,eq*np.sign(change[:,50]),np.sign(ratio)*valid,
                 np.sign(rel)*order,abs(d.coords[b.sa,0]-d.coords[b.sb,0])])
    if duel:
        off=safe(share[:,0])
        base=np.column_stack([cat,lock,links,share,both,a,b2,.23*safe(share),
               .22*(safe(a)-safe(b2)),.3*off[:,None]*cat,share*span[:,None],
               share*eq[:,None],share*order[:,None],span[:,None]*cat,cat*order[:,None],
               cat*np.sign(rel[:,None]),cat*eq[:,None],.2*off*span,.2*off*eq])
        raw=np.column_stack([change,.4*light(x),.4*light(y),.65*change*span[:,None],
                             .55*change*cat[:,3:4]])
    else:
        off=safe(both[:,0])
        base=np.column_stack([cat,lock,links,dual,np.log1p(b.count),a,b2,both,
              share,.28*safe(both),.28*safe(a),b.none,b.missing,.3*safe(b.none),
              .2*safe(b.missing),.25*off[:,None]*cat,cat*lock[:,0:1],
              cat*b.none[:,None],cat*b.missing[:,None]])
        raw=np.column_stack([light(x),.45*light(y),.45*change,.60*light(x)*cat[:,3:4]])
    features=np.column_stack([base,raw]) if contextual else base
    dense=np.ascontiguousarray(features,dtype=np.float32)
    linear=sp.csr_matrix(dense,dtype=np.float64)
    if contextual:
        left,right=d.lex[b.sa],d.lex[b.sb]
        terms=left-right if duel else left+right.multiply(b2[:,0:1])
        linear=sp.hstack([linear,terms*3.2],format='csr')
    return off,linear,dense


def ridge(train,test,gold,penalty):
    prior,x,_=train
    def cost(w):
        z=prior+x@w
        return (np.logaddexp(0.,z).sum()-gold@z+.5*penalty*(w@w),
                x.T@(expit(z)-gold)+penalty*w)
    result=minimize(cost,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=65,ftol=1.e-8,maxcor=6))
    if not np.isfinite(result.fun) or (not result.success and result.status!=1):
        raise RuntimeError(result.message)
    return test[1]@result.x


def trees(train,test,gold,duel):
    """Shallow Newton updates around frozen R scores with shrunk leaf values."""
    off,_,x=train
    z=off.copy()
    delta=np.zeros_like(test[0])
    rounds=56
    for step in range(rounds):
        p=expit(z)
        grad=gold-p
        hess=np.maximum(p*(1.-p),.015)
        tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=32 if duel else 62,
                    max_features=.45,random_state=1733+step)
        tree.fit(x,grad/hess,sample_weight=hess)
        idx=tree.apply(x)
        num=tree.tree_.node_count
        leaf=np.bincount(idx,weights=grad,minlength=num)/(np.bincount(idx,weights=hess,minlength=num)+9.)
        inc=.07*np.clip(leaf,-1.,1.)
        z+=inc[idx]
        delta+=inc[tree.apply(test[2])]
    return delta


def head(d,tr,va,y,duel,contextual):
    assert set(np.flatnonzero(y!=None))==set(tr.row)
    first=d.names[tr.ia]==y[tr.row]
    second=(d.names[tr.ib]==y[tr.row])&(tr.count>1)
    inside=first|second
    mask=inside&(tr.count>1) if duel else np.ones(len(first),bool)
    sub=SimpleNamespace(**R.subset(vars(tr),mask))
    gold=(first if duel else inside)[mask].astype(float)
    train=design(d,sub,duel,contextual)
    test=design(d,va,duel,contextual)
    logit_delta=ridge(train,test,gold,32. if duel else 42.)
    tree_delta=trees(train,test,gold,duel)
    p=expit(test[0]+.5*logit_delta+.5*tree_delta)
    if duel:
        p[va.count==1]=1.
    return p


def estimate(d,tr,va,y):
    # Keep only labels for the inner, double-excluded examples.
    masked=O.masked(y,tr.row)
    assert set(tr.row).isdisjoint(va.row)
    truth=masked[tr.row]
    prices=np.where(tr.anchor<0,NONE,d.names[tr.anchor])
    cuts={}
    for j,v in enumerate(CATS):
        group=d.x[tr.sa,j]>0
        cuts[v]=np.sum(group&(truth==prices)&(truth!=NONE))/max(1,
                 np.sum(group&(truth!=NONE))+np.sum(group&(prices!=NONE)))
    heads={}
    for flag in (True,False):
        heads['presence' if flag else 'basic_presence']=head(d,tr,va,masked,False,flag)
        heads['duel' if flag else 'basic_duel']=head(d,tr,va,masked,True,flag)
    return dict(row=va.row,top=d.names[va.ia].astype(str),
                runner=np.where(va.count>1,d.names[va.ib],NONE).astype(str),
                cut=np.array([cuts[d.chats[i].v] for i in va.row]),
                prior_top=va.u[:,0],prior_runner=va.v[:,0],**heads)


def choose(base,top,runner,cut,presence,duel,gate=True,pair=True):
    """One price vs abstain. Hysteresis protects the old choice near a tie."""
    if base not in (NONE,top,runner):
        return base
    if base==NONE and not gate:
        return base
    winner=top if duel>=.5 or runner==NONE else runner
    if base!=NONE and (not pair or abs(2*duel-1.)<.075):
        winner=base
    exact=presence*(duel if winner==top else 1.-duel)
    if base==NONE:
        return winner if exact>cut+GAP else NONE
    return NONE if gate and exact<cut-GAP else winner


def train(d,y,parts,idx,name,ranks,path,isolation=False):
    folds=parts[name]
    blocks=signals(d,folds,idx,name,ranks,path)
    saved=[]
    for k in range(5):
        tr,va=views(d,folds,blocks,(k,))
        result=estimate(d,tr,va,y)
        if isolation:
            fake=y.copy()
            fake[folds[k]]='HELD_LABEL_SENTINEL'
            again=estimate(d,tr,va,fake)
            for key in result:
                assert np.array_equal(result[key],again[key]),key
        saved.append(dict(**result,fold=np.full(len(va.row),k+1)))
        print(name,'fold',k+1,len(tr.row),len(va.row),'isolation',isolation,flush=True)
    return R.concat(saved)


def deployment(d,y,parts,idx,ranks,path):
    blocks=signals(d,parts['strict'],idx,'strict',ranks,path)
    tr,va=views(d,parts['strict'],blocks,())
    return dict(**estimate(d,tr,va,y),fold=np.zeros(len(va.row),int))


def combine(frozen,arr,chats,indices,counts):
    # Use indices specific to this split. No cross-split join by ID.
    ids={chats[i].uid:i for i in indices}
    assert len(ids)==len(indices)==len(frozen)
    out=[]
    found={i:j for j,i in enumerate(arr['row'])}
    assert len(found)==len(arr['row'])
    for b in frozen:
        i=ids[b['chat_id']]
        chat=chats[i]
        assert chat.v==b['vertical']
        base=b[BASE]
        r=dict(chat_id=chat.uid,vertical=chat.v,fold=int(b['fold']),**{BASE:base})
        if i in found:
            j=found[i]
            assert int(arr['fold'][j])==r['fold']
            details={k:v[j] for k,v in arr.items() if k not in ('row','fold')}
            args=(base,details['top'],details['runner'],details['cut'])
            main=(details['presence'],details['duel'])
            r['Gate']=choose(*args,*main,pair=False)
            r['Pair']=choose(*args,*main,gate=False)
            r['Basic']=choose(*args,details['basic_presence'],details['basic_duel'])
            r[FULL]=choose(*args,*main)
            r['Consensus']=r[FULL] if r[FULL]==r['Basic'] else base
        else:
            assert base==NONE
            details={k:'' for k in arr if k not in ('row','fold')}
            r.update({m:base for m in METHODS[1:]})
        r['train_positive_groups']=counts[r['fold'],chat.v]
        r[NEW]=r['Gate'] if r['train_positive_groups']>=MIN_GROUPS else base
        r['gate_action']=R.action(base,r['Gate'])
        for pred in set(r[m] for m in METHODS):
            assert pred and pred.strip()==pred
            if pred!=NONE:
                assert any(not s and pred in t for s,t in chat.turns)
        r.update(details)
        r['action']=R.action(base,r[NEW])
        out.append(r)
    return out


def checkpoint(folder,path,results):
    dest=folder/'avito_17_replay.zip'
    with zipfile.ZipFile(dest.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(dict(version=CACHE_VERSION,raw=Q.data_key(path))))
        for k in ('strict','repeat','deploy'):
            S.save_arrays(z,k+'.npz',**results[k])
    return S.seal(dest)


def run(path,folder='outputs/experiment_17',r12=None,r15=None,ranks=None,replay=None,isolation=False):
    folder,path=Path(folder),Path(path)
    folder.mkdir(parents=True,exist_ok=True)
    if r12 is None and r15 is None:
        r12,r15=V.scratch(path,folder)
        ranks=folder/'ranks'/'r_nested.zip'
    if r12 is None or r15 is None:
        raise ValueError('Both R and R+ archives are required')
    data=Q.dataset(path)
    chats,y,parts,idx=data
    if replay is not None:
        with zipfile.ZipFile(replay) as z:
            sig=dict(version=CACHE_VERSION,raw=Q.data_key(path))
            if json.loads(z.read('manifest.json'))!=sig:
                raise ValueError('Different raw data or cache version')
            results={k:S.read_arrays(z,k+'.npz') for k in ('strict','repeat','deploy')}
    else:
        if ranks is None:
            raise ValueError('Training requires nested rank predictions')
        d=load_pool(path,chats,folder)
        with threadpool_limits(limits=1):
            results={name:train(d,y,parts,idx,name,ranks,path,isolation) for name in ('strict','repeat')}
            results['deploy']=deployment(d,y,parts,idx,ranks,path)
        checkpoint(folder,path,results)
    return evaluate(path,folder,data,results,r12,r15)
