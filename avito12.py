"""Experiment R. Joint exact-string choice and controlled changes to P."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito08 as N
import avito09 as O
import avito10 as P
import avito11 as Q

NONE=L.NONE
CATS=L.CATS
FOCUS='Services'
BLOCKS=tuple(range(5))
METHODS=('P','Guard','Q','Return','Filter','Switch','Plain','R')
SPLITS=('strict','repeat')


def complement(omit):
    return tuple(i for i in BLOCKS if i not in omit)


def triple_priors(e,y,parts):
    """Two training groups. Reuse a single-group first-stage fit only within its split."""
    f=e.f
    single={}
    def base(keep):
        tr=Q.unite(parts,keep)
        va=Q.unite(parts,complement(keep))
        Q.validate_split(f.chats,tr,va)
        b,values=L.base_predict(f,O.masked(y,tr),tr,f,va)
        assert np.array_equal(b,f.positions(va))
        table=np.full((len(f.names),3),np.nan)
        table[b]=values
        return table
    for omit in combinations(BLOCKS,3):
        left,right=keep=complement(omit)
        tr=Q.unite(parts,keep)
        va=Q.unite(parts,omit)
        a=f.positions(tr)
        b=f.positions(va)
        inside=np.full((len(a),3),np.nan)
        for fit,held in ((left,right),(right,left)):
            if fit not in single:
                single[fit]=base((fit,))
            ids=f.positions(parts[held])
            inside[np.searchsorted(a,ids)]=single[fit][ids]
        assert np.isfinite(inside).all()
        masked=O.masked(y,tr)
        scores=Q.prior_scores(M.Block(e,tr,a,inside),masked,M.Block(e,va,b,base(keep)[b]))
        cuts=L.cutoffs(f,masked,tr,a,inside)
        yield omit,b,scores,np.array([cuts[v] for v in CATS])


def triple_local(d,y,parts):
    for omit in combinations(BLOCKS,3):
        tr=Q.unite(parts,complement(omit))
        va=Q.unite(parts,omit)
        Q.validate_split(d.chats,tr,va)
        yield omit,Q.learn(d,O.masked(y,tr),tr,va)


def stage_name(name,omit,kind):
    return name+'_'+''.join(map(str,omit))+'_'+kind+'.npz'


def stage_scores(d,y,parts,e,name,folder,kind):
    """Write independent restartable numeric stages. No serialized Python objects."""
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    if kind=='lm':
        stream=triple_priors(e,y,parts)
    else:
        assert kind=='local'
        stream=triple_local(d,y,parts)
    for omit,*values in stream:
        path=folder/stage_name(name,omit,kind)
        if kind=='lm':
            b,base,cuts=values
            data=dict(idx=b,base=base,cuts=cuts)
        else:
            data,=values
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f,**data)
        path.with_suffix('.tmp').replace(path)
        print(name,kind,omit,flush=True)

# R1. Recreate the baseline within each inner validation block.
def reference(archive,name):
    """P and Guard are decisions, never regressors fitted from outer OOF tables."""
    with zipfile.ZipFile(archive) as z,io.TextIOWrapper(
            z.open('predictions_'+name+'.csv'),encoding='utf-8-sig',newline='') as f:
        keep=('chat_id','vertical','fold','P','Guard','Q','top','calibrated','cut')
        result={}
        for row in csv.DictReader(f):
            uid=row['chat_id']
            assert uid not in result
            result[uid]={k:row[k] for k in keep}
    return result


def training_rows(parts,omit):
    return Q.unite(parts,complement(omit))


def child_indices(parts,omit):
    """Predict j only from blocks other than both j and all parent exclusions."""
    for j in complement(omit):
        child=tuple(sorted((*omit,j)))
        yield child,parts[j]


def m_records(f,va,values,cuts):
    positions=f.positions(va)
    assert values.shape==(len(positions),6) and np.isfinite(values).all()
    records={}
    for i in va:
        c=f.chats[i]
        records[i]=dict(chat_id=c.uid,vertical=c.v,best=NONE,second=NONE,gate=0.,
            score=0.,second_score=0.,M=NONE,threshold=float(cuts[CATS.index(c.v)]))
    group=M.Segments(f.groups[positions])
    p=values[:,4]
    winner=group.top(p)
    alt=p.copy()
    alt[winner]=-1.
    runner=group.top(alt)
    for i,a,b,n in zip(group.ids,winner,runner,group.count,strict=True):
        r=records[i]
        r.update(best=f.names[positions[a]],score=float(p[a]),gate=float(values[a,5]))
        if n>1:r.update(second=f.names[positions[b]],second_score=float(p[b]))
        if p[a]>=r['threshold']:r['M']=r['best']
    return records


def inner_rank(d,y,tr,va,inside,outside,held):
    """Only the conditional N head enters Rank. Preserve M's presence decision."""
    train=N.Pairs(d,tr,inside)
    test=N.Pairs(d,va[d.f.v[va]==FOCUS],outside,{r['chat_id']:r for r in held.values()})
    a=d.f.names[train.a]==y[train.ids]
    b=(d.f.names[train.b]==y[train.ids])&train.dual
    selected=(a|b)&train.dual
    x=train.rank[selected]
    t=a[selected]
    comparison=LogisticRegression(C=.032,fit_intercept=False,solver='lbfgs',max_iter=200)
    comparison.fit(np.vstack([x,-x]),np.r_[t,~t])
    cond=expit(comparison.decision_function(test.rank))
    cond[~test.dual]=1.
    rank={i:r['M'] for i,r in held.items()}
    for i,q in zip(test.ids,cond,strict=True):
        r=held[i]
        if r['M']!=NONE and N.decision(r,0.,q)[1]<.5:
            rank[i]=r['second']
    return rank


def guarded(train,held,rank,y,f,features,contexts):
    """Reproduce O.Recovery and P.Guard without fitting unused diagnostic models."""
    labels={f.chats[i].uid:y[i] for i in train}
    assert len(train)==len(labels) and None not in labels.values()
    assert set(train)==set(np.flatnonzero(y!=None)) and set(train).isdisjoint(held)
    tr=list(train.values())
    va=[r for r in held.values() if r['vertical']==FOCUS]
    recover=O.eligible(va,True)
    recovered=set()
    if recover:
        a=O.eligible(tr,True)
        p=O.fit_expert(contexts,a,labels,contexts,recover,True)[:,1]
        recovered={r['chat_id'] for r,v in zip(recover,p,strict=True) if v>=O.R_CUT}
    strong=[r for r in tr if r['best']!=NONE]
    weak=[r for r in va if r['M']==NONE and r['best']!=NONE and
          r['score']<.25 and r['chat_id'] not in recovered]
    lookup={}
    if weak:
        target=np.array([labels[r['chat_id']]==r['best'] for r in strong],float)
        batch=P.matrix(features,weak)
        prob=P.infer(P.matrix(features,strong),batch,target,'P')[0]
        for row,trace,p in zip(weak,batch[-1],prob,strict=True):
            r=dict(row,**trace,Recovery=NONE,p_score=p,p_owner=p,p_link=p,p_full=p)
            P.decide(r,features.index[r['chat_id']])
            lookup[r['chat_id']]=(r['P'],r['Guard'])
    decisions=[]
    for i,r in held.items():
        initial=r['best'] if r['chat_id'] in recovered else rank[i]
        decisions.append(lookup.get(r['chat_id'],(initial,initial)))
    return decisions


def proxy_cache(d,y,parts,folder,name):
    """N's three inner groups are the remaining three outer templates blocks."""
    for n in (3,2):
        for omit in combinations(BLOCKS,n):
            tr=training_rows(parts,omit)
            va=Q.unite(parts,omit)
            Q.validate_split(d.f.chats,tr,va)
            idx,x=N.proxy(d,O.masked(y,tr),tr,d,va)
            assert np.array_equal(idx,d.f.positions(va))
            dest=folder/stage_name(name,omit,'proxy')
            with dest.with_suffix('.tmp').open('wb') as f:
                np.savez(f,idx=idx,x=x)
            dest.with_suffix('.tmp').replace(dest)
            print('N proxy',name,omit,flush=True)


def proxy_scores(f,name,omit,folder):
    pred=np.full((len(f.names),2),np.nan)
    with np.load(folder/stage_name(name,omit,'proxy'),allow_pickle=False) as a:
        pred[a['idx']]=a['x']
    return pred


def policy_inputs(d,y,parts,folder,name,z,features,contexts,wait=None):
    f=d.f
    for omit in combinations(BLOCKS,2):
        tr=training_rows(parts,omit)
        va=Q.unite(parts,omit)
        Q.validate_split(f.chats,tr,va)
        masked=O.masked(y,tr)
        inside=np.full((len(f.names),2),np.nan)
        first=np.full((len(f.names),3),np.nan)
        train={}
        for child,held in child_indices(parts,omit):
            path=folder/stage_name(name,child,'lm')
            if wait:wait(path)
            with np.load(path,allow_pickle=False) as tab:
                idx=f.positions(held)
                pos=np.searchsorted(tab['idx'],idx)
                assert np.array_equal(tab['idx'][pos],idx)
                m=tab['base'][pos]
                train.update(m_records(f,held,m,tab['cuts']))
                first[idx]=m[:,:3]
            inside[idx]=proxy_scores(f,name,child,folder)[idx]
        a=f.positions(tr)
        assert np.isfinite(first[a]).all() and np.isfinite(inside[a]).all()
        cuts=L.cutoffs(f,masked,tr,a,first[a])
        with np.load(io.BytesIO(z.read(Q.member(name,omit))),allow_pickle=False) as tab:
            assert np.array_equal(tab['rows'],va)
            held=m_records(f,va,tab['values'],[cuts[c] for c in CATS])
        outside=proxy_scores(f,name,omit,folder)
        rank=inner_rank(d,masked,tr,va,inside,outside,held)
        decisions=guarded(train,held,rank,masked,f,features,contexts)
        ids=np.full((len(va),2),-1,int)
        for j,(i,answers) in enumerate(zip(va,decisions,strict=True)):
            for col,raw in enumerate(answers):
                if raw!=NONE:ids[j,col]=d.by_name[i,raw]
        path=folder/stage_name(name,omit,'policy')
        with path.with_suffix('.tmp').open('wb') as fp:
            np.savez(fp,rows=va,ids=ids)
        path.with_suffix('.tmp').replace(path)
        print('Inner P/Guard',name,omit,flush=True)

# R2. Local evidence for the candidate, its object, the open question and the reaction.
rx,hit=O.rx,O.hit
BID=rx(r'(?:^|[\s,])(?:за|по|до|в пределах|на сумму|тысяч|дам|отдам|предлагаю|могу дать|давайте|хочу|рассчитывал\w*|потяну|есть|всего|нужно|на руках|устроило бы|желательно|примерно|готов\w*|максимум|на|не больше|не меньше)\s*(?:в районе|тысяч|хотя бы|только|рублей)?\s*@$')
ASK=rx(r'\b(?:возьмете|устроит|рассмотр\w+|сможете|соглас\w+|подойдет|сойдемся|готовы|пойдет|договор\w+|делаете|сделае\w+|будете|дайте|нормально|потянете|реально|интерес\w+|покупаете|заберете|продадите|отдадите)\b')
ACCEPT=rx(r'\b(?:лучше|выбира\w*|устроит|подойдет|соглас\w+|именно|хочу|буду|нуж\w+|давайте|останов\w+|тогда|мне бы|готов\w*|выбра\w+|оформ\w+|можно|договор\w+|возьм\w+|беру|закаж\w+)\b')
LABEL=rx(r'(?:бюджет\w*|на оплату|по цене|цен[ау]|денег|на руках|стоимость|ставка|оплата|расчет|сумма|за работу|прайс|за заказ|на объект|вознагражден\w*)[^\d.!?]{0,31}@$')
UNIT=rx(r'^@\s*[-хx×]?\s*(?:час\w*|чел\w*|персон\w*|дн[яей]|сут\w*|штук\w*|шт|см|мм|м[²³23]?|кг|км|тонн\w*|лет|год\w*|машин\w*|килограмм\w*|куб\w*|метр\w*|вт|гб|gb|двер\w*|л|сек\w*|мин\w*|месяц\w*|комн\w*|этаж\w*|раз\w*|квадрат\w*|пассажир\w*|литр\w*|%)(?!\w)')
ALTERNATIVE=rx(r'\b(?:предлагали|предложили|предлагают|просили|просят|наш[её]л\w*|нашла|считал\w*|оценили|у других|другой|другие|уже есть|конкурент\w*|договорился|договорилась|заказал\w*|там за|купил\w*)\b')
DONE=rx(r'\b(?:уже|договорил\w+|начал\w+|купил\w*|заказал\w*|сделал\w*|отдал\w*|заплати\w+|вчера|в прошл\w*|обошл\w+|выстав\w+|сторговал\w*)\b')
NEGATIVE=rx(r'(?:не (?:устраив\w*|готов\w*|подход\w*|буду|интерес\w*|соглас\w*|нужно|смогу|потяну)|(?:за|на) (?:столько|эти деньги|такую сумму)|дорог\w*|мало(?:вато)?\b|слишком|накладно|лучше нов\w*|смысл\w*|невыгодно|нет таких денег|дороже чем)')
OTHER=rx(r'(?:налог|платеж|комисси|долг\b|остаток|доплат|залог|взнос|переплат|аванс|страховк|расход|компенсаци|прибыл|скидк|отдельно|включен|сдач[аи]|арест|заблокир\w*|зарабатыв\w*|зарплат\w*|выручк\w*)')
COST=rx(r'\b(?:сколько будет|стоит|стоить|получается|обойдется|по чем|цен[ау]|стоимост\w+|почем|за метр|тариф\w*|актуальн\w*|ука[зж]\w+|объявлен\w+|написан\w*|стои[тм]|правильно)\b')
BY=rx(r'@\s*(?:руб\w*|[тркk₽]|тыс\w*)?\.?\s*(?:/|по |за |на |в )\s*(?:од\w* |1 )?(?:час|смен|день|сут|ноч|кажд|чел|шт|рейс|м[²2]|метр|кв|мес|кг|км|гост|недел)')
DIRECTION=rx(r'\b(?:минимум|меньше|дешевле|на руки|заберете|выкуп\w*|покупаете|могу продать|отдам|продам|выручить|стоит в профиле|забирайте|прошу|готов отдать|отдаю|готов продать)\b')
BLANK=rx(r'(?:сколько(?:\s+у вас)?\s+(?:стоит|выйдет|будет|обойдется)|какая стоимость|цен[ау]\s*[?]|по стоимости|озвучьте цен\w*)')
QUOTE=rx(r'(?:в объявлении|у вас|вы (?:же |мне )?(?:сказали|писали|предлагали)|правильно понял|то есть|это за|такая цена|получается|за что|вы говорили)')
WILL=rx(r'готов\w* (?:был\w* )?(?:за|по|купить|отдать|заплатить|оплатить|взять|до)|(?:хочу|буду|могу|смог\w*|давайте|нужно) (?:по |за |на |до )?@|(?:за |по )?@.{0,20}(?:оплати\w*|сделае\w*|сможете|соглас\w*|устроит|возьм\w*|сойдемся|интересно|заберу|договор\w*)|на руки|(?:у меня|есть|всего|в наличии) (?:только |всего )?@')
FIELD=rx(r'^\s*(\d{1,2})[.)\s:-]+\s*$')
PRICE_FIELD=rx(r'(?:цен[ау]|бюджет|стоимость|оплата|сумм\w+|рассчитыва\w+|хотели бы)')
TOKEN=rx(r'[а-яa-z]{3,}')
STOP={'здр','прив','добр','день','утро','како','скол','можн','если','когд','есть','сейч','пожа','спас','сказ','буде','нужн','кото','тако','подс','меня','цена','хоро','хочу','стои','полу','ваша','кака','може','этог','себе','очен'}


def topic(s):
    return {x[:4] for x in TOKEN.findall(s)}-STOP


def cues(th,i,u,w,raw):
    msg=th.msg
    text=msg[i]
    a=text[:u][-125:]
    b=text[w:][:125]
    l=L.EVENT_BREAK.split(a)[-1][-62:]
    r=L.EVENT_BREAK.split(b)[0][:62]
    left=L.clean(l)+' @'
    right='@ '+L.clean(r)
    clause=left+right[1:]
    near=L.clean(a+' @ '+b)
    earlier,later,price,other=th.links(i)
    prev=msg[earlier[-1]].strip() if earlier else ''
    answer=msg[later[0]].strip() if later else ''
    q=msg[price[1]] if price[1]>=0 else ''
    rival=msg[other[1]] if other[1]>=0 else ''
    value=O.amount(raw)
    same,lower,higher,any_prev=P.relation(value,[v for j in earlier[-3:] for v in th.values[j]])
    echoed,discount,raised,any_reply=P.relation(value,[v for j in later[:2] for v in th.values[j]])
    other_nums=bool(Q.DIG.search(l) or Q.DIG.search(r))
    numq=bool(hit(P.NONPRICE_Q,prev) or hit(Q.Q_SPEC,prev))
    priceq=bool(hit(P.MONEY_Q,prev) or hit(P.IMPLIED,prev))
    price_link=bool(q) and price[0]>=other[0] and price[0]>.24
    many=bool(earlier) and len(th.values[earlier[-1]])>=2
    field=FIELD.match(a.split('\n')[-1])
    matched_field=bool(field and any(re.search(r'(?:^|\n)\s*'+field[1]+r'[ .):-]+[^\n]{0,36}(?:цен[ау]|сумм\w*|бюджет|стоимост\w*)',msg[j]) for j in earlier[-3:]))
    spec=hit(UNIT,right) or hit(Q.SIZE,clause) or hit(Q.CLOCK,near)
    certain=hit(WILL,clause)
    ask=hit(ASK,clause)
    bid=hit(BID,left)
    label=hit(LABEL,L.clean(a)+' @')
    neg=hit(NEGATIVE,clause)
    quote=hit(QUOTE,near)
    choose=hit(ACCEPT,clause)
    alt=hit(ALTERNATIVE,clause)
    done=hit(DONE,clause)
    tariff=hit(COST,clause)
    rate=hit(BY,clause) or hit(Q.RATE_END,raw)
    component=hit(OTHER,clause)
    sale=th.sale
    revenue=hit(DIRECTION,near)
    cash=hit(P.CASH,raw) or hit(Q.DENOM,raw) or hit(Q.DENOM,b[:8])
    objection=hit(P.PRICE_REACT,answer[:180])
    terse=len((l+r).strip())<10
    support=objection or echoed or (any_reply and (raised or discount))
    active=certain or ask or label or bid
    bare=raw.isdecimal()
    different=other_nums and len(Q.DIG.findall(text))>2
    overlap=topic(clause)
    next_buyer=next((msg[j] for j in th.b if i<j<=i+2 and (not later or j<later[0])),'')
    pre_buyer=next((msg[j] for j in reversed(th.b) if i-2<=j<i and (not earlier or j>earlier[-1])),'')
    setup=hit(ACCEPT,pre_buyer[-90:]) or hit(BID,L.clean(pre_buyer)+' @')
    follow=hit(ASK,next_buyer[:90]) or hit(ACCEPT,next_buyer[:90])
    flags=[active,certain,ask,bid,label,priceq,price_link,matched_field,choose,rate,
           revenue,objection,echoed,raised,discount,terse,alt,done,neg,quote,tariff,
           spec,numq,component,other_nums,different,many,same,any_reply,any_prev,sale,
           hit(BLANK,near),hit(Q.TOTAL,near),hit(Q.FINAL,near),hit(Q.ALLOC,near),
           hit(P.YES_NO,answer),hit(Q.RETRACT,near),hit(Q.PAST,pre_buyer[-75:]),
           hit(Q.QUOTED,pre_buyer[-75:]),hit(NEGATIVE,pre_buyer[-75:]),hit(NEGATIVE,next_buyer[:90]),
           setup,follow,hit(PRICE_FIELD,near),cash,raw.isalpha(),bare,
           bool(b.lstrip().startswith('?')),not l.strip(),not r.strip(),not prev,not answer,
           bool(overlap&topic(prev)),bool(overlap&topic(answer)),bool(overlap&topic(th.msg[th.b[0]][:100])),
           bool(overlap&topic(q)),bool(overlap&topic(rival)),bool(field),
           certain and not spec,active and support,active and spec,active and neg,
           neg and (quote or same),neg and alt,neg and not same,neg and not active,
           (choose or bid) and same and not neg,same and many and not neg,
           same and tariff,same and quote,same and (not choose) and (not bid),
           done and alt,alt and support,alt and not active,alt and not done,
           sale and revenue,sale and price_link,sale and objection,sale and terse,
           sale and (priceq or price_link) and not spec,priceq and not numq,
           priceq and support,priceq and terse,price_link and objection,price_link and spec,
           price_link and terse and not numq,price_link and different,price_link and not priceq,
           numq and not priceq,numq and bare,numq and spec,terse and any_prev,terse and support,
           tariff and not active,tariff and quote,tariff and rate,different and label,
           component and not active,rate and active,rate and not active,setup and terse,
           follow and terse,not cash and spec,cash and not spec,hit(Q.MODEL,clause) and bare,
           hit(O.QUANTITY,clause),hit(O.DETAIL,rival) and not priceq,
           min(price[0],1.),min(other[0],1.),np.log1p(len(text))/6]
    lex=' '.join(O.stems('l_',l[-46:])+O.stems('r_',r[:46])+
                 O.stems('q_',q[-70:])+O.stems('a_',answer[:75])+
                 O.stems('p_',pre_buyer[-40:])+O.stems('n_',next_buyer[:40]))
    edge=Q.strip_numbers(l[-29:])+' @ '+Q.strip_numbers(r[:29])
    return np.asarray(flags,np.float32),lex,edge


class Evidence:
    """Stateless features only. Repeated mentions are pooled by literal in one chat."""
    def __init__(self,d):
        self.d=d
        fixed=[]
        words=[]
        chars=[]
        last=-1
        for s,(i,u,w) in enumerate(d.offsets):
            h=d.sc[s]
            if h!=last:
                th=P.Thread(d.chats[h])
                last=h
            raw=d.names[d.literal[s]]
            x,lex,edge=cues(th,i,u,w,raw)
            fixed.append(x)
            words.append(lex)
            chars.append(edge)
        self.local=np.stack(fixed)
        self.words=L.hashed(words,'words')
        self.chars=L.hashed(chars,'chars')
        self.maximum=np.zeros((len(d.names),self.local.shape[1]),np.float32)
        np.maximum.at(self.maximum,d.literal,self.local)
        self.mult=np.bincount(d.literal,minlength=len(d.names))
        self.units=np.array([r[4] for r in d.trace],object)
        self.objects=np.array([r[3] for r in d.trace],object)
        self.roles=np.array([[r[0]==k for k in P.ROLES] for r in d.trace],np.float32)
        print('R evidence',len(d.names),self.local.shape,flush=True)

# R3. Numeric cross-fit data. The held groups are part of each key.
def jobs(parts,indices,name):
    for depth in (3,2,1):
        for omit in combinations(BLOCKS,depth):
            yield omit,Q.unite(parts,omit)
    if name=='strict':
        yield (),np.concatenate([indices['test'],indices['val']])


def prepare(path,signals,archive,folder,repeat=True):
    """Full path for a fresh CPU notebook. The two Q archives are optional."""
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    if signals is None or archive is None:
        archive=Q.run(path,None,folder/'baselines'/'experiment_11',repeat=repeat)
        signals=archive.parent/'avito_11_signals.zip'
    chats,y,parts,indices=Q.dataset(path)
    d=Q.Pool(chats)
    events=M.Events(L.Matrix(chats))
    mapping=d.align(events.f)
    aux=N.Inputs(events)
    train=[chats[i] for i in Q.unite(parts['strict'],BLOCKS)]
    feat=P.Features(train)
    ctx=O.Representations(train)
    with zipfile.ZipFile(signals) as z:
        assert json.loads(z.read('manifest.json'))==dict(version=1,raw=Q.data_key(path))
        for name in SPLITS[:2 if repeat else 1]:
            stage_scores(d,y,parts[name],events,name,folder,'lm')
            stage_scores(d,y,parts[name],events,name,folder,'local')
            proxy_cache(aux,y,parts[name],folder,name)
            policy_inputs(aux,y,parts[name],folder,name,z,feat,ctx)
    return d,y,parts,indices,signals,archive,mapping


def numeric_block(d,rows,local,old_ids,values):
    r=Q.assemble(d,rows,local,old_ids,values)
    ids=r['ids']
    ix=np.searchsorted(ids,old_ids)
    prior=np.zeros((len(ids),4))
    prior[ix]=values[:,[0,1,2,5]]
    features=np.column_stack([r[k] for k in ('score','ls','ms','q','point','rank','shape')]+[prior])
    assert np.isfinite(features).all()
    return dict(rows=rows,ids=ids,span=r['span'],document=r['doc'],features=features)


def build_block(d,parts,indices,name,omit,va,z,folder,mapping,wait=None,with_policy=True):
    if len(omit)==3:
        lm=folder/stage_name(name,omit,'lm')
        loc=folder/stage_name(name,omit,'local')
        if wait:
            wait(lm)
            wait(loc)
        with np.load(lm,allow_pickle=False) as tab,np.load(loc,allow_pickle=False) as local:
            a,s=d.subset(va)
            assert np.array_equal(local['a'],a) and np.array_equal(local['s'],s)
            return numeric_block(d,va,local,mapping[tab['idx']],tab['base'])
    with np.load(io.BytesIO(z.read(Q.member(name,omit))),allow_pickle=False) as tab:
        assert np.array_equal(tab['rows'],va)
        a,s=d.subset(va)
        assert np.array_equal(tab['a'],a) and np.array_equal(tab['s'],s)
        result=numeric_block(d,va,tab,tab['old_ids'],tab['values'])
    if len(omit)==2 and with_policy:
        path=folder/stage_name(name,omit,'policy')
        if wait:wait(path)
        with np.load(path,allow_pickle=False) as tab:
            assert np.array_equal(tab['rows'],va)
            ids=tab['ids']
            result['policy']=np.where(ids<0,-1,mapping[ids])
    return result


def write_block(z,name,omit,block):
    buf=io.BytesIO()
    np.savez(buf,**block)
    z.writestr(Q.member(name,omit),buf.getvalue())


def make_cache(path,d,parts,indices,signals,archive,folder,mapping,dest,repeat,wait=None):
    """Rows, logits and numeric positions only. Baseline columns are whitelisted."""
    dest=Path(dest)
    cache=dest/'avito_12_signals.zip'
    tmp=cache.with_suffix('.partial')
    with zipfile.ZipFile(signals) as orig,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        sig=dict(version=1,raw=Q.data_key(path))
        assert json.loads(orig.read('manifest.json'))==sig
        z.writestr('manifest.json',json.dumps(sig))
        names=SPLITS[:2 if repeat else 1]
        for name in (*names,'test','val'):
            data=reference(archive,name)
            buf=io.StringIO(newline='')
            writer=csv.DictWriter(buf,fieldnames=list(next(iter(data.values()))))
            writer.writeheader()
            writer.writerows(data.values())
            z.writestr('predictions_'+name+'.csv',buf.getvalue())
        for name in names:
            for omit,va in jobs(parts[name],indices,name):
                block=build_block(d,parts[name],indices,name,omit,va,orig,folder,mapping,wait)
                write_block(z,name,omit,block)
            print('Stored numeric blocks',name,flush=True)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(cache)
    return cache


def load_blocks(d,parts,indices,name,z):
    blocks={}
    for omit,va in jobs(parts,indices,name):
        with np.load(io.BytesIO(z.read(Q.member(name,omit))),allow_pickle=False) as tab:
            x={k:tab[k] for k in tab.files}
        assert np.array_equal(x['rows'],va)
        ids=x['ids']
        assert np.array_equal(ids,np.flatnonzero(np.isin(d.dc,va)))
        assert np.array_equal(ids,d.literal[x['span']])
        assert x['features'].shape==(len(ids),11) and np.isfinite(x['features']).all()
        assert x['document'].shape==(len(va),2) and np.isfinite(x['document']).all()
        if len(omit)==2:
            assert x['policy'].shape==(len(va),2)
            for k in x['policy'].T:
                ok=k>=0
                assert np.array_equal(d.dc[k[ok]],va[ok])
        if omit:Q.validate_split(d.chats,training_rows(parts,omit),va)
        blocks[omit]=x
    return blocks


def stack(d,parts,blocks,omit):
    """One cross-fitted row per training chat, excluding the entire parent split."""
    tr=training_rows(parts,omit)
    seen=np.zeros(len(d.chats),bool)
    matrix=np.empty((len(d.names),11))
    doc=np.empty((len(d.chats),2))
    span=np.empty(len(d.names),int)
    for child,rows in child_indices(parts,omit):
        b=blocks[child]
        assert set(omit)<set(child)
        assert not seen[rows].any()
        keep=np.isin(b['rows'],rows)
        assert np.array_equal(b['rows'][keep],rows)
        doc[rows]=b['document'][keep]
        pos=np.isin(d.dc[b['ids']],rows)
        ids=b['ids'][pos]
        matrix[ids]=b['features'][pos]
        span[ids]=b['span'][pos]
        seen[rows]=True
    assert np.array_equal(np.flatnonzero(seen),tr)
    idx=np.flatnonzero(seen[d.dc])
    assert np.array_equal(d.literal[span[idx]],idx)
    return dict(rows=tr,ids=idx,features=matrix[idx],document=doc[tr],span=span[idx])

# Joint choice of a unique literal, no offer or offer outside the candidate set.
def logp(p):
    return np.log(np.clip(p,1.e-5,1.))


class Choice:
    def __init__(self,e,b):
        d=e.d
        self.rows=rows=b['rows']
        self.ids=ids=b['ids']
        self.s=s=b['span']
        self.n=len(rows)
        group=self.group=M.Segments(d.dc[ids])
        self.docs=loc=np.searchsorted(rows,group.ids)
        self.h=h=loc[group.group]
        assert np.array_equal(rows[h],d.dc[ids])
        a=d.anchor[s]
        assert np.array_equal(ids,d.literal[s])
        scores=b['features']
        mix,l,m,free,point,rank,form,word,text,structure,gate=scores.T
        cat=d.cat[rows]
        own=cat[h]
        doc=b['document']
        order=group.top(mix)
        alt=mix.copy()
        alt[order]=-1.
        second=group.top(alt)
        lead=np.zeros(len(ids),bool)
        lead[order]=True
        runner=np.zeros(len(ids),bool)
        runner[second[group.count>1]]=True
        other=np.where(lead,second[group.group],order[group.group])
        dual=(group.count>1)[group.group]
        same=(a==a[other])&dual
        money=d.old_name[ids]
        base=np.where(money,.14*l+.48*m+.12*free+.26*mix,mix)
        total=group.sum(base)[group.group]
        self.offset=logp(base)-logp(np.clip(1.-total,.018,1.))
        high=group.maximum(scores)[group.group]
        rel=scores/(high+.002)
        diff=scores-scores[other]*dual[:,None]
        roles=e.roles[a]
        structured=np.column_stack([scores,.37*Q.odds(scores),.60*rel,
             .65*diff,np.sqrt(base),lead,runner,dual,same,~money,
             np.log1p(group.count[group.group]),np.log1p(e.mult[ids]),
             gate-m,gate-mix,gate-free,total,doc[h],.37*Q.odds(doc[h]),
             .45*Q.odds(base),mix-free,mix-point,free-point,free-gate,
             m*rank,point*form,m*form,point*rank,lead*form,lead*point,
             own*Q.odds(base)[:,None]*.4,own*gate[:,None],own*lead[:,None]])
        self.plain=np.column_stack([1.7*own,.87*structured])
        # A high score for a second surface of one core is different from another offer.
        compare=np.column_stack([e.units[a]!=e.units[a[other]],
                   e.objects[a]!=e.objects[a[other]],a>a[other],d.offsets[s,0]==d.offsets[s[other],0],
                   same&(d.offsets[s,2]>d.offsets[s[other],2]),
                   same&(d.offsets[s,1]<d.offsets[s[other],1])])*dual[:,None]
        x=e.local[s]
        self.semantic=np.column_stack([.80*x,.40*(e.maximum[ids]-x),
                   .40*(x[:,:35]-x[other,:35])*dual[:,None],
                   .48*own[:,3:4]*x[:,:44],.58*roles,.50*compare,
                   .44*d.form[s,:26],.25*d.graph[a,:60],.26*d.context[a,:34],
                   .37*diff[:,:4]*same[:,None]])
        # Each dialogue also has a distinct 'uncovered' class, including empty lists.
        available=np.zeros((self.n,5))
        available[loc]=np.column_stack([np.log1p(group.count),group.maximum(mix),
                         group.maximum(point),group.maximum(free),group.maximum(1.*money)])
        self.miss=np.column_stack([cat*2,doc,.5*Q.odds(doc),d.doc[rows,4:],available])
        self.miss_prior=logp(np.clip(doc[:,0]*(1.-doc[:,1]),.0005,.45))
        self.weight=np.where(d.v[rows]==FOCUS,1.,.65)
        self.names=d.names[ids]

    def labels(self,y):
        assert np.array_equal(self.rows,np.flatnonzero(y!=None))
        truth=y[self.rows]
        gold=(self.names==truth[self.h])
        n=np.bincount(self.h,weights=gold,minlength=self.n)
        assert np.max(n)<=1
        absent=(truth!=NONE)&(n==0)
        return gold.astype(float),absent.astype(float)

    def normalize(self,score,miss):
        peak=np.maximum(0.,miss)
        peak[self.docs]=np.maximum(peak[self.docs],self.group.maximum(score))
        raw=np.exp(score-peak[self.h])
        out=np.exp(miss-peak)
        null=np.exp(-peak)
        z=null+out+np.bincount(self.h,weights=raw,minlength=self.n)
        return raw/z[self.h],out/z,null/z,np.log(z)+peak


def choice_features(e,a,b,context):
    if not context:return a.plain,b.plain
    def build(c,w,h):
        return sp.hstack([sp.csr_matrix(c.plain),sp.csr_matrix(c.semantic),
                          w*3.9,h*3.6],format='csr',dtype=np.float64)
    # Hashing is stateless. Document frequency and feature selection are fold-local.
    w,v=L.tfidf(e.words[a.s],e.words[b.s])
    h,z=L.tfidf(e.chars[a.s],e.chars[b.s])
    return build(a,w,h),build(b,v,z)


def fit_choice(e,a,b,y,context=True):
    """Marginal proper log loss over the unique price strings plus two null outcomes."""
    assert not np.intersect1d(a.rows,b.rows).size
    gold,absent=a.labels(y)
    x,z=choice_features(e,a,b,context)
    cols=x.shape[1]
    weights=a.weight
    hits=weights[a.h]*gold
    outside=weights*absent
    penalty=17. if context else 14.
    def loss(w):
        logits=a.offset+x@w[:cols]
        missing=a.miss_prior+a.miss@w[cols:]
        p,q,_,logz=a.normalize(logits,missing)
        cost=weights@logz-hits@logits-outside@missing+.5*penalty*(w@w)
        grad=np.r_[x.T@(weights[a.h]*p-hits),a.miss.T@(weights*q-outside)]
        return cost,grad+penalty*w
    result=minimize(loss,np.zeros(cols+a.miss.shape[1]),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=85,ftol=2e-7,maxcor=6))
    if not result.success and result.status!=1:raise RuntimeError(result.message)
    w=result.x
    p,missing,null,_=b.normalize(b.offset+z@w[:cols],b.miss_prior+b.miss@w[cols:])
    assert np.isfinite(p).all()
    assert np.allclose(null+missing+np.bincount(b.h,weights=p,minlength=b.n),1.)
    return p,missing,null


def rank_block(e,y,parts,blocks,omit):
    train=stack(e.d,parts,blocks,omit)
    test=blocks[omit]
    Q.validate_split(e.d.chats,train['rows'],test['rows'],bool(omit))
    a=Choice(e,train)
    b=Choice(e,test)
    labels=O.masked(y,a.rows)
    result=dict(rows=b.rows,ids=b.ids)
    for context,key in ((False,'plain'),(True,'full')):
        p,miss,null=fit_choice(e,a,b,labels,context)
        result[key]=p
        result[key+'_none']=null
        result[key+'_missing']=miss
    return result

# R4. Reference policy, and three possible departures from its decision.
def label_ids(d,y,rows):
    """-1 is NONE, -2 is a positive outside the list. These IDs never become features."""
    assert np.array_equal(np.flatnonzero(y!=None),np.sort(rows))
    out=np.full(len(d.chats),-2,int)
    out[rows[y[rows]==NONE]]=-1
    good=np.flatnonzero((y[d.dc]!=None)&(d.names==y[d.dc]))
    out[d.dc[good]]=good
    return out[rows]


def decisions_from_archive(d,b,archive,indices,name,omit):
    rows=b['rows']
    lookup={(d.dc[j],d.names[j]):j for j in b['ids']}
    ref={}
    if omit:
        byid=reference(archive,name)
        ref={i:byid[d.chats[i].uid] for i in rows}
    else:
        for part in ('test','val'):
            byid=reference(archive,part)
            assert len(byid)==len(indices[part])
            ref.update({i:byid[d.chats[i].uid] for i in indices[part]})
    answer=[]
    for i in rows:
        r=ref[i]
        assert int(r['fold'])==(omit[0]+1 if omit else 0)
        assert r['vertical']==d.v[i] and r['chat_id']==d.chats[i].uid
        answer.append([lookup[i,r[k]] if r[k]!=NONE else -1 for k in ('P','Guard','Q','top')])
    return np.asarray(answer,int)


def framing(d,b,results,base,key):
    rows=b['rows']
    ids=b['ids']
    assert np.array_equal(rows,results['rows']) and np.array_equal(ids,results['ids'])
    group=M.Segments(d.dc[ids])
    n=len(rows)
    loc=np.searchsorted(rows,group.ids)
    p=results[key]
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.allclose(group.sum(p)+results[key+'_none'][loc]+results[key+'_missing'][loc],1.)
    best=group.top(p)
    top=np.full(n,-1,int)
    top[loc]=ids[best]
    qtop=np.full(n,-1,int)
    qtop[loc]=ids[group.top(b['features'][:,0])]
    if base.shape[1]>2:
        assert np.array_equal(qtop,base[:,3])
    a=base[:,0]
    guard=base[:,1]
    assert np.all((guard==-1)|(guard==a))
    strength=np.zeros(n)
    strength[loc]=p[best]
    current=np.zeros(n)
    accept=a>=0
    i=np.searchsorted(ids,a[accept])
    assert np.array_equal(ids[i],a[accept]) and np.array_equal(d.dc[ids[i]],rows[accept])
    current[accept]=p[i]
    same=np.zeros(n,bool)
    same[accept]=d.anchor[b['span'][i]]==d.anchor[b['span'][best[np.searchsorted(loc,np.flatnonzero(accept))]]]
    return dict(rows=rows,vertical=d.v[rows],anchor=a,guard=guard,top=top,
                strength=strength,current=current,same=same,qtop=qtop,
                none=results[key+'_none'],missing=results[key+'_missing'])


def subset(table,which):
    return {k:x[which] for k,x in table.items()}


def concat(tables):
    return {k:np.concatenate([t[k] for t in tables]) for k in tables[0]}


def action_masks(frame,cut,drop,margin):
    p=frame['strength']
    prev=frame['anchor']
    peak=frame['top']
    firm=(prev==frame['guard'])&(prev>=0)
    # A P-only response is not supported by Guard. Give it a smaller inertia.
    cautious=~firm
    take=(prev<0)&(peak>=0)&(p>=cut)
    remove=(prev>=0)&(p<drop+.035*cautious)
    change=((prev>=0)&(peak>=0)&(peak!=prev)&~remove&
            (p>=max(.30,cut-.055))&
            (p-frame['current']>=margin*(1.-.25*frame['same']-.20*cautious)))
    return take,remove,change


ACTIONS=('restore','reject','replace')
GRIDS=(np.array([.30,.34,.38,.42,.46,.50,.54]),
       np.array([.08,.12,.16,.20,.24,.28,.32,.36]),
       np.array([.03,.08,.13,.18,.23,.28,.33]))
DEFAULTS=(.40,.22,.13)


def paths(frame,rule,enabled=(True,True,True)):
    masks=action_masks(frame,*rule)
    out=frame['anchor'].copy()
    for index,(active,selection) in enumerate(zip(enabled,masks,strict=True)):
        if active:
            out[selection]=-1 if index==1 else frame['top'][selection]
        yield out.copy()


def counts(y,p):
    return np.array([np.sum((p==y)&(p>=0)),np.sum(p>=0),np.sum(y!=-1)],int)


def metric(stats):
    c,p,t=stats
    return 2*c/max(1,p+t)


def fit_rule(frame,truth,category,fold,model):
    """Small smooth searches on inner predictions. Freeze the policy before testing."""
    previous=frame['anchor']
    baseline=counts(truth,previous)
    f0=metric(baseline)
    blocks=np.unique(frame['block'])
    params=list(DEFAULTS)
    allowed=[]
    reports=[]
    for j,(action,grid) in enumerate(zip(ACTIONS,GRIDS,strict=True)):
        trials=[]
        for g in grid:
            trial=params.copy()
            trial[j]=float(g)
            # Score one disjoint action against P. No access to any outer label.
            new=list(paths(frame,trial,tuple(k==j for k in range(3))))[-1]
            change=new!=previous
            reward=2.*(((new==truth)&(new>=0)).astype(int)-((previous==truth)&(previous>=0)))
            reward-=f0*((new>=0).astype(int)-(previous>=0))
            per=np.array([reward[frame['block']==b].sum() for b in blocks])
            trials.append((metric(counts(truth,new)),change.sum(),per))
        value=np.array([t[0] for t in trials])
        smoothed=np.convolve(np.pad(value,1,mode='edge'),[.25,.5,.25],mode='valid')
        shrink=.025*(grid-DEFAULTS[j])**2
        best=int(np.argmax(smoothed-shrink))
        params[j]=float(grid[best])
        gain,changed,per=trials[best]
        wins=int((per>1e-10).sum())
        losses=int((per< -1e-10).sum())
        good=(gain>f0 and smoothed[best]>f0 and wins>losses and wins>=2
              and per.sum()>.025*changed)
        allowed.append(bool(good))
        reports.append(dict(fold=fold,vertical=category,model=model,action=action,
                        threshold=params[j],inner_P=f0,inner_action=gain,smoothed=smoothed[best],
                        changes=int(changed),wins=wins,losses=losses,blocks=len(blocks),
                        utility=float(per.sum()),enabled=bool(good)))
    # The combination must itself clear the inner check, including all interactions.
    chosen=list(paths(frame,params,allowed))[-1]
    actual=metric(counts(truth,chosen))
    if actual<=f0:
        allowed=[False]*3
    for entry,active in zip(reports,allowed):
        entry.update(enabled=active,inner_selected=max(f0,actual))
    return params,allowed,reports


def apply_policy(d,y,train,held,fold,model):
    records=concat(train)
    tr=records['rows']
    assert len(set(tr))==len(tr)
    assert not np.intersect1d(tr,held['rows']).size
    truth=label_ids(d,y,tr)
    decisions=[held['anchor'].copy() for _ in range(4)]
    details=[]
    for cat in CATS:
        mask=records['vertical']==cat
        policy,allowed,logs=fit_rule(subset(records,mask),truth[mask],cat,fold,model)
        details.extend(logs)
        where=held['vertical']==cat
        use=subset(held,where)
        forecasts=[*paths(use,policy),list(paths(use,policy,allowed))[-1]]
        for a,b in zip(decisions,forecasts,strict=True):a[where]=b
    return decisions,details

# R5. Evaluate decisions only after the held predictions have been frozen.
def literal(d,k):
    return d.names[k] if k>=0 else NONE


def action(old,new):
    if old==new:return 'keep'
    if old==NONE:return 'restore'
    if new==NONE:return 'reject'
    return 'replace'


def make_decisions(d,y,parts,indices,name,archive,blocks,pred,omit):
    assert len(omit)<=1
    current=blocks[omit]
    held=current['rows']
    fold=omit[0]+1 if omit else 0
    anchor=decisions_from_archive(d,current,archive,indices,name,omit)
    tr=training_rows(parts,omit)
    Q.validate_split(d.chats,tr,held,bool(omit))
    masked=O.masked(y,tr)
    logs=[]
    output={}
    for key in ('plain','full'):
        inside=[]
        for child,rows in child_indices(parts,omit):
            b=blocks[child]
            if len(child)==2:
                fixed=b['policy']
            else:
                fixed=decisions_from_archive(d,b,archive,indices,name,child)
            sub=framing(d,b,pred[child],fixed,key)
            keep=np.isin(b['rows'],rows)
            inner=subset(sub,keep)
            assert np.array_equal(inner['rows'],rows)
            inner['block']=np.full(len(rows),next(i for i in child if i not in omit))
            inside.append(inner)
        frame=framing(d,current,pred[omit],anchor,key)
        predictions,stats=apply_policy(d,masked,inside,frame,fold,key)
        logs.extend(stats)
        if key=='plain':
            output['Plain']=predictions[-1]
        else:
            for method,v in zip(('Return','Filter','Switch','R'),predictions,strict=True):
                output[method]=v
    rows=[]
    positions={k:j for j,k in enumerate(current['ids'])}
    for h,i in enumerate(held):
        chat=d.chats[i]
        item=dict(chat_id=chat.uid,vertical=chat.v,fold=fold)
        for j,key in enumerate(('P','Guard','Q','q_leader')):
            item[key]=literal(d,anchor[h,j])
        for key,v in output.items():
            item[key]=literal(d,v[h])
        top=frame['top'][h]
        chosen=output['R'][h]
        item.update(leader=literal(d,top),p_top=frame['strength'][h],
                    p_original=frame['current'][h],p_none=frame['none'][h],
                    p_missing=frame['missing'][h],same_core=int(frame['same'][h]),
                    action=action(item['P'],item['R']),unguarded=action(item['P'],item['Switch']),
                    turn='',begin='',end='')
        if chosen>=0:
            assert d.dc[chosen]==i
            s=current['span'][positions[chosen]]
            t,u,w=d.offsets[s]
            assert not chat.turns[t][0] and chat.turns[t][1][u:w]==item['R']
            item.update(turn=t+1,begin=u,end=w)
        for k in METHODS:
            raw=item[k]
            assert raw and raw==raw.strip()
            assert raw==NONE or any(not role and raw in msg for role,msg in chat.turns)
        rows.append(item)
    return rows,logs


def save_ranking(writer,d,b,p,where):
    sub=np.isin(d.dc[b['ids']],where)
    ids=b['ids'][sub]
    scores=p['full'][sub]
    seg=M.Segments(d.dc[ids])
    spans=b['span'][sub]
    plain=p['plain'][sub]
    prior=b['features'][sub]
    for h,start,n in zip(seg.ids,seg.starts,seg.count,strict=True):
        order=start+np.argsort(-scores[start:start+n],kind='stable')
        chat=d.chats[h]
        for j,k in enumerate(order,1):
            t,u,w=d.offsets[spans[k]]
            assert not chat.turns[t][0] and chat.turns[t][1][u:w]==d.names[ids[k]]
            writer.writerow([chat.uid,chat.v,j,d.names[ids[k]],scores[k],plain[k],
                             *prior[k,:7],t+1,u,w])


def dump_candidates(dest,name,d,blocks,pred,keep):
    with (dest/('candidates_'+name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['chat_id','vertical','rank','literal','r_score','plain_score','q_score',
                         'l_score','m_score','independent','local','offer','form','turn','begin','end'])
        for omit,where in keep:
            save_ranking(writer,d,blocks[omit],pred[omit],where)


def annotate(rows,truth):
    for row,t in zip(rows,truth,strict=True):
        assert isinstance(t,str) and t
        row['target']=t
        for k in ('P','Guard','Q','Switch','Plain','R'):
            row['error_'+k]=Q.classify(t,row[k])
        row['q_missed_leader']=int(row['Q']==NONE and t!=NONE and row['q_leader']==t)
        row['r_missed_leader']=int(row['R']==NONE and t!=NONE and row['leader']==t)


def write_rows(dest,name,rows,example):
    if rows:
        L.save(dest,name,rows)
    else:
        with (dest/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            csv.writer(f).writerow(example.keys())


def report(dest,name,rows,chats):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    stats=L.performance(rows,METHODS)
    services=[r for r in rows if r['vertical']==FOCUS]
    miss=[r for r in services if r['q_missed_leader']]
    changes=[r for r in rows if r['action']!='keep']
    intervals=[]
    for key in ('P','Guard','Q','Plain'):
        pairs=[dict(chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],
                    L=r[key],M=r['R']) for r in rows]
        for r in M.paired(pairs,chats):
            intervals.append(dict(baseline=key,**r))
    transitions=[]
    for category in CATS:
        switch=Counter((r['action'],r['error_P'],r['error_R']) for r in rows if r['vertical']==category)
        for (a,b,c),count in sorted(switch.items()):
            transitions.append(dict(vertical=category,action=a,before=b,after=c,n=count))
    tables=dict(summary=stats,predictions=rows,services=services,changes=changes,
                missed_leaders=miss,errors=[r for r in rows if r['error_R']!='ok'],
                intervals=intervals,transitions=transitions)
    if name!='val':
        tables['folds']=[dict(fold=k,**s) for k in range(1,6)
            for s in L.performance([r for r in rows if r['fold']==k],METHODS)]
    for key,data in tables.items():
        write_rows(dest,key+'_'+name,data,rows[0])
    for v in (FOCUS,'Macro'):
        print(name,v,[(r['model'],round(r['F1'],6)) for r in stats if r['vertical']==v],flush=True)
    print('Q missed leaders',len(miss),Counter((r['error_P'],r['error_R']) for r in miss),flush=True)


def evaluate(d,y,parts,indices,name,archive,blocks,pred,dest,path):
    rows=[]
    logs=[]
    order=[]
    selected=[]
    for k in BLOCKS:
        omit=(k,)
        held=parts[k]
        answers,rules=make_decisions(d,y,parts,indices,name,archive,blocks,pred,omit)
        assert np.array_equal(held,blocks[omit]['rows'])
        annotate(answers,y[held])
        rows.extend(answers)
        order.extend(d.chats[i] for i in held)
        logs.extend(rules)
        selected.append((omit,held))
    L.save(dest,'policy_'+name,logs)
    report(dest,name,rows,order)
    dump_candidates(dest,name,d,blocks,pred,selected)
    if name!='strict':return
    final,rules=make_decisions(d,y,parts,indices,name,archive,blocks,pred,())
    L.save(dest,'policy_final',rules)
    for split in ('test','val'):
        held=indices[split]
        mask=np.isin(blocks[()]['rows'],held)
        assert np.array_equal(blocks[()]['rows'][mask],held)
        records=[r for use,r in zip(mask,final,strict=True) if use]
        chats=[d.chats[i] for i in held]
        assert [r['chat_id'] for r in records]==[c.uid for c in chats]
        dump_candidates(dest,split,d,blocks,pred,[((),held)])
        if split=='test':
            L.save(dest,'predictions_test',records)
            L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['R']) for r in records],chats,dest)
        else:
            gold={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
            annotate(records,[gold[c.uid] for c in chats])
            report(dest,split,records,chats)

def package(dest,repeat=True):
    tables=['answer','predictions_test','candidates_test','policy_final']
    for name in ('strict','val')+(('repeat',) if repeat else ()):
        tables.extend(k+'_'+name for k in ('predictions','summary','transitions','changes',
                  'services','errors','missed_leaders','intervals','candidates'))
        if name!='val':tables.extend(['folds_'+name,'policy_'+name])
    file=dest/'avito_12_results.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for key in tables:
            path=dest/(key+'.csv')
            z.write(path,path.name)
    with zipfile.ZipFile(file.with_suffix('.partial')) as z:
        assert len(z.namelist())==len(tables) and z.testzip() is None
    file.with_suffix('.partial').replace(file)
    return file


def check_cache(path,cache,repeat):
    with zipfile.ZipFile(cache) as z:
        if json.loads(z.read('manifest.json'))!=dict(version=1,raw=Q.data_key(path)):
            raise ValueError('R signals and original input ZIP do not match')
        names=SPLITS[:2 if repeat else 1]
        keys={Q.member(name,omit) for name in names for k in (1,2,3)
              for omit in combinations(BLOCKS,k)}
        keys.add(Q.member('strict',()))
        keys.update('predictions_'+s+'.csv' for s in (*names,'val','test'))
        if not keys.issubset(z.namelist()):
            raise ValueError('The supplied R cache lacks required splits')


def run(path,dest='outputs/experiment_12',repeat=True,cache=None,signals=None,archive=None):
    """Rebuild R from raw data, from Q's pair archives, or from nested numeric blocks."""
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        if cache is None:
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=dest) as tmp:
                d,y,parts,indices,signals,archive,mapping=prepare(path,signals,archive,tmp,repeat)
                cache=make_cache(path,d,parts,indices,signals,archive,Path(tmp),mapping,dest,repeat)
        else:
            check_cache(path,cache,repeat)
            chats,y,parts,indices=Q.dataset(path)
            d=Q.Pool(chats)
        e=Evidence(d)
        with zipfile.ZipFile(cache) as z:
            for name in SPLITS[:2 if repeat else 1]:
                blocks=load_blocks(d,parts[name],indices,name,z)
                pred={}
                for omit in blocks:
                    if len(omit)<=2:
                        pred[omit]=rank_block(e,y,parts[name],blocks,omit)
                        print('R fit',name,omit or 'test + val',flush=True)
                evaluate(d,y,parts[name],indices,name,cache,blocks,pred,dest,path)
        return package(dest,repeat)
