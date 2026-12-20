"""Experiment Q. Joint comparison of buyer offers, their spellings and abstention."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito09 as O
import avito10 as P

NONE=L.NONE
CATS=L.CATS
FOCUS='Services'
SEEDS={'strict':L.SEED,'repeat':M.REPEAT}
METHODS=('M','O','Guard','P','Base','Context','Expanded','Calibrated','Q','Selected')
BLOCKS=tuple(range(5))

def dataset(path):
    chats,y,templates=L.train_data(path)
    parts={k:O.partitions(chats,y,templates,s) for k,s in SEEDS.items()}
    indices={}
    for name in ('test','val'):
        start=len(chats)
        for row in L.read_rows(path,name):
            row.pop('target',None)
            chats.append(L.dialog(row))
        indices[name]=np.arange(start,len(chats))
    # Train/test IDs need not share a namespace. Index all unlabelled features by row.
    targets=np.full(len(chats),None,object)
    targets[:len(y)]=y
    return chats,targets,parts,indices

def unite(parts,keys):
    return np.sort(np.concatenate([parts[k] for k in keys]))

def split_jobs(parts,indices,final=False):
    for n in (2,1):
        for omitted in combinations(BLOCKS,n):
            fit=tuple(i for i in BLOCKS if i not in omitted)
            yield omitted,fit,unite(parts,fit),unite(parts,omitted)
    if final:
        yield (),BLOCKS,unite(parts,BLOCKS),np.concatenate([indices['test'],indices['val']])

def validate_split(chats,tr,va,strict=True):
    assert not np.intersect1d(tr,va).size
    if strict:
        assert {chats[i].template for i in tr}.isdisjoint(chats[i].template for i in va)
    assert np.all(np.diff(tr)>0) and np.all(np.diff(va)>0)

def prior_scores(train,y,valid):
    """Complete first-stage, L and M scores for every original candidate."""
    f=train.e.f
    assert set(train.rows).isdisjoint(valid.rows)
    assert set(np.flatnonzero(y!=None))==set(train.rows)
    present,match,gold=M.targets(train,y)
    l=np.mean(L.heads2(f,y,train.idx,train.probs,f,valid.idx,valid.probs),axis=0)
    boundary=M.fit_boundary(train,valid,match,gold)
    value,gate=M.gate_and_rank(train,valid,present,gold,3,True)
    tree=M.forest_expert(train,valid,present,gold,True)
    m=valid.combine((2*value+tree)/3,boundary)
    scores=np.column_stack([valid.probs,l,m,gate[np.searchsorted(valid.rows,f.groups[valid.idx])]])
    assert np.isfinite(scores).all()
    return scores

def priors(events,y,parts,indices,final=False):
    """A fit is keyed only by the blocks it saw. No val or test labels."""
    f=events.f
    use=unite(parts,BLOCKS)
    cache={}
    def base(keys):
        if keys not in cache:
            tr=unite(parts,keys)
            va=np.setdiff1d(use,tr) if len(keys)<5 else np.concatenate([indices['test'],indices['val']])
            validate_split(f.chats,tr,va,len(keys)<5)
            ids,values=L.base_predict(f,O.masked(y,tr),tr,f,va)
            assert np.array_equal(ids,f.positions(va))
            table=np.full((len(f.names),3),np.nan)
            table[ids]=values
            cache[keys]=table
        return cache[keys]
    for omitted,keys,tr,va in split_jobs(parts,indices,final):
        validate_split(f.chats,tr,va,bool(omitted))
        a,b=f.positions(tr),f.positions(va)
        inside=np.full((len(a),3),np.nan)
        for j in keys:
            train=tuple(i for i in keys if i!=j)
            ix=f.positions(parts[j])
            inside[np.searchsorted(a,ix)]=base(train)[ix]
        outside=base(keys)[b]
        assert np.isfinite(inside).all() and np.isfinite(outside).all()
        values=prior_scores(M.Block(events,tr,a,inside),O.masked(y,tr),
                            M.Block(events,va,b,outside))
        print('L/M',omitted if omitted else 'test+val',len(tr),len(va),flush=True)
        yield omitted,b,values

# Q1. Candidate occurrences retain source offsets. Variants of one core share a group.
rx,hit=O.rx,O.hit
SLANG=rx(r'(?<!\w)(?:полтинник\w*|полтос\w*|сотк[уаие]|сотен|косар\w*|тыща|тыщ[иу]|пят[её]рк[ауи]|десятк[ауи]|единичк[ауи]|лимон\w*|лямон\w*|лям[аы]?|м[ие]л{1,2}ион\w*|полтор[аы]|(?:двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот)(?:п[яи]т?[ьеи]?сят|двадцать|тридцать|сорок|шестьдесят|семьдесят))(?!\w)')
DENOM=rx(r'\s*(?:тыс[яеи]ч[ауие]?|тисяч\w*|тысч|тыч|тсч|ты[щс]ь?|ток|тыр\w*|кк|млн|мл|м[ие]л{1,2}ион\w*|лимон\w*|рэ|р[уy]б\w*|дирхам\w*|доллар\w*|евро|юан\w*|₽|\$|€|у\.?\s?е\.?|[тмркkл])(?:\s*\.?\s*(?:р(?:уб\w*)?|₽))?(?!\w)')
RATE_END=rx(r'\s*(?:[/\\]\s*|\s+(?:за|в|на)\s+)(?:(?:1|од\w+)\s*)?(?:человек\w*|кв\.?\s*м\.?|кг|шт\w*|м[²³23]|куб\w*|час\w*|км|месяц\w*|мес|сут\w*|ночь|мин\w*|день|смен\w*|тонн\w*|метр\w*|единиц\w*|пару|рейс\w*|гост\w*|слайд\w*|ч)(?!\w)')
EXTRAS=rx(r'(?:\s*\+\s*(?:ку|к/у|коммунал\w*|счетчик\w*|услуг\w*)\b|\s+(?:нал(?:ичными)?|с ндс|с ку)\b|\s*(?:\+\-|±))')
THOUSANDS=rx(r'(?:\s*[.,:’\']?\s+[0оo\d]{3}|\s*[.:]\s*\d{3})(?!\d)')
LEFT_SCALE=rx(r'\b(?:тыс\w*|тыщ\w*|мил\w*|лям\w*|рубл\w*)\s*(?:за\s*)?$')
BETWEEN=rx(r'\s*(?:[-–—]|до)\s*')
DIG=rx(r'\d+(?:[.,]\d+)*')
def strip_numbers(s):
    return DIG.sub('0',s.lower().replace('ё','е'))

def anchors(chat):
    _,items,_=M.timeline(chat)
    byturn=defaultdict(list)
    for i,t,spans in items:
        byturn[i].append((t,spans))
    for i,(side,text) in enumerate(chat.turns):
        if side:continue
        s=L.MASK.sub(lambda m:' '*len(m[0]),text)
        group=byturn[i]
        for match in SLANG.finditer(s):
            a,b=match.span()
            if not any(t['a']<b and a<t['end'] for t,_ in group):
                group.append((dict(a=a,end=b,ends=[b],value=0.,word=True,upper=False,lower=False),[]))
        prev=None
        for t,spans in sorted(group,key=lambda x:x[0]['a']):
            a,b=t['a'],t['end']
            old={(u,w) for _,_,u,w in spans}
            variants=set(old)
            variants.add((a,b))
            stem=min(t['ends'])
            begins={a}
            m=LEFT_SCALE.search(s[max(0,a-24):a])
            if m:begins.add(max(0,a-24)+m.start())
            if prev is not None and BETWEEN.fullmatch(s[prev['end']:a]):
                begins.add(prev['a'])
            ends=set(t['ends'])
            for pat in (DENOM,THOUSANDS):
                m=pat.match(s,stem)
                if m:ends.add(m.end())
            for end in tuple(ends):
                for pat in (RATE_END,EXTRAS,DENOM):
                    m=pat.match(s,end)
                    if m:ends.add(m.end())
                if s[end:end+1]=='.':ends.add(end+1)
            for u in begins:
                for w in ends:
                    name=text[u:w]
                    if (name and name==name.strip() and len(name)<=50 and
                        not L.MASK.search(name) and '\n' not in name and not re.search(r'[\r\t]',name)):
                        variants.add((u,w))
            prev=t
            valid=[(u,w,(u,w) in old) for u,w in sorted(variants)
                   if text[u:w] and text[u:w]==text[u:w].strip()]
            if valid:yield i,t,valid

def boundary(chat,i,t,u,w,legacy):
    s=chat.turns[i][1]
    raw=s[u:w]
    left=s[max(0,u-9):u]
    right=s[w:w+12]
    norm=strip_numbers(raw)
    a,b=t['a'],t['end']
    before=strip_numbers(left)
    after=strip_numbers(right)
    # Hash character n-grams at both edges, independently of the monetary value.
    surface=before+'<'+norm+'>'+after
    flags=[legacy,a==u,b==w,u<a,w>b,w<b,raw.endswith('.'),len(raw)/16,
           raw[-1].isdigit(),raw[0].isdigit(),raw[0].isalpha(),raw[-1].isalpha(),
           len(DIG.findall(raw))>1,hit(P.CASH,raw),hit(RATE_END,raw),
           hit(EXTRAS,raw),bool(BETWEEN.search(raw)),bool(re.match(r'\s*[а-я]',after)),
           right.startswith('.'),hit(L.PERIOD,raw),hit(DENOM,raw),
           hit(L.MEASURE,right),w==len(s),t['upper'],t['lower'],t['word'],
           ' ' in raw,',' in raw,'₽' in raw]
    return flags,surface

# Q2. Local roles, objects of purchase, scopes and units of account.
UNITS={
 'area':r'кв\.?\s*м|м[²2]|квадрат\w*','time':r'час\w*|минут\w*|смен\w*',
 'period':r'сут\w*|месяц\w*|мес|ночь|день|недел\w*',
 'person':r'чел\w*|гост\w*|пассажир\w*','piece':r'штук\w*|шт|единиц\w*|слайд\w*|точк\w*|позици\w*',
 'distance':r'км|километр\w*|рейс\w*|поездк\w*','mass':r'кг|килограмм\w*|тонн\w*|куб\w*|метр\w*'}
PER={k:rx(r'(?:/|\bза\s+|\bна\s+|\bв\s+|\bпо\s+)\s*(?:(?:1|од\w+)\s*)?(?:'+pat+r')\b') for k,pat in UNITS.items()}
OBJECTS={
 'vehicle':r'авто\w*|машин\w*|кузов\w*|двигател\w*|колес\w*|пробег\w*|дтп|выкуп\w*',
 'device':r'ноут\w*|комп\w*|сборк\w*|карт\w*|пк|телефон\w*|айфон\w*|iphone|акб|памят\w*|rtx|gb|гб',
 'travel':r'рейс\w*|маршрут\w*|трансфер\w*|пассажир\w*|везти|поездк\w*|перевоз\w*|достав\w*|перевез\w*',
 'work':r'монтаж\w*|установ\w*|работ\w*|мастер\w*|ремонт\w*|замен\w*|уборк\w*|поклей\w*|строит\w*',
 'supplies':r'материал\w*|запчаст\w*|детал\w*|расходник\w*|комплектующ\w*',
 'home':r'аренд\w*|сня\w*|сним\w*|квартир\w*|жил\w*|дом\w*|помещени\w*|участ\w*',
 'order':r'заказ\w*|услуг\w*|мероприяти\w*|праздник\w*|торт\w*|гост\w*|свадьб\w*'}
TOPIC={k:rx(r'\b(?:'+pat+r')\b') for k,pat in OBJECTS.items()}
TOTAL=rx(r'итог\w*|суммар\w*|за все\b|полностью|вместе с|весь|за всю|включая|целиком|под ключ|с учетом|со всем|в общем')
PAST=rx(r'платил\w*|купил\w*|брали|отдал[аи]?\b|уложил\w*|обошл\w*|продал\w*|в итоге|в прошлом|в прошлый|тогда стоил\w*|год назад|вчера|раньше')
QUOTED=rx(r'друг\w* (?:мастер|компан|город|мест)|у них|у других|там\b|там за|на рынке|конкурент\w*|наш[её]л\w*|нашл\w*|предлагал\w*|предложил\w*|предлагают|озвучил\w*|в другом|у коллег')
ALLOC=rx(r'потрачу|на осталь\w*|из них|из этого|отдельно|без (?:учета|материал)|дополнительно|часть|входит|за вычетом|останет\w*|останутся')
FINAL=rx(r'окончательн\w*|последн\w*|край\w*|максим\w*|миним\w*|потолок|выше не|больше не|ниже не|хотя бы|все что есть')
RETRACT=rx(r'ошиб\w*|перепут\w*|в смысле|точнее|неверн\w*|не так|имел\w* в виду|опечат\w*|передумал\w*|поправк\w*')
COND=rx(r'\b(?:если|при условии|когда|при покупке|за наличные|сегодня|сейчас|тогда|сразу|с доставкой|приеду)\b')
CLOCK=rx(r'(?:\b(?:к|в|после|около|ранее|позже)\s*@\s*(?:час\w*|утра|вечера|дня|утром|завтра)|(?:врем|встрет|подъед|приед|буду|осмотр|запис|назнач|завтра|вчера).{0,25}(?:\bк|\bв|\bпосле)\s*@)')
SIZE=rx(r'(?:\d\s*(?:[xх×*]|на)\s*@|@\s*(?:[xх×*]|на)\s*\d|размер\w*|длина|ширина|высота|габарит\w*|тираж\w*|диаметр\w*|возраст\w*)')
MODEL=rx(r'\b(?:rtx|gtx|radeon|процессор\w*|iphone|айфон\w*|модель\w*|видеокарт\w*|samsung|памят\w*|ваз|гб|gb)\b')
Q_SPEC=rx(r'сколько.{0,16}(?:двер|час|штук|метр|лет|гост|чел|дн|ок[но]|колес|раз|месяц)|размер|во сколько (?!оцен)|габарит|когда|по времени|срок|по количеству|на какую дату|объем|площадь|метраж|модель|возраст|пробег|память|какой год')
PAYER=rx(r'\b(?:даю|дам|заплачу|плачу|оплачу|куплю|заберу|беру|бюджет\w*|рассчитыва\w*|потяну|закажу|заплатить)\b')
PAYEE=rx(r'\b(?:отдам|продам|продаю|сдам|за сколько заберете|хочу за|прошу|возьму за|берем за|на руки|дадите|принимаете)\b')
PRICE_REPLY=rx(r'\b(?:дорого(?:вато)?|дорогая|дешево|маловато|мало|дешевле|за столько|с таким бюджетом|за эту сумму|торг\w*|скидк\w*|смешн\w* цен\w*|невыгодно|за такие деньги)\b')

def find_kind(patterns,text):
    matches=[(m.start(),k) for k,pat in patterns.items() if (m:=pat.search(text))]
    return min(matches)[1] if matches else ''

def node(thread,i,t):
    s=thread.msg[i]
    a,b=t['a'],t['end']
    raw=thread.chat.turns[i][1][a:b]
    strength,blocks,role,q,detail,_,w,u=thread.at(i,a,b,raw)
    left,right=s[:a][-115:],s[b:][:115]
    l=DIG.split(left)[-1][-48:]
    r=DIG.split(right)[0][:48]
    clause=l+' @ '+r
    near=left[-40:]+' @ '+right[:40]
    own=hit(PAYER,clause)
    sell=hit(PAYEE,clause)
    unit=find_kind(PER,clause)
    obj=find_kind(TOPIC,clause) or find_kind(TOPIC,near)
    active=role in ('own','answer','agreement')
    past=hit(PAST,clause)
    other=hit(QUOTED,clause)
    total=hit(TOTAL,clause)
    fee=hit(O.FEE,clause)
    budget=hit(P.WALLET,clause)
    time=hit(CLOCK,near)
    spec=hit(SIZE,near) or hit(P.PHYSICAL,near)
    model=hit(MODEL,clause)
    direct=hit(P.BARGAIN,clause) or hit(P.REQUEST,clause)
    source='quote' if other else 'history' if past else role
    payer='receives' if sell and not own else 'pays' if own and not sell else 'undetermined'
    context=[own,sell,own and sell,active,past,other,total,fee,budget,time,spec,model,direct,
             bool(unit),bool(obj),hit(ALLOC,near),hit(FINAL,near),hit(RETRACT,near),hit(COND,near),
             hit(P.LISTING,clause),hit(O.OBJECTION,clause),hit(P.DECLARED,clause),
             active and not (time or spec or model or other or fee),
             active and past,own and other,budget and total,thread.sale and sell,
             thread.sale and own,active and direct,model and not direct,
             t['upper'],t['lower'],t['word'],strength/8]
    context.extend(obj==k for k in TOPIC)
    context.extend(unit==k for k in PER)
    basic=np.r_[blocks[0],i/max(1,len(thread.msg)-1),len(raw)/12,
                np.log1p(t['value'])/13,not t['value'],t['upper'],t['lower']]
    lex=strip_numbers(left[-58:])+' <#> '+strip_numbers(right[:58])
    return dict(i=i,a=a,b=b,v=t['value'],role=role,source=source,unit=unit,obj=obj,
        payer=payer,q=q,d=detail,w=w,u=u,active=active,total=total,fee=fee,
        own=own,sell=sell,spec=spec or time or model,past=past or other,
        basic=basic,context=np.r_[context,blocks[1],blocks[3]],qa=blocks[2],
        lexical=lex,clause=clause,short=len((left+right).strip(' ?,.-!'))<8)

# Q3. Edges link competing questions, follow-up reactions and comparable offers.
def edges(thread,nodes,k):
    n=nodes[k]
    i=n['i']
    earlier,later,price,other=thread.links(i)
    q,d=n['q'],n['d']
    reply=later[0] if later else -1
    def text(j):return thread.msg[j].strip() if j>=0 else ''
    p=text(q)[-240:]
    alt=text(d)[-180:]
    response=text(reply)[:190]
    linked=q>=0 and n['w']>n['u'] and not hit(Q_SPEC,p)
    physical=hit(Q_SPEC,alt) or hit(Q_SPEC,p)
    reaction=hit(PRICE_REPLY,response)
    ack=hit(P.YES_NO,response)
    same,lower,higher,has=P.relation(n['v'],[v for j in later for v in thread.values[j]])
    obj=bool(n['obj'] and hit(TOPIC[n['obj']],p))
    direction=hit(O.BUY,p)
    questions=[linked,q<0 and d<0,q>=0 and d>=0,q==d and q>=0,physical,
               hit(P.IMPLIED,p),hit(P.MONEY_Q,p),hit(O.DETAIL,p),obj,direction,
               reaction,ack,same,lower,higher,has,n['w']*reaction,n['w']*n['short'],
               linked and reaction,linked and ack,linked and not n['spec'],
               linked and n['active'],linked and n['spec'],physical and n['short'],
               physical and n['spec'],n['w']-n['u'],min(price[2],4)/4,
               min(price[3],4)/4,reply>=0 and reply-i==1,hit(O.OBJECTION,response)]
    relations=[]
    for j,m in enumerate(nodes):
        if j==k:continue
        value,peer=n['v'],m['v']
        ratio=peer/value if value and peer else 0.
        scale=ratio/1000 if ratio>100 else ratio*1000 if 0<ratio<.01 else ratio
        same_unit=n['unit']==m['unit']
        same_obj=not n['obj'] or not m['obj'] or n['obj']==m['obj']
        similar=same_unit and same_obj and not m['spec'] and not m['fee']
        later=j>k
        comparable=similar and m['active'] and not m['past'] and .15<scale<7
        relations.append([later,not later,i==m['i'],abs(j-k)==1,
             same_unit,same_obj,similar,comparable,ratio!=scale,scale==1,
             n['q']==m['q']!=-1,n['role']==m['role'],n['source']==m['source'],
             n['active'] and m['past'],n['own'] and m['sell'],n['sell'] and m['own'],
             n['total'] and not m['total'],not n['total'] and m['total'],
             n['unit']!='' and m['unit']=='',not n['fee'] and m['fee'],
             comparable and scale>1,comparable and scale<1,
             comparable and later and scale>1,comparable and later and scale<1,
             comparable and not later and scale>1,comparable and not later and scale<1,
             m['spec'] and not n['spec'],m['past'] and not n['past'] and later,
             n['active'] and later and m['active'],same_obj and not same_unit and ratio>5])
    rel=np.max(relations,axis=0) if relations else np.zeros(30)
    graph=np.r_[questions,rel,n['qa'],np.log1p(len(nodes)),k/max(1,len(nodes)-1)]
    lex=' '.join(O.stems('ask_',p[-85:])+O.stems('other_',alt[-55:])+
                 O.stems('reply_',response[:85])+O.stems('near_',n['clause']))
    trace=(n['role'],n['source'],n['payer'],n['obj'],n['unit'],q+1,d+1,reply+1,
           round(n['w'],4),round(n['u'],4),int(linked))
    return graph,lex,trace

TRACE=('role','source','buyer_flow','object','unit','question','other_question',
       'reply','price_strength','other_strength','linked')
class Pool:
    """Flat arrays index chats -> offers -> possible boundaries -> literal IDs."""
    def __init__(self,chats):
        self.chats=chats
        self.v=np.asarray([c.v for c in chats],object)
        self.cat=np.asarray([[c.v==v for v in CATS] for c in chats],np.float32)
        self.trace=[]
        core=[];context=[];graph=[];words=[];chars=[];ac=[];doc=[]
        offsets=[];legacy=[];forms=[];surfaces=[];anchor=[];literal=[];names=[];dc=[]
        for j,c in enumerate(chats):
            values=list(anchors(c))
            doc.append([np.log1p(len(c.turns))/3,np.log1p(sum(len(t) for _,t in c.turns))/6,
                        np.log1p(len(values))/3,not values])
            if not values:continue
            th=P.Thread(c)
            group=[node(th,i,t) for i,t,_ in values]
            labels={}
            for k,((i,t,variants),n) in enumerate(zip(values,group,strict=True)):
                g,lex,trace=edges(th,group,k)
                self.trace.append(trace)
                core.append(n['basic'])
                context.append(n['context'])
                graph.append(g)
                chars.append(n['lexical'])
                words.append(lex)
                index=len(ac)
                ac.append(j)
                for u,w,old in variants:
                    raw=c.turns[i][1][u:w]
                    if raw not in labels:
                        labels[raw]=len(names)
                        names.append(raw);dc.append(j)
                    x,s=boundary(c,i,t,u,w,old)
                    anchor.append(index);literal.append(labels[raw])
                    offsets.append((i,u,w));legacy.append(old)
                    forms.append(x);surfaces.append(s)
        self.doc=np.column_stack([self.cat,doc]).astype(np.float32)
        self.ac=np.asarray(ac,int)
        self.anchor=np.asarray(anchor,int)
        self.sc=self.ac[self.anchor]
        self.literal=np.asarray(literal,int)
        self.names=np.asarray(names,object)
        self.dc=np.asarray(dc,int)
        self.offsets=np.asarray(offsets,int)
        self.legacy=np.asarray(legacy,bool)
        self.old_event=np.logical_or.reduceat(self.legacy,M.Segments(self.anchor).starts)
        self.old_name=np.bincount(self.literal,weights=self.legacy)>0
        self.basic=np.column_stack([core,self.cat[self.ac]]).astype(np.float32)
        self.context=np.asarray(context,np.float32)
        self.graph=np.asarray(graph,np.float32)
        self.form=np.column_stack([forms,self.cat[self.sc]]).astype(np.float32)
        self.words=L.hashed(words,'words')
        self.chars=L.hashed(chars,'chars')
        self.surfaces=L.hashed(surfaces,'chars')
        assert np.array_equal(self.dc[self.literal],self.sc)
        print('Q chats, offers, variants, literals',len(chats),len(self.ac),
              len(self.sc),len(self.names),flush=True)

    def align(self,f):
        lookup={(j,t):i for i,(j,t) in enumerate(zip(self.dc,self.names))}
        mapped=np.array([lookup[j,t] for j,t in zip(f.groups,f.names)])
        assert np.array_equal(np.sort(mapped),np.flatnonzero(self.old_name))
        return mapped

    def subset(self,rows):
        mask=np.zeros(len(self.chats),bool);mask[rows]=True
        return np.flatnonzero(mask[self.ac]),np.flatnonzero(mask[self.sc])

# Q4. Independent text, tree, within-dialogue choice, coverage and boundary models.
def probability(z):
    return expit(np.clip(z,-30.,30.))

def odds(x):
    return logit(np.clip(x,.002,.998))

def fit_binary(x,y,z,c,weight=None):
    if not len(y) or np.unique(y).size<2:
        return np.full(z.shape[0],(np.sum(y)+1)/(len(y)+2))
    model=LogisticRegression(C=c,solver='liblinear',tol=.0004,max_iter=160,random_state=L.SEED)
    return model.fit(x,y,sample_weight=weight).predict_proba(z)[:,1]

def latent(x,g,gold,z,penalty=10.,offset=None,test_offset=None):
    """Conditional log likelihood of the set of all matching occurrences."""
    seg=M.Segments(g)
    assert seg.maximum(gold).all()
    x=sp.csr_matrix(x,dtype=np.float64)
    offset=np.zeros(len(g)) if offset is None else offset
    def objective(w):
        value=x@w+offset
        all_p,logz=seg.probabilities(value)
        hit_p,hit_logz=seg.probabilities(np.where(gold,value,-np.inf))
        return ((logz-hit_logz).sum()+.5*penalty*(w@w),
                x.T@(all_p-hit_p)+penalty*w)
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=105,maxcor=7,ftol=1e-7))
    if not opt.success and opt.status!=1:raise RuntimeError(opt.message)
    return z@opt.x+(0 if test_offset is None else test_offset)

class Frame:
    def __init__(self,d,rows):
        self.rows=rows
        self.a,self.s=d.subset(rows)
        self.group=M.Segments(d.ac[self.a])
        self.form=M.Segments(d.anchor[self.s])
        assert np.array_equal(self.form.ids,self.a)
        self.docs=np.searchsorted(rows,self.group.ids)
        self.ix=self.docs[self.group.group]
        cat=d.cat[d.ac[self.a]]
        self.basic=d.basic[self.a]
        self.ctx=d.context[self.a]
        self.graph=d.graph[self.a]
        # Pool features of all offers. Empty dialogues keep their own document features.
        profile=np.column_stack([self.basic,self.ctx[:,:34],self.graph[:,:30]])
        self.rank=np.column_stack([profile,.7*self.graph[:,30:60],.6*self.ctx[:,34:]])
        self.design=np.column_stack([self.basic,self.ctx,self.graph,
             .55*profile[:,:60]*cat[:,3:4]])
        doc=np.zeros((len(rows),profile.shape[1]*2+1),np.float32)
        doc[self.docs]=np.column_stack([self.group.maximum(profile),
            self.group.sum(profile)/self.group.count[:,None],np.log1p(self.group.count)])
        self.doc=np.column_stack([d.doc[rows],doc])
        # Repetition in a chat is not independent evidence.
        sig=d.literal[self.s[self.form.top(d.form[self.s,2]+d.form[self.s,1])]]
        self.bias=-np.log(np.bincount(sig)[sig])

def pair_scores(a,b,gold,has):
    # Symmetric pairwise comparisons; unit total weight per competing dialogue.
    g=a.group
    left=[];right=[];weights=[]
    for start,count in zip(g.starts[has],g.count[has]):
        pos=np.arange(start,start+count)
        yes=pos[gold[pos]];no=pos[~gold[pos]]
        if len(no)==0:continue
        for j in yes:
            left.extend([j]*len(no));right.extend(no)
            weights.extend([1/(len(yes)*len(no))]*len(no))
    if not left:return np.zeros(len(b.a))
    delta=a.rank[left]-a.rank[right]
    Pair=LogisticRegression(C=.06,fit_intercept=False,solver='liblinear',max_iter=110,random_state=L.SEED)
    Pair.fit(sp.csr_matrix(np.vstack([delta,-delta])),
             np.repeat([1,0],len(delta)),sample_weight=np.tile(weights,2))
    return Pair.decision_function(b.rank)

def spelling(d,a,b,match):
    g=a.form
    keep=(g.maximum(match)&(g.count>1))[g.group]
    if not keep.any():return np.zeros(len(b.s))
    tr=a.s[keep];va=b.s
    x,z=L.tfidf(d.surfaces[tr],d.surfaces[va])
    def matrix(ids,text):
        f=d.form[ids]
        cross=(f[:,:16,None]*d.cat[d.sc[ids],None,:]).reshape(len(ids),-1)
        return sp.hstack([sp.csr_matrix(np.column_stack([f,.45*cross])),text*2.1],format='csr')
    return latent(matrix(tr,x),d.anchor[tr],match[keep],matrix(va,z),4.)

def learn(d,y,tr,va):
    """Only the labels of tr exist here. Outputs are aligned to ascending row IDs."""
    assert np.array_equal(np.flatnonzero(y!=None),tr)
    assert not np.intersect1d(tr,va).size
    a=Frame(d,tr);b=Frame(d,va)
    match=d.names[d.literal[a.s]]==y[d.sc[a.s]]
    gold=a.form.maximum(match)
    has=a.group.maximum(gold)
    present=y[tr]!=NONE
    covered=np.zeros(len(tr),bool);covered[a.docs]=has
    assert not (covered&~present).any()
    # P(price exists) includes true offers where the generator finds no gold span.
    gate=fit_binary(a.doc,present,b.doc,.075)
    # P(list contains gold | price exists). Missing coverage never trains a false NONE.
    cover=fit_binary(a.doc[present],covered[present],b.doc,.05)
    cover[np.flatnonzero(~np.isin(va,b.group.ids))]=0.
    eligible=(covered|~present)[a.ix]
    x,z=L.tfidf(d.words[a.a[eligible]],d.words[b.a])
    xc,zc=L.tfidf(d.chars[a.a[eligible]],d.chars[b.a])
    def matrix(context,words,chars):
        return sp.hstack([sp.csr_matrix(.66*context),words*3.1,chars*3.6],format='csr')
    # The occurrence classifier predicts a winning mention, not willingness in isolation.
    weight=np.exp(.55*a.bias[eligible])
    point=fit_binary(matrix(a.design[eligible],x,xc),gold[eligible],
                     matrix(b.design,z,zc),.24,weight)
    tree=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=10,min_samples_leaf=26,
             l2_regularization=4.,learning_rate=.082,early_stopping=False,random_state=L.SEED)
    tree.fit(a.design[eligible],gold[eligible],sample_weight=weight)
    boost=tree.predict_proba(b.design)[:,1]
    keep=(has & (a.group.count>1) & a.group.maximum(~gold))[a.group.group]
    within=latent(a.design[keep],d.ac[a.a[keep]],gold[keep],b.design,9.,
                  a.bias[keep],b.bias)
    pair=pair_scores(a,b,gold,has)
    # All forms under one mention share its probability mass.
    local=.54*point+.46*boost
    rank=.44*within+.25*(pair+b.bias)+.31*(odds(local)+b.bias)
    form=spelling(d,a,b,match)
    offer=np.column_stack([point,boost,within,pair,rank])
    return dict(a=b.a,s=b.s,offer=offer,form=form,doc=np.column_stack([gate,cover]))

def masked_prob(values,group,keep):
    peak=group.maximum(np.where(keep,values,-np.inf))
    mass=np.where(keep,np.exp(values-np.where(np.isfinite(peak),peak,0.)[group.group]),0.)
    return mass/np.maximum(group.sum(mass)[group.group],1e-20)

def assemble(d,rows,signals,old_ids,prior):
    """Mix L/M and independent predictions only after all base fits have finished."""
    a,s,offer,form,doc=(signals[k] for k in ('a','s','offer','form','doc'))
    assert np.array_equal(np.unique(d.ac[a]),np.intersect1d(np.unique(d.ac),rows))
    sub=np.isin(d.dc,rows)
    ids=np.flatnonzero(sub)
    assert np.array_equal(np.sort(old_ids),np.flatnonzero(sub&d.old_name))
    ix=np.searchsorted(ids,d.literal[s])
    byevent=M.Segments(d.ac[a])
    bound=M.Segments(d.anchor[s])
    strings=M.Segments(d.dc[ids])
    loc=np.searchsorted(rows,strings.ids)
    first=np.zeros((len(ids),6))
    first[np.searchsorted(ids,old_ids)]=prior
    l,m=first[:,3],first[:,4]
    old=.25*l+.75*m
    local=.54*offer[:,0]+.46*offer[:,1]
    def joint(extended):
        weights=masked_prob(offer[:,4],byevent,
                      np.ones(len(a),bool) if extended else d.old_event[a])
        shape=masked_prob(form,bound,np.ones(len(s),bool) if extended else d.legacy[s])
        # Blend the factorized document estimate with the strongest local mention.
        confidence=doc[loc,1]*(.47*doc[loc,0]+.53*byevent.maximum(local))
        mass=weights*confidence[byevent.group]
        contribution=mass[bound.group]*shape
        q=np.bincount(ix,weights=contribution,minlength=len(ids))
        assert np.allclose(strings.sum(q),confidence*(byevent.maximum(weights)>0))
        return q,contribution,weights,shape
    original=joint(False)[0]
    expanded,contrib,weights,shape=joint(True)
    context=.64*old+.36*original
    # Redistribute some old mass within a core when a new spelling competes.
    count=np.maximum(1,np.bincount(ix,weights=d.legacy[s],minlength=len(ids)))
    inherited=bound.sum(old[ix]*d.legacy[s]/count[ix])
    shifted=np.bincount(ix,weights=inherited[bound.group]*shape,minlength=len(ids))
    # If an anchor is entirely new, neither L nor M assigned it a probability.
    # Allocate that fraction to Q and discount the legacy scores accordingly.
    unseen=np.bincount(ix,weights=contrib*~d.old_event[a[bound.group]],minlength=len(ids))
    reserve=np.clip(strings.sum(unseen),0.,1.)[strings.group]
    mix=(.48*old+.16*shifted)*(1-reserve)+.36*expanded+.64*unseen
    leader=strings.top(mix)
    rival=mix.copy();rival[leader]=0.
    runner=strings.maximum(rival)
    best_per=np.full(len(ids),-np.inf)
    np.maximum.at(best_per,ix,contrib)
    chosen=np.full(len(ids),len(s),int)
    np.minimum.at(chosen,ix,np.where(contrib==best_per[ix],np.arange(len(s)),len(s)))
    assert (chosen<len(s)).all()
    act=bound.group[chosen]
    outputs={}
    for name,score in [('Base',old),('Context',context),('Expanded',mix)]:
        top=strings.top(score)
        p=np.zeros(len(rows));raw=np.full(len(rows),NONE,object)
        p[loc]=score[top]
        raw[loc]=d.names[ids[top]]
        raw[p<=0]=NONE
        outputs[name]=(raw,p)
    lead=leader
    core=act[lead]
    evidence=np.column_stack([mix[lead],runner,old[lead],expanded[lead],shifted[lead],
          first[lead],strings.maximum(first),strings.maximum(expanded),doc[loc],
          local[core],weights[core],shape[chosen[lead]],np.log1p(strings.count),
          .55*d.basic[a[core]],.5*d.context[a[core],:34],.5*d.graph[a[core],:30]])
    x=np.zeros((len(rows),evidence.shape[1]),np.float32);x[loc]=evidence
    features=np.column_stack([d.cat[rows],x,odds(outputs['Expanded'][1])[:,None]*d.cat[rows]*.27])
    return dict(rows=rows,outputs=outputs,features=features,doc=doc,
        ids=ids,score=mix,ls=l,ms=m,q=expanded,old=old,context=context,anchor=a[act],
        span=s[chosen],shape=shape[chosen],rank=weights[act],point=local[act],lead=lead,
        raw_span=s,contrib=contrib,form_prob=shape,offer_prob=weights[bound.group])

# Q5. Calibrate exact matches, select cutoffs on inner rows and check stability.
GRID=np.round(np.arange(.24,.581,.02),2)

def score(pred,t):
    return 2*np.sum((pred==t)&(t!=NONE))/max(1,np.sum(pred!=NONE)+np.sum(t!=NONE))

def threshold(prob,winning,t,cat):
    # Smoothed local mean and weak shrinkage towards half a plausible F1.
    # All examples count in T, including those with zero candidates.
    prior=.40 if cat==FOCUS else .45
    curve=np.array([score(np.where(prob>=cut,winning,NONE),t) for cut in GRID])
    smooth=np.convolve(np.pad(curve,2,mode='edge'),[1,2,3,2,1],mode='valid')/9
    index=int(np.argmax(smooth-.22*(GRID-prior)**2))
    return float(GRID[index]),float(curve[index]),float(smooth[index])

def winner(result):
    return result['outputs']['Expanded']

def calibration(x,p,t,z,q):
    # Regularized residual on the original log odds. Impossible strings cannot emit.
    use=p>0
    result=np.zeros(len(q))
    if np.any(q>0):
        w=O.corrected_logit(sp.csr_matrix(x[use],dtype=np.float64),
                sp.csr_matrix(z[q>0],dtype=np.float64),t[use].astype(float),
                odds(p[use]),odds(q[q>0]),np.ones(use.sum()),28.)
        result[q>0]=w
    return result

def m_leader(d,result):
    rows=result['rows'];ids=result['ids']
    seg=M.Segments(d.dc[ids])
    loc=np.searchsorted(rows,seg.ids)
    m=result['ms']
    best=seg.top(m)
    p=np.zeros(len(rows));raw=np.full(len(rows),NONE,object)
    p[loc]=m[best];raw[loc]=d.names[ids[best]]
    raw[p<=0]=NONE
    return raw,p

def features_for_policy(d,r,block):
    raw,p=winner(r)
    m,mp=m_leader(d,r)
    return dict(rows=r['rows'],raw=raw,p=p,x=r['features'],mr=m,mp=mp,
                block=np.full(len(raw),block))

def policy(d,y,train,held):
    z={k:np.concatenate([g[k] for g in train]) for k in train[0]}
    rows=z['rows']
    assert len(np.unique(rows))==len(rows) and np.array_equal(np.sort(rows),np.flatnonzero(y!=None))
    assert not np.intersect1d(rows,held['rows']).size
    t=y[rows]
    valid=(z['raw']==t)&(t!=NONE)
    inner=np.full(len(t),np.nan)
    for j in np.unique(z['block']):
        ix=z['block']==j
        inner[ix]=calibration(z['x'][~ix],z['p'][~ix],valid[~ix],z['x'][ix],z['p'][ix])
    assert np.isfinite(inner).all()
    raw,p=winner(held)
    final=calibration(z['x'],z['p'],valid,held['features'],p)
    rules={}
    for cat in CATS:
        use=d.v[rows]==cat
        cut,quality,smooth=threshold(inner[use],z['raw'][use],t[use],cat)
        old_cut,baseline,_=threshold(z['mp'][use],z['mr'][use],t[use],cat)
        victories=0
        for j in np.unique(z['block']):
            ix=use&(z['block']==j)
            q=score(np.where(inner[ix]>=cut,z['raw'][ix],NONE),t[ix])
            m=score(np.where(z['mp'][ix]>=old_cut,z['mr'][ix],NONE),t[ix])
            victories+=int(q>m)
        # Services is the preregistered experiment. For the three controls P=M.
        use_q=cat==FOCUS or (quality>=baseline+.001 and 2*victories>len(train))
        rules[cat]=dict(vertical=cat,cut=cut,inner_f1=quality,smoothed=smooth,
            m_cut=old_cut,m_inner=baseline,won=victories,blocks=len(train),use_q=bool(use_q))
    return final,rules

def external_archive(path,split):
    """The comparator is never a training feature, even when OOF."""
    with zipfile.ZipFile(path) as z,io.TextIOWrapper(
         z.open('predictions_'+split+'.csv'),encoding='utf-8-sig',newline='') as f:
        records={}
        for line in csv.DictReader(f):
            row={k:line[k] for k in ('chat_id','vertical','fold','M','O','Guard','P')}
            assert row['chat_id'] not in records
            records[row['chat_id']]=row
    return records

def check_archive(d,rows,ref,fold):
    assert len(rows)==len(ref) and len({d.chats[i].uid for i in rows})==len(rows)
    for i in rows:
        c=d.chats[i]
        assert c.uid in ref and ref[c.uid]['vertical']==c.v
        expected=fold[i] if fold is not None else 0
        if int(ref[c.uid]['fold'])!=expected:
            raise ValueError('Comparator folds differ. Rebuild P with this version of scikit-learn.')

def decisions(d,result,cal,rules,ref,fold):
    rows=result['rows']
    answers=[]
    raw,prob=winner(result)
    ids=result['ids'];seg=M.Segments(d.dc[ids])
    pos={r:i for i,r in enumerate(seg.ids)}
    order=[]
    old_raw,_=m_leader(d,result)
    for j,i in enumerate(rows):
        c=d.chats[i]
        baseline=ref[c.uid]
        assert baseline['vertical']==c.v and int(baseline['fold'])==fold
        rule=rules[c.v]
        r=dict(chat_id=c.uid,vertical=c.v,fold=fold)
        for name in ('M','O','Guard','P'):r[name]=baseline[name]
        for name,(names,scores) in result['outputs'].items():
            r[name]=names[j] if scores[j]>=.40 else NONE
        r['Calibrated']=raw[j] if cal[j]>=.40 else NONE
        r['Q']=raw[j] if cal[j]>=rule['cut'] else NONE
        r['Selected']=r['Q'] if rule['use_q'] else r['P']
        r.update(use_q=rule['use_q'],cut=rule['cut'],top=raw[j],prob=prob[j],calibrated=cal[j],
            exists=result['doc'][j,0],covered=result['doc'][j,1],m_leader=old_raw[j],
            second=NONE,old_count=0,count=0,turn='',begin='',end='',**dict.fromkeys(TRACE,''))
        cand=[]
        if i in pos:
            z=pos[i];start=seg.starts[z];n=seg.count[z]
            ix=start+np.argsort(-result['score'][start:start+n],kind='stable')
            assert ix[0]==result['lead'][z] and raw[j]==d.names[ids[ix[0]]]
            cand=list(d.names[ids[ix]])
            r.update(second=cand[1] if n>1 else NONE,count=n,old_count=int(d.old_name[ids[ix]].sum()))
            a=result['anchor'][ix[0]]
            s=result['span'][ix[0]]
            turn,u,w=d.offsets[s]
            r.update(turn=turn+1,begin=u,end=w,**dict(zip(TRACE,d.trace[a])))
            assert not c.turns[turn][0] and c.turns[turn][1][u:w]==r['top']
        for k in ('Base','Context','Expanded','Calibrated','Q'):
            assert r[k]==NONE or r[k] in cand
        for k in METHODS:
            assert r[k] and r[k]==r[k].strip()
            assert r[k]==NONE or any(not role and r[k] in text for role,text in c.turns)
        if c.v==FOCUS:assert r['Selected']==r['Q']
        answers.append(r)
        order.append(cand)
    return answers,order

def classify(t,r):
    return 'ok' if r==t else 'extra' if t==NONE else 'missed' if r==NONE else 'wrong'

def annotate(rows,orders,truth):
    for r,cand,t in zip(rows,orders,truth,strict=True):
        r['target']=t
        r['rank_true']=cand.index(t)+1 if t in cand and t!=NONE else 0
        for k in ('P','Guard','Q','Selected'):
            r['error_'+k]=classify(t,r[k])

def report(rows,chats,dest,split):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    stats=L.performance(rows,METHODS)
    service=[r for r in rows if r['vertical']==FOCUS]
    coverage=[];intervals=[];transition=[]
    for cat in CATS:
        part=[r for r in rows if r['vertical']==cat]
        positive=[r for r in part if r['target']!=NONE]
        coverage.append(dict(vertical=cat,T=len(positive),
            top1=sum(r['rank_true']==1 for r in positive),
            top2=sum(0<r['rank_true']<=2 for r in positive),
            all_candidates=sum(r['rank_true']>0 for r in positive),
            legacy=sum(r['in_original'] for r in positive)))
        for model in ('Q','Selected'):
            switches=Counter((r['error_P'],r['error_'+model]) for r in part)
            for (before,after),n in sorted(switches.items()):
                transition.append(dict(vertical=cat,model=model,before=before,after=after,n=n))
    for key,model in [('P','Q'),('Guard','Q'),('P','Selected')]:
        paired=[dict(chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],
                     L=r[key],M=r[model]) for r in rows]
        for entry in M.paired(paired,chats):
            intervals.append(dict(baseline=key,model=model,**entry))
    tables={'predictions':rows,'services':service,'summary':stats,
         'coverage':coverage,'intervals':intervals,'transitions':transition,
         'errors':[r for r in rows if r['error_Q']!='ok'],
         'changes':[r for r in rows if r['P']!=r['Q']]}
    if split!='val':
        tables['folds']=[dict(fold=k,**s) for k in range(1,6)
             for s in L.performance([r for r in rows if r['fold']==k],METHODS)]
    for name,data in tables.items():
        if data:L.save(dest,name+'_'+split,data)
        else:
            with (dest/(name+'_'+split+'.csv')).open('w',encoding='utf8',newline='') as f:
                csv.writer(f).writerow(rows[0].keys())
    for v in (FOCUS,'Macro'):
        print(split,v,[(s['model'],round(s['F1'],6)) for s in stats if s['vertical']==v],flush=True)
    print('Coverage',coverage,flush=True)

# Data products and execution. CV, test and val share exactly the same decision rule.
def slice_features(result,mask):
    return {k:v[mask] for k,v in result.items()}

def save_candidates(d,r,fold,files):
    candidates,occurrences=files
    ids=r['ids'];seg=M.Segments(d.dc[ids])
    for h,start,n in zip(seg.ids,seg.starts,seg.count):
        c=d.chats[h]
        order=start+np.argsort(-r['score'][start:start+n],kind='stable')
        for rank,j in enumerate(order,1):
            idx=ids[j]
            a=r['anchor'][j];s=r['span'][j]
            i,u,w=d.offsets[s]
            assert not c.turns[i][0] and c.turns[i][1][u:w]==d.names[idx]
            candidates.writerow([c.uid,c.v,fold,rank,d.names[idx],int(d.old_name[idx]),
                i+1,u,w,*[r[k][j] for k in ('ls','ms','q','score','rank','shape','point')],*d.trace[a]])
    for j,s in enumerate(r['raw_span']):
        c=d.chats[d.sc[s]]
        a=d.anchor[s]
        i,u,w=d.offsets[s]
        raw=d.names[d.literal[s]]
        assert not c.turns[i][0] and c.turns[i][1][u:w]==raw
        occurrences.writerow([c.uid,c.v,fold,int(a),i+1,u,w,raw,int(d.legacy[s]),
            r['offer_prob'][j],r['form_prob'][j],r['contrib'][j],*d.trace[a]])

def writers(cand,spans):
    a,b=csv.writer(cand),csv.writer(spans)
    a.writerow(['chat_id','vertical','fold','rank','literal','legacy','turn','begin','end',
                'L','M','independent','mix','offer_p','form_p','local_p',*TRACE])
    b.writerow(['chat_id','vertical','fold','offer_id','turn','begin','end','literal',
                'legacy','offer_p','form_p','contribution',*TRACE])
    return a,b

def original_coverage(d,y):
    return np.bincount(d.dc,weights=(d.names==y[d.dc])&d.old_name,minlength=len(d.chats))>0

def evaluate(d,y,parts,indices,source,dest,name,stream):
    ref=external_archive(source,name)
    use=unite(parts,BLOCKS)
    folds={i:k+1 for k,part in enumerate(parts) for i in part}
    check_archive(d,use,ref,folds)
    inner={};outer={};all_rows=[];order=[];cuts=[]
    deploy=None
    with (dest/('candidates_'+name+'.csv')).open('w',encoding='utf8',newline='') as cand, \
         (dest/('occurrences_'+name+'.csv')).open('w',encoding='utf8',newline='') as spans:
        files=writers(cand,spans)
        for omitted,va,result in stream:
            assert np.array_equal(va,result['rows'])
            if len(omitted)==2:
                assert np.array_equal(va,unite(parts,omitted))
                for k,j in (omitted,omitted[::-1]):
                    data=features_for_policy(d,result,j)
                    inner[k,j]=slice_features(data,np.isin(va,parts[j]))
                continue
            if not omitted:
                assert name=='strict' and len(outer)==5
                deploy=result
                continue
            k,=omitted
            assert np.array_equal(va,parts[k])
            training=[inner[k,j] for j in BLOCKS if j!=k]
            fit=np.setdiff1d(use,va)
            cal,rules=policy(d,O.masked(y,fit),training,result)
            answers,orders=decisions(d,result,cal,rules,ref,k+1)
            save_candidates(d,result,k+1,files)
            annotate(answers,orders,y[va])
            old=original_coverage(d,O.masked(y,va))
            for i,r in zip(va,answers):r['in_original']=int(old[i])
            all_rows.extend(answers);order.extend(d.chats[i] for i in va)
            cuts.extend(dict(fold=k+1,**v) for v in rules.values())
            outer[k]=features_for_policy(d,result,k)
            print('Q fold',name,k+1,'rows',len(va),'Services threshold',rules[FOCUS]['cut'],flush=True)
    assert len(outer)==5 and len(all_rows)==len(ref)
    L.save(dest,'thresholds_'+name,cuts)
    report(all_rows,order,dest,name)
    return [outer[k] for k in BLOCKS],deploy

def final_outputs(d,y,parts,indices,source,dest,path,outer,result):
    assert np.array_equal(result['rows'],np.concatenate([indices['test'],indices['val']]))
    fit=unite(parts,BLOCKS)
    cal,rules=policy(d,O.masked(y,fit),outer,result)
    L.save(dest,'thresholds_final',list(rules.values()))
    refs={n:external_archive(source,n) for n in indices}
    # Keep the split in the lookup key even if test and val have overlapping IDs.
    for split in ('test','val'):
        va=indices[split]
        check_archive(d,va,refs[split],None)
        mask=np.isin(result['rows'],va)
        selected=np.isin(d.dc[result['ids']],va)
        spans=np.isin(d.sc[result['raw_span']],va)
        sub={k:result[k][selected] for k in ('ids','score','ls','ms','q','old','context','anchor','span','shape','rank','point')}
        for k in ('raw_span','contrib','form_prob','offer_prob'):sub[k]=result[k][spans]
        sub.update(rows=va,doc=result['doc'][mask],
            outputs={k:(raw[mask],p[mask]) for k,(raw,p) in result['outputs'].items()})
        sub['lead']=M.Segments(d.dc[sub['ids']]).top(sub['score'])
        rows,order=decisions(d,sub,cal[mask],rules,refs[split],0)
        with (dest/('candidates_'+split+'.csv')).open('w',encoding='utf8',newline='') as cand, \
             (dest/('occurrences_'+split+'.csv')).open('w',encoding='utf8',newline='') as occ:
            save_candidates(d,sub,0,writers(cand,occ))
        chats=[d.chats[i] for i in va]
        if split=='test':
            L.save(dest,'predictions_test',rows)
            L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['Selected']) for r in rows],chats,dest)
            L.save(dest,'answer_q',[dict(chat_id=r['chat_id'],target_price=r['Q']) for r in rows])
        else:
            truth={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
            labels=np.full(len(y),None,object)
            labels[va]=[truth[c.uid] for c in chats]
            annotate(rows,order,labels[va])
            old=original_coverage(d,labels)
            for i,r in zip(va,rows):r['in_original']=int(old[i])
            report(rows,chats,dest,'val')

def package(dest,repeat):
    names=['answer','answer_q','predictions_test','thresholds_final','candidates_test','occurrences_test']
    for split in ['strict','val']+(['repeat'] if repeat else []):
        names.extend(k+'_'+split for k in ('predictions','summary','services','intervals',
                      'coverage','changes','errors','transitions','candidates','occurrences'))
        if split!='val':names.extend(['folds_'+split,'thresholds_'+split])
    archive=dest/'avito_11_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:
            f=dest/(name+'.csv')
            z.write(f,f.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    return archive

def data_key(path):
    # Only for cache validation. Nothing from this digest is a model input.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def member(name,omitted):
    return name+'_'+(''.join(map(str,omitted)) or 'deploy')+'.npz'

def store_block(z,name,omitted,rows,old_ids,values,local):
    buf=io.BytesIO()
    np.savez(buf,rows=rows,old_ids=old_ids,values=values,
             **{k:local[k] for k in ('a','s','offer','form','doc')})
    z.writestr(member(name,omitted),buf.getvalue())

def persisted(d,parts,indices,name,z):
    for omitted,_,_,va in split_jobs(parts,indices,name=='strict'):
        with np.load(io.BytesIO(z.read(member(name,omitted))),allow_pickle=False) as file:
            assert np.array_equal(file['rows'],va)
            a,s=d.subset(va)
            assert np.array_equal(file['a'],a) and np.array_equal(file['s'],s)
            values=file['values']
            assert values.shape==(len(file['old_ids']),6) and np.isfinite(values).all()
            local={k:file[k] for k in ('a','s','offer','form','doc')}
            assert local['offer'].shape==(len(a),5) and local['form'].shape==(len(s),)
            assert local['doc'].shape==(len(va),2)
            assert all(np.isfinite(x).all() for x in local.values())
            result=assemble(d,va,local,file['old_ids'],values)
        yield omitted,va,result

def compute(d,y,events,mapping,parts,indices,final,cache=None,name=None):
    signals=priors(events,y,parts,indices,final)
    for job,(omitted,b,values) in zip(split_jobs(parts,indices,final),signals,strict=True):
        keys,_,tr,va=job
        assert keys==omitted
        local=learn(d,O.masked(y,tr),tr,va)
        if cache is not None:store_block(cache,name,omitted,va,mapping[b],values,local)
        result=assemble(d,va,local,mapping[b],values)
        yield omitted,va,result

def run(path,source=None,dest='outputs/experiment_11',repeat=True,signals=None):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    names=['strict']+(['repeat'] if repeat else [])
    signature=dict(version=1,raw=data_key(path))
    cache=dest/'avito_11_signals.zip' if signals is None else Path(signals)
    if signals is not None:
        with zipfile.ZipFile(cache) as z:
            if json.loads(z.read('manifest.json'))!=signature:
                raise ValueError('Signals do not match this dataset. Rebuild with signals=None.')
            expected={member(name,key) for name in names for n in (2,1)
                      for key in combinations(BLOCKS,n)} | {member('strict',())}
            if not expected.issubset(z.namelist()):
                raise ValueError('Incomplete cache. Rebuild with signals=None.')
    if source is None:
        source=dest/'baselines'/'experiment_10'/'avito_10_results.zip'
        P.run(path,None,source.parent,repeat=repeat)
    with threadpool_limits(limits=1):
        chats,y,groups,indices=dataset(path)
        d=Pool(chats)
        for name in names:
            parts=groups[name]
            check_archive(d,unite(parts,BLOCKS),external_archive(source,name),
                          {i:k+1 for k,part in enumerate(parts) for i in part})
        if signals is None:
            events=M.Events(L.Matrix(chats))
            mapping=d.align(events.f)
        # An interrupted fit should not replace an existing complete archive.
        working=cache.with_suffix('.partial') if signals is None else cache
        with zipfile.ZipFile(working,'w' if signals is None else 'r',zipfile.ZIP_DEFLATED) as z:
            if signals is None:
                z.writestr('manifest.json',json.dumps(signature))
            for name in names:
                parts=groups[name]
                if signals is None:
                    source_scores=compute(d,y,events,mapping,parts,indices,name=='strict',z,name)
                else:
                    source_scores=persisted(d,parts,indices,name,z)
                outer,deploy=evaluate(d,y,parts,indices,source,dest,name,source_scores)
                if name=='strict':
                    final_outputs(d,y,parts,indices,source,dest,path,outer,deploy)
        if signals is None:working.replace(cache)
        return package(dest,repeat)
