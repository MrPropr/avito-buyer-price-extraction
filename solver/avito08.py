"""N: compare M's first two buyer prices and allow abstention."""
from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M

NONE = L.NONE
FOCUS = 'Services'
METHODS = ('M','Rank','Gate','Independent','Factor','Direct','N')
CONFIDENCE = .80
# Each detector describes a possible relation. None can overwrite an answer.
def rx(pattern):
    return re.compile(pattern,re.I)

OWN = rx(r'бюдж|рассчитыва|наде[яю]|улож|впиш|располага|закладыва|залож|потолок|ориентир|хотел|хочу|хотим|думал|в идеале|потян|на руках|предел|наскреб|име[юе]|у (?:меня|нас)|остал|денег|готов[аы]? (?:за|отдать|предложить|заплатить|дать|платить)|предлага[юе]|мог[ул]|есть только|по карману|можем дать|рассмотрю|рассматрива')
LIMIT = rx(r'\b(?:до|край|максимум|минимум|цена|сумм[ау]|хочу|бюджет|хотя бы|лучше|на руках|есть|не (?:выше|дороже|более|больше|меньше|ниже)|потолок|давай(?:те)?|предлагаю|могу|оплата|примерно|рассчитыва\w* на|готов[аы]? за)\s*[=:\-]?\s*$')
ACTIVE = rx(r'(?:заберу|забирайте|возьм[еыу]|готов|сдела|сможет|случае|предл[ао][жг][уеа]м|куплю|предлагаю|продам|отдам|плачу|заплач|бер[еу]|соглас|устро|договор|уступит|отвез|сходи|сойдем|давай|рассмотри|справи|подойдет|пойдет|отдад|продад|если за|если по|интересно|возможн|реальн|сторгу|решим|по рукам)')
PAST = rx(r'купил|покупал|покупали|заплатил|платил|заказывал|получал|обошл|стоил|приобрел|приобрет|брал[аи]? |взял[аи]?\b(?! бы)|отдал[аи]?\b(?! бы)|продал|обходил|в прошл|раньше|в тот раз|был[аио]? цен')
PEER = rx(r'предл[ао][гж](?:а(?:ли|ют|л)|ен|и[лв])|дают|говорят|просят|на[шй][ле]|уже есть|у других|друг(?:им|ой|ие|ая|ом|их)|там\b|здесь\b|фирм|договорил|сторгов|забирают|мне (?:на|уже|за)|дешевле есть|делали|считали|конкурент|предложени[яей]|объявлен|написан|в магазин|на рынке|в городе|ваша цена|прайс|вы писали|конкурен|коллег')
DENY = rx(r'не ?(?:подход|устраив|могу|готов|буду|интерес|нуж|надо|возьму|думал|устрои|потян|соглас|пойде|пойд[еу]|выгод|мое|хочу|вариант|реальн|сто[ия]|смож)|лишн|перебор|многовато|слишком|ничего себе|завыш|дорог(?:о|овато)|космос|отказ|дешев[оа]|выхожу|откаж|для нас много|нет смысла|мало\b')
REPLY = rx(r'не[т ,.]|к сожалению|мало|откаж|минимум|дешев|дорого|не интерес|не готов|не могу|не выйдет|не получится|не беру|смешно|нереал|низк|дороговат|обид|маловато|всего доброго|надума|удачи|успехов|подум[аю]|ищите')
ASK = rx(r'бюдж|на сколько рассчитыва|на какую сумму|какая (?:ваша |у вас )?цена|сколько (?:сами |хот|готов|дад|нужно|вид|прос|планир)|ваш\w* (?:предлож|вариант|цен|бюдж)|по деньгам|по какой цене|цена\??$|сколько за|оценив|предлагайте|цену видите|цен[ау] (?:устро|хот|вид)|за сколько|почем|предложите|цену скажите|какую (?:сумму|цену)|сумм\w* располаг')
QUOTE = rx(r'у вас|за что|что вход|такая цена|это за|в объяв|почему|что значит|итого|получается|это (?:цена|вы|будет)|сумма за|верно|указан|правильно|актуал|сколько сто|стоимость|цена от|подскаж|расчет|точно|уточн')
FEE = rx(r'скидк|скин|сброс|залог|предоплат|взнос|доплат|штраф|остаток|аванс|комисси|сверху|долг|прибыл|кредит|расход|выручк|зарплат|доход|надбавк|без переплат|ипотек|в рассрочк|в наличи[еи] долгов|страховк|потра[чт]|вложен|доставк[ауи] (?:стоит|будет|за|по)|за доставк')
SPEC = rx(r'вес|объем|длин|ширин|высот|единиц|модель|марка|мощност|номе[р]|этаж|пробег|корпус|врем[яе]|занят|окошк|запис|дат[уеаы]|числ[аоу]|когда|начал[оа]|во сколько|памят|год[ау]? |года|площад|квадрат|расстоян|возраст|размер|количеств|сколько (?:вас|человек|лет|часов|мест|гостей|штук|метров)|на сколько (?:дней|суток|чел)|на какое время|завтра|выезд|дистанц')
STEP = rx(r'^(?:\s*[/\\]|\s+(?:в|за|на|с)\s+)(?:\s*(?:од\w+|1)\s+)?\s*(?:чел|км|час|метр|шт|кв|кг|м[²2]|пару|единиц|рейс|день|смен|месяц|выход|ночь|сут|квадрат|погон|лист|фото|слайд|раз|гост|точк|работ|комплект|все|оба|двоих)')
REV = rx(r'выкуп|скуп|предложите за|дадите|даете|покупаете|продат|прода[юм]|заберете|хотел отдать|хочу сдать|возьмете|принимаете|оцени[тш]|сда[мт]|оценив|на разбор|хочу за него|купите')
REV_S = rx(r'выкуп|скуп|купим|покупаем|принимаем|сколько хотите|хотите за|продать|отдать|забрать|готов дать|могу забрать|заберу|куплю|возьму|на учете|оценю|готовы предложить|предложить можем')
CORRECT = rx(r'ошиб|опечат|имел[аи]? в виду|перепут|точнее|в смысле|поправк|при условии|если|за такие|соглас|тогда|то есть|давайте|в итоге|окончательн|последн|сойдем|устроит|снижу|минимум|край|договор')
DIGITS = rx(r'\d+')
SEPARATOR=rx(r'[\n!?;]|(?<!\d)[.,]|[.,](?!\d)|\b(?:но|а|однако|зато|хотя|тогда)\b')
FORM=rx(r'(?:руб|тыс|₽|миллион|лям|млн|тыщ|[тkкр])\.?$')
def yes(pattern,s):
    return bool(pattern.search(s))

def tokens(s):
    return re.sub(r'\d+(?:[.,]\d+)*',' N ',s)

def value_of(raw):
    found=L.mentions(raw,None)
    return found[0]['value'] if found else 0.

def relation(x,y):
    """Amount comparison with explicit or omitted thousands, without editing text."""
    if not x or not y:return [0.]*7
    ratio=x/y
    inferred=ratio*1000 if ratio<.01 else ratio/1000 if ratio>100 else ratio
    return [ratio==1,ratio>1,inferred==1,.5<=inferred<1,1<inferred<=2,
            .7<=inferred<=1.45,.5<=inferred<=2 and inferred!=ratio]

def memo(chat):
    msgs=[L.MASK.sub(lambda m:' '*len(m[0]),s).lower().replace('ё','е') for _,s in chat.turns]
    roles=[r for r,_ in chat.turns]
    before=[None]*len(msgs);after=before.copy()
    for seq,dest in [(range(len(msgs)),before),(reversed(range(len(msgs))),after)]:
        last=[None,None]
        for i in seq:
            dest[i]=tuple(last)
            if msgs[i].strip():last[roles[i]]=i
    numbers=[[t['value'] for t in L.mentions(s,None) if t['value']] for s in msgs]
    buyers,sellers=[' '.join(s for r,s in zip(roles,msgs) if r==role) for role in (False,True)]
    return msgs,roles,before,after,numbers,yes(REV,buyers),yes(REV_S,sellers)

def evidence(info,i,a,b):
    msgs,roles,before,after,nums,reverse,reverse_s=info
    prev_b,prev_s=before[i]; next_b,next_s=after[i]
    def at(k):return msgs[k].strip() if k is not None else ''
    s=msgs[i]
    prev,reply=at(prev_s)[-175:],at(next_s)[:175]
    left,right=s[:a][-130:],s[b:][:130]
    last,later=at(prev_b)[-88:],at(next_b)[:88]
    raw=s[a:b]
    # Context within the buyer's own turn, stopping at the next competing number.
    l=SEPARATOR.split(left)[-1].strip()
    r=SEPARATOR.split(right,1)[0].strip()
    scope=DIGITS.split(l)[-1]+' @ '+DIGITS.split(r)[0]
    short=len((left+right).strip(' .?,!-:'))<7
    close=left[-35:]+' @ '+right[:35]
    personal=yes(OWN,scope) or yes(LIMIT,l)
    action=yes(ACTIVE,scope)
    other=yes(PEER,scope) or yes(PAST,scope)
    refused=yes(DENY,scope)
    question=yes(ASK,prev)
    nuisance=yes(FEE,scope)
    units=yes(STEP,right)
    size=yes(L.MEASURE,right) or yes(M.QUANTITY,right)
    digit=yes(DIGITS,raw)
    money=yes(FORM,raw)
    v=value_of(raw)
    x=[personal,action,other,refused,question,nuisance,units,size,money,
       reverse,reverse_s,short,yes(SPEC,prev),yes(REPLY,reply),yes(QUOTE,scope),
       yes(CORRECT,scope),yes(PEER,scope),yes(PAST,scope),yes(LIMIT,l),
       bool(re.search(r'\b(?:за|по|до|на)\s*$',l)),digit,v>0 and v%100==0,
       bool(re.search(r'^\s*\?',right)),bool(re.search(r'(?<!\d)\d+[.:/-]\d+[.:/-]\d+',raw)),
       prev_s==i-1,next_s==i+1,prev_s is not None,next_s is not None,
       bool(re.search(r'^\s*(?:и (?:он|она|это) ваш|устроит|сойдет|подойдет|за все|предлагают|просят|стоит|выходит|достаточно|могу|возьмете|дадите|заберете|соглас|готов|отдам|хочу|край|минимум|максимум)',right)),
       bool(re.search(r'(?:дешевле|ниже|выше|меньше|дороже|больше|скинуть|снизить|уступить|сбросить)\s*(?:до|на)?\s*$',l)),
       bool(re.search(r'(?:на|минус|плюс|[+-])\s*$',l)),
       bool(re.search(r'\b(?:хватит|достаточно|надо|хочу|есть|дума[лют]|считаю|могу|в районе|считал|получится|дам|ждал|предлагали|ниже|там|было|беру|заберу|заплачу)\s*$',l))]
    for k in [prev_s,next_s]:
        rel=[relation(v,u) for u in nums[k]] if k is not None else []
        x.extend(np.max(rel,axis=0) if rel else np.zeros(7))
    for obj in [scope,close,prev,reply,last,later]:
        x.extend(yes(rx0,obj) for rx0 in (OWN,ACTIVE,PAST,PEER,DENY,FEE,QUOTE,ASK,SPEC,REPLY,CORRECT))
    x.extend([short and yes(FEE,prev),short and yes(SPEC,prev),short and yes(PEER,last),
        short and question and not yes(FEE,prev),question and personal,
        personal and not size,personal and not other,personal and other,
        action and not size,action and not other,reverse and reverse_s,reverse and other,
        yes(QUOTE,close) and not personal,yes(DENY,right[:26]) and not personal,
        yes(DENY,left[-36:]) and personal,yes(REPLY,reply) and short,yes(ASK,reply),
        units and personal,units and money,nuisance and not personal,
        yes(STEP,right) and not money,yes(SPEC,close) and v<=31,yes(SPEC,prev) and v<=31,
        yes(PEER,last) and short and prev_b==i-1,yes(PAST,last) and short and prev_b==i-1,
        yes(CORRECT,later) and yes(DIGITS,later),yes(OWN,last) and not other,yes(ASK,prev) and action,
        yes(PEER,later) and not other,money and question,yes(REV,scope) and reverse_s,
        bool(re.search(r'у (?:меня|нас)|мне|нам|моя|наш[аи]|сво[юие]|я\b',scope)),
        bool(re.search(r'\b(?:вы|ваши|у вас|вас|твой|ты|вам|по вашему)\b',scope))])
    def stems(prefix,src):
        return ' '.join(prefix+w[:5] for w in re.findall('[а-яa-z]+',tokens(src)))
    lexical=' '.join((stems('l',l[-39:]),stems('r',r[:39]),stems('p',prev[-80:]),
                      stems('s',reply[:80]),stems('b',last[-48:]),stems('n',later[:48])))
    confidence=2*personal+action+short*question+money+int(not size)-other-refused-nuisance
    return x,lexical,confidence

class Inputs:
    """No target fields and no saved M scores in the candidate model."""
    def __init__(self,e):
        self.f=f=e.f
        self.start=np.r_[0,f.count.cumsum()]
        self.owners={c.uid:i for i,c in enumerate(f.chats)}
        self.by_name={(int(g),name):i for i,(g,name) in enumerate(zip(f.groups,f.names))}
        self.v=np.array([value_of(n) for n in f.names])
        row=np.zeros(len(f.names),int)
        strength=np.full(len(row),-np.inf)
        contexts=['']*len(row)
        flags=[None]*len(row)
        last=-1
        for k,(ix,(i,a,b)) in enumerate(zip(e.candidate,e.offsets)):
            g=f.groups[ix]
            if g!=last:
                last=g
                info=memo(f.chats[g])
            x,words,quality=evidence(info,i,a,b)
            if quality>=strength[ix]:
                contexts[ix]=words
                flags[ix]=x
                row[ix]=k
                strength[ix]=quality
        assert np.isfinite(strength).all()
        self.pos=e.offsets[row]
        self.words=L.hashed(contexts,'words')
        self.flags=np.asarray(flags,np.float32)
        anchor=e.mention[row]
        self.local=np.column_stack([self.flags,e.core[anchor],e.weights[anchor],e.bound[row]])
        self.numeric=np.column_stack([f.X,self.local,e.doc[f.groups]])
        self.semantic=np.column_stack([self.local[:,:32],e.weights[anchor],
            f.X[:,[f.keys.index(k) for k in ('high','low','event_range_end','event_range_start',
                 'is_big','date','event_response','event_correction',
                 'event_echo','event_budget','event_bid','event_active','event_model','event_unit',
                 'price_rank','lead','limit','length','logval','position','money','year','skipped_unit',
                 'full','period','multi','ctx_competing','event_fee','event_trade','event_rate','event_other')]]])
        print('N candidates',self.numeric.shape,flush=True)

def boost(rounds,leaves,seed):
    return HistGradientBoostingClassifier(max_iter=rounds,max_leaf_nodes=leaves,
         learning_rate=.09,min_samples_leaf=26,l2_regularization=5.,max_features=.72,
         early_stopping=False,random_state=seed)

def logit_safe(p):
    return logit(np.clip(p,.0005,.9995))

def logistic(reg):
    return LogisticRegression(C=reg,solver='liblinear',max_iter=180,tol=3e-4,random_state=L.SEED)

def proxy(d,y,tr,ev,va):
    """Generate pairs for training. No outputs from the global M run enter here."""
    assert {d.f.chats[i].uid for i in tr}.isdisjoint(ev.f.chats[i].uid for i in va)
    a,b=d.f.positions(tr),ev.f.positions(va)
    truth=y[d.f.groups[a]]
    assert all(t is not None for t in truth)
    target=d.f.names[a]==truth
    # All supervised and corpus-dependent operations happen after the split.
    x,z=L.tfidf(d.words[a],ev.words[b])
    u,v=L.tfidf(d.f.chars[a],ev.f.chars[b])
    def features(src,idx,words,chars):
        return sp.hstack([words*3.5,chars*3.8,sp.csr_matrix(src.numeric[idx]*.55)],format='csr')
    lin=logistic(.39).fit(features(d,a,x,u),target)
    one=lin.predict_proba(features(ev,b,z,v))[:,1]
    del x,z,u,v,lin
    tree=boost(106,12,L.SEED).fit(d.numeric[a],target)
    two=tree.predict_proba(ev.numeric[b])[:,1]
    return b,np.column_stack([one,two])

def propose(d,y,tr,ev,va,seed):
    inside=np.full((len(d.f.names),2),np.nan)
    for fit,held in L.folds(d.f.chats,y,tr,3,seed,True):
        idx,x=proxy(d,y,fit,d,held)
        assert np.isnan(inside[idx]).all()
        inside[idx]=x
    assert np.isfinite(inside[d.f.positions(tr)]).all()
    outside=np.full((len(ev.f.names),2),np.nan)
    idx,x=proxy(d,y,tr,ev,va)
    outside[idx]=x
    return inside,outside

# M's saved outside predictions are only read via this allowlist.
COLUMNS=('chat_id','vertical','fold','M','best','second','score','second_score','threshold','gate')

def inputs(path,split):
    name='predictions_'+split+'.csv'
    def parse(stream):
        result={}
        for r in csv.DictReader(stream):
            row={k:r[k] for k in COLUMNS}
            assert row['chat_id'] not in result
            for k in ('score','second_score','threshold','gate'):
                row[k]=float(row[k])
            row['fold']=int(row['fold'])
            assert 0<=row['second_score']<=row['score']<=1.000001
            assert row['M']==(row['best'] if row['score']>=row['threshold'] else NONE)
            result[row['chat_id']]=row
        return result
    if Path(path).is_dir():
        with (Path(path)/name).open(encoding='utf8',newline='') as reader:
            return parse(reader)
    with zipfile.ZipFile(path) as z,io.TextIOWrapper(z.open(name),encoding='utf-8-sig',newline='') as reader:
        return parse(reader)

def bridge(d,a,b):
    """Information between the two mentions, including seller turns."""
    chat=d.f.chats[d.f.groups[a]]
    i,l,r=d.pos[a]
    j,u,v=d.pos[b]
    same=i==j
    together=same and l<v and u<r
    later=(i,l)>(j,u)
    x=d.f.names[a];y=d.f.names[b]
    first,second=(j,i) if later else (i,j)
    middle=chat.turns[first+1:second]
    words=chat.turns[i][1][min(r,v):max(l,u)].lower() if same and not together else ''
    seller=' '.join(t.lower() for side,t in middle if side)
    buyer=' '.join(t.lower() for side,t in middle if not side)
    old,new=(v,l) if later else (r,u)
    if not same:
        words=chat.turns[first][1][old:old+60].lower()+' '+chat.turns[second][1][:new][-60:].lower()
    style=[same,together,bool(seller),bool(buyer),yes(REPLY,seller),yes(ASK,seller),yes(DIGITS,seller),
           yes(CORRECT,words),yes(PEER,words),yes(PAST,words),yes(DENY,words),yes(OWN,words),
           yes(FEE,words),yes(ACTIVE,words),yes(SPEC,words),
           bool(re.fullmatch(r'\s*(?:-|–|—|до|или|/)\s*',words)),abs(i-j)==1,
           bool(re.search(r'ошиб|опечат|перепута|точнее',words+' '+buyer)),
           bool(re.search(r'\b(?:но|а|тогда|если|вместо|давай|только|хотя)\b',words)),
           bool(re.search(r'\b(?:за все|итог|вместе|всего|за двоих|за оба)\b',words)),
           yes(REV,words),yes(REV_S,seller),yes(PEER,buyer),yes(OWN,buyer),
           x.startswith(y) or y.startswith(x),x.rstrip('.')==y.rstrip('.')]
    x1,x2=d.v[a],d.v[b]
    rel=relation(x1,x2)
    # Symmetric features go into the rejector. The ranker's features change sign
    # when we swap the two positions, even for overlapping spellings.
    high=(int(rel[4])-int(rel[3]))
    chronology=0 if together else (1 if later else -1)
    direction=(int(x1>x2)-int(x2>x1)) if x1 and x2 else 0
    fmt=int(len(x)>len(y))-int(len(x)<len(y))
    fixed=np.asarray([*style,rel[0],rel[2],rel[5],rel[6],bool(high),
                      bool(direction),chronology*direction,chronology*high],np.float32)
    signed=np.concatenate(([direction,chronology,fmt,high],
                           chronology*fixed,direction*fixed[:17],fmt*fixed[-11:]))
    return fixed,signed

def selection(d,rows,raw,saved=None):
    keep=rows[d.f.count[rows]>0]
    if saved is None:
        # Target-independent selection for the training part, using inner OOF proposals.
        ids=d.f.positions(rows)
        seg=M.Segments(d.f.groups[ids])
        assert np.array_equal(keep,seg.ids)
        mean=raw[ids].mean(1)
        winner=seg.top(mean)
        mean[winner]=-1.
        runner=seg.top(mean)
        return keep,ids[winner],ids[runner]
    first=[];second=[]
    for i in keep:
        rec=saved[d.f.chats[i].uid]
        a=rec['best']
        b=rec['second']
        assert a!=NONE and a!=b and (b==NONE)==(d.f.count[i]==1)
        first.append(d.by_name[i,a])
        second.append(d.by_name[i,a if b==NONE else b])
    return keep,np.array(first),np.array(second)

class Pairs:
    """One row per dialogue with an available candidate."""
    def __init__(self,d,rows,raw,saved=None):
        self.d=d
        self.ids,g,h=selection(d,rows,raw,saved)
        self.a=g;self.b=h
        self.dual=both=g!=h
        assert np.array_equal(d.f.groups[g],self.ids)
        assert np.array_equal(d.f.groups[h],self.ids)
        assert np.isfinite(raw[g]).all() and np.isfinite(raw[h]).all()
        cat=d.f.cat[g]
        first=raw[g];second=raw[h]*both[:,None]
        p=first.mean(1);q=second.mean(1)
        pref=np.where(p>=q,g,h)
        rival=np.where(p>=q,h,g)
        high=np.maximum(p,q);low=np.minimum(p,q)
        fixed,sign=map(np.stack,zip(*(bridge(d,i,j) for i,j in zip(g,h))))
        fixed*=both[:,None];sign*=both[:,None]
        # Effective support from both spelling variants, and from outside the shortlist.
        counts=d.f.count[self.ids]
        sums=np.bincount(d.f.groups,weights=np.nan_to_num(raw.mean(1)),minlength=len(d.f.chats))[self.ids]
        margin=logit_safe(high)-logit_safe(low)
        top=raw[pref];bottom=raw[rival]*both[:,None]
        mass=np.column_stack([high,low,high-low,high+low,logit_safe(high)*.55,
            logit_safe(low)*.32,margin*.32,sums-high-low,np.log(counts),both,
            top,bottom,logit_safe(top)*.35,logit_safe(bottom)*.2,
            np.abs(top[:,0]-top[:,1]),np.abs(bottom[:,0]-bottom[:,1]),
            np.minimum(high+low,.999),cat*logit_safe(high)[:,None]*.35])
        x=d.semantic[pref]
        y=d.semantic[rival]*both[:,None]
        # The scorer for NONE always sees the same order, regardless of M's ranking.
        context=np.column_stack([x,y,np.abs(x-y),fixed,.5*d.f.X[pref],
                   d.flags[pref,32:],d.f.cat[g],d.numeric[pref,-43:]])
        self.gate=np.column_stack([mass,.53*context]).astype(np.float32)
        self.nonlinear=np.column_stack([mass,fixed,x,y,d.f.cat[g],d.flags[pref,32:]]).astype(np.float32)
        score=np.column_stack([first-second,logit_safe(first)-logit_safe(second),
                    p-q,logit_safe(p)-logit_safe(q),np.sign(p-q),cat*(p-q)[:,None]])
        delta=d.semantic[g]-d.semantic[h]
        self.rank=np.column_stack([score*.55,sign*.60,delta*.7,
                     (d.flags[g,32:]-d.flags[h,32:])*.42,
                     (d.f.X[g]-d.f.X[h])*.4,
                     (cat[:,:,None]*delta[:,None,:20]).reshape(len(g),-1)*.42]).astype(np.float32)
        self.rank[~both]=0.

def fit_pair(train,y,test):
    # If the true price is outside the pair, abstaining is the only useful option.
    labels=y[train.ids]
    assert all(x is not None for x in labels)
    a=train.d.f.names[train.a]==labels
    b=(train.d.f.names[train.b]==labels)&train.dual
    relevant=a|b
    gate=logistic(.115).fit(train.gate,relevant)
    tree=boost(92,8,L.SEED).fit(train.nonlinear,relevant)
    g=.60*gate.predict_proba(test.gate)[:,1]+.40*tree.predict_proba(test.nonlinear)[:,1]
    sel=relevant&train.dual
    x=train.rank[sel];t=a[sel]
    comparison=LogisticRegression(C=.032,fit_intercept=False,solver='lbfgs',max_iter=200)
    comparison.fit(np.vstack((x,-x)),np.r_[t,~t])
    cond=expit(comparison.decision_function(test.rank))
    cond[~test.dual]=1.
    return g,cond


def full_choice_matrix(pairs):
    # For each pair there are two possible exact strings and a NONE logit.
    # A singleton receives only one logit. Context features are shared and
    # comparison features switch sign with the choice of candidate.
    use=np.column_stack([np.ones(len(pairs.a),bool),pairs.dual])
    idx,side=np.nonzero(use)
    chosen=np.where(side==0,pairs.a[idx],pairs.b[idx])
    contrast=(1-2*side[:,None])*pairs.rank[idx]
    features=np.column_stack([pairs.gate[idx]*.7,contrast*.42,
         pairs.d.semantic[chosen]*.45,pairs.d.f.cat[chosen]])
    return idx,chosen,features

def direct(train,y,test):
    i,choice,x=full_choice_matrix(train)
    t=train.d.f.names[choice]==y[train.ids[i]]
    w=M.fit_choice(x,i,t,8.,none=True)
    del x
    j,ix,z=full_choice_matrix(test)
    p=M.apply_choice(z,j,w,none=True)
    result=np.zeros((len(test.a),2))
    result[j,(ix!=test.a[j]).astype(int)]=p
    return result

def consensus(r,rank,g,q,dx,dy):
    # Only a strong agreement between the independent and joint heads may
    # change M's prediction of whether there is an acceptable amount.
    if min(1-g,1-dx-dy)>=CONFIDENCE:return NONE
    if min(g*q,dx)>=CONFIDENCE:return r['best']
    if min(g*(1-q),dy)>=CONFIDENCE:return r['second']
    return rank

# Decisions and comparisons.
def decision(rec,availability,conditional):
    """Return calibrated components for first, second and neither."""
    m1,m2=rec['score'],rec['second_score']
    mass=min(1.,m1+m2)
    dual=rec['second']!=NONE
    share=m1/max(m1+m2,1.e-12) if dual else 1.
    # Average support for the pair, then combine conditional comparisons.
    accept=.5*(mass+availability)
    first=(.7*conditional+.3*share) if dual else 1.
    return accept,first

def score_rows(ev,va,held,latest,available,prob,joint):
    index={j:k for k,j in enumerate(held.ids)}
    output=[]
    for i in va:
        chat=ev.f.chats[i]
        r=latest[chat.uid]
        assert chat.v==r['vertical']
        item={**r}
        item.update(Rank=r['M'],Gate=r['M'],Independent=r['M'],Factor=r['M'],Direct=r['M'],N=r['M'],
                    direct_first='',direct_second='',direct_none='',
                    available='',conditional='',p_first='',p_second='',p_none='',decision='unchanged')
        if chat.v==FOCUS:
            if i not in index:
                assert r['best']==r['second']==r['M']==NONE
                item.update(available=0.,p_first=0.,p_second=0.,p_none=1.,decision='empty',
                            direct_first=0.,direct_second=0.,direct_none=1.)
            else:
                k=index[i]
                g=float(available[k]);q=float(prob[k])
                support,cond=decision(r,g,q)
                leader=r['best'] if cond>=.5 else r['second']
                threshold=r['threshold']
                m_share=r['score']/max(1e-12,r['score']+r['second_score'])
                item['Rank']=leader if r['M']!=NONE else NONE
                item['Gate']=r['best'] if support*m_share>=threshold else NONE
                independent=r['best'] if q>=.5 else r['second']
                item['Independent']=independent if g*max(q,1-q)>=threshold else NONE
                item['Factor']=leader if support*max(cond,1-cond)>=threshold else NONE
                dx,dy=map(float,joint[k])
                item['Direct']=(r['best'] if dx>=dy else r['second']) if max(dx,dy)>=threshold else NONE
                item['N']=consensus(r,item['Rank'],g,q,dx,dy)
                item.update(direct_first=dx,direct_second=dy,direct_none=1-dx-dy)
                item.update(available=g,conditional=q,p_first=support*cond,p_second=support*(1-cond),
                            p_none=1-support,decision='reject' if item['N']==NONE else
                            'first' if item['N']==r['best'] else 'second')
        output.append(item)
    return output

def infer(d,y,tr,inside,ev,va,outside,latest):
    assert {d.f.chats[i].uid for i in tr}.isdisjoint(ev.f.chats[i].uid for i in va)
    train=Pairs(d,tr,inside)
    test=Pairs(ev,va[ev.f.v[va]==FOCUS],outside,latest)
    available,prob=fit_pair(train,y,test)
    joint=direct(train,y,test)
    return score_rows(ev,va,test,latest,available,prob,joint)

def check(rows,chats):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    for row,c in zip(rows,chats,strict=True):
        assert (row['chat_id'],row['vertical'])==(c.uid,c.v)
        options={row['best'],row['second'],NONE}
        for v in options:
            assert v.strip()==v and v and (v==NONE or any(not side and v in s for side,s in c.turns))
        for name in METHODS:
            assert row[name] in options
            if c.v!=FOCUS:assert row[name]==row['M']
        if c.v==FOCUS:
            p=[row[k] for k in ('p_first','p_second','p_none')]
            assert min(p)>=-1e-9 and abs(sum(p)-1)<1e-7
            expected=row['best'] if p[0]>=p[1] else row['second']
            assert row['Factor']==(expected if max(p[:2])>=row['threshold'] else NONE)
            scores=[row[k] for k in ('direct_first','direct_second','direct_none')]
            assert min(scores)>=-1e-9 and abs(sum(scores)-1)<1e-7
            if row['best']!=NONE:
                assert row['N']==consensus(row,row['Rank'],row['available'],row['conditional'],*scores[:2])

def attach(rows,y):
    for r,t in zip(rows,y,strict=True):
        r['target']=t
        for name in ('M','N'):
            p=r[name]
            r['error_'+name]='ok' if t==p else 'extra' if t==NONE else 'missed' if p==NONE else 'wrong'
        r['target_place']='none' if t==NONE else 'first' if t==r['best'] else 'second' if t==r['second'] else 'outside'

def ceilings(rows):
    """Oracle counts for analysis only. Never used to train or change a decision."""
    s=[r for r in rows if r['vertical']==FOCUS]
    t=sum(r['target']!=NONE for r in s)
    p=sum(r['M']!=NONE for r in s)
    first=sum(r['target_place']=='first' for r in s)
    second=sum(r['target_place']=='second' for r in s)
    recoverable=sum(r['M']!=NONE and r['target_place'] in ('first','second') for r in s)
    return dict(dialogues=len(s),prices=t,first=first,second=second,outside=t-first-second,
                accepted=p,rank_ceiling=2*recoverable/(p+t),pair_ceiling=2*(first+second)/(first+second+t))

def report(rows,chats,dest,name):
    service=[r for r in rows if r['vertical']==FOCUS]
    changes=[r for r in service if r['N']!=r['M']]
    stats=L.performance(rows,METHODS)
    # M.paired is the template bootstrap from experiment 07. Its two input
    # columns are named L and M, so map predictions to that interface.
    compared=[dict(chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],
                   L=r['M'],M=r['N']) for r in rows]
    intervals=M.paired(compared,chats)
    L.save(dest,'predictions_'+name,rows)
    L.save(dest,'services_'+name,service)
    L.save(dest,'changes_'+name,changes)
    L.save(dest,'errors_'+name,[r for r in service if r['error_N']!='ok'])
    L.save(dest,'summary_'+name,stats)
    L.save(dest,'intervals_'+name,intervals)
    L.save(dest,'coverage_'+name,[ceilings(rows)])
    print(name,'Services',[(r['model'],round(r['F1'],6)) for r in stats if r['vertical']==FOCUS])
    print(name,'Macro',[(r['model'],round(r['F1'],6)) for r in stats if r['vertical']=='Macro'],flush=True)
    return stats

def evaluate(d,y,templates,source,dest,name,seed,load=None):
    use=np.array([i for i,c in enumerate(d.f.chats) if c.template not in templates])
    archive=inputs(source,name)
    assert set(archive)=={d.f.chats[i].uid for i in use}
    rows=[];chats=[];fold_stats=[]
    oof=np.full((len(d.f.names),2),np.nan)
    for k,(tr,va) in enumerate(L.folds(d.f.chats,y,use,5,seed,True),1):
        held=[d.f.chats[i] for i in va]
        latest={c.uid:archive[c.uid] for c in held}
        if not all(r['fold']==k for r in latest.values()):
            raise ValueError('The M archive uses different group folds. Rebuild M in the same environment.')
        masked=np.full(len(y),None,object)
        masked[tr]=y[tr]
        if load is None:
            inside,outside=propose(d,masked,tr,d,va,seed+k)
        else:
            inside,outside=load(name,k,tr,va)
        sel=d.f.positions(va)
        assert np.isnan(oof[sel]).all() and np.isfinite(outside[sel]).all()
        assert np.isnan(inside[sel]).all() and np.isfinite(inside[d.f.positions(tr)]).all()
        oof[sel]=outside[sel]
        part=infer(d,masked,tr,inside,d,va,outside,latest)
        check(part,held)
        attach(part,y[va])
        summary=L.performance(part,METHODS)
        fold_stats.extend(dict(fold=k,**r) for r in summary)
        print(name,k,[(r['model'],round(r['F1'],5)) for r in summary if r['vertical']==FOCUS],flush=True)
        rows.extend(part);chats.extend(held)
    assert len(rows)==len(use)==len({r['chat_id'] for r in rows})
    L.save(dest,'folds_'+name,fold_stats)
    report(rows,chats,dest,name)
    return use,oof

def deploy(d,y,tr,oof,path,source,dest):
    def read(part):
        for r in L.read_rows(path,part):
            r.pop('target',None)
            yield L.dialog(r)
    val,test=list(read('val')),list(read('test'))
    assert len(val)==3621 and len(test)==3349
    assert not {c.template for c in val} & {d.f.chats[i].template for i in tr}
    stored={}
    for name,chats in [('val',val),('test',test)]:
        block=inputs(source,name)
        assert {c.uid for c in chats}==set(block) and all(r['fold']==0 for r in block.values())
        assert not set(block)&set(stored)
        stored.update(block)
    ev=Inputs(M.Events(L.Matrix(val+test)))
    va=np.arange(len(ev.f.chats))
    masked=np.full(len(y),None,object)
    masked[tr]=y[tr]
    b,probs=proxy(d,masked,tr,ev,va)
    outside=np.full((len(ev.f.names),2),np.nan)
    outside[b]=probs
    rows=infer(d,masked,tr,oof,ev,va,outside,stored)
    valid,blind=rows[:len(val)],rows[len(val):]
    check(valid,val);check(blind,test)
    L.save(dest,'predictions_test',blind)
    L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['N']) for r in blind],test,dest)
    truth={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
    attach(valid,[truth[c.uid] for c in val])
    report(valid,val,dest,'val')

def package(dest,repeat=True):
    with (dest/'predictions_test.csv').open(encoding='utf8',newline='') as stream:
        companion=[dict(chat_id=r['chat_id'],target_price=r['Rank']) for r in csv.DictReader(stream)]
    assert len(companion)==3349 and all(r['target_price'] for r in companion)
    L.save(dest,'answer_rank',companion)
    files=['answer','answer_rank','predictions_test']
    for split in ['strict','val']+(['repeat'] if repeat else []):
        files.extend(k+'_'+split for k in ('predictions','summary','services','coverage','intervals','errors','changes'))
        if split!='val':files.append('folds_'+split)
    with zipfile.ZipFile(dest/'avito_08_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for key in files:
            filename=dest/(key+'.csv')
            if key.startswith('changes_') and not filename.exists():continue
            z.write(filename,filename.name)

def run(path,source=None,dest='outputs/experiment_08',repeat=True):
    dest=Path(dest)
    if source is None:
        source=dest.parent/'experiment_07'/'avito_07_results.zip'
        M.run(path,source.parent,repeat=repeat)
    with threadpool_limits(limits=1):
        chats,y,templates=L.train_data(path)
        d=Inputs(M.Events(L.Matrix(chats)))
        tr,oof=evaluate(d,y,templates,source,dest,'strict',L.SEED)
        if repeat:evaluate(d,y,templates,source,dest,'repeat',M.REPEAT)
        deploy(d,y,tr,oof,path,source,dest)
        package(dest,repeat)




