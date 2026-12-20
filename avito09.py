"""Experiment O. Out-of-fold Recovery and Rejection for the Services vertical."""
from __future__ import annotations
import csv
import io
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M

NONE=L.NONE
FOCUS='Services'
COLS=('chat_id','vertical','fold','M','best','second','threshold','gate','score','second_score')

def partitions(chats,y,templates,seed):
    use=np.array([i for i,c in enumerate(chats) if c.template not in templates])
    parts=[held for _,held in L.folds(chats,y,use,5,seed,True)]
    assert np.array_equal(np.sort(np.concatenate(parts)),use)
    assert sum(len({chats[i].template for i in p}) for p in parts)==len({chats[i].template for i in use})
    return parts

def masked(y,ids):
    selected=np.full(len(y),None,object)
    selected[ids]=y[ids]
    return selected

def honest_pairs(events,y,parts,notify=None):
    """M trained on three folds predicts the two others. Each outer validation fold
    and the block on which O learns errors are both excluded from that fit.
    Shared first-stage fits only depend on their own training blocks.
    """
    f=events.f
    universe=tuple(range(5))
    def join(blocks):
        return np.sort(np.concatenate([parts[i] for i in blocks]))
    def complement(blocks):
        return tuple(i for i in universe if i not in blocks)
    def base(blocks):
        fit=join(blocks)
        held=join(complement(blocks))
        pos,scores=L.base_predict(f,masked(y,fit),fit,f,held)
        assert np.array_equal(pos,f.positions(held))
        full=np.full((len(f.names),3),np.nan)
        full[pos]=scores
        return full
    cache={}
    result={}
    for omit in combinations(universe,2):
        train=complement(omit)
        tr=join(train)
        va=join(omit)
        yfit=masked(y,tr)
        stacked=np.full((len(f.names),3),np.nan)
        for pair in combinations(train,2):
            if pair not in cache:cache[pair]=base(pair)
            third,=[k for k in train if k not in pair]
            ids=f.positions(parts[third])
            assert np.isnan(stacked[ids]).all()
            stacked[ids]=cache[pair][ids]
        a,b=f.positions(tr),f.positions(va)
        assert np.isfinite(stacked[a]).all() and np.isnan(stacked[b]).all()
        outside=base(train)[b]
        pred,_=M.predict(M.Block(events,tr,a,stacked[a]),yfit,
                         M.Block(events,va,b,outside),0,False)
        # Keep only features available before seeing the target.
        result[omit]=[{k:r[k] for k in COLS} for r in pred]
        if notify is not None:notify(omit,result[omit])
        print('Inner M held',omit,len(pred),flush=True)
    return result

def train_records(chats,parts,records,outer):
    rows=[]
    expected=set()
    for other in range(len(parts)):
        if outer==other:continue
        pair=tuple(sorted((other,outer)))
        in_pair={chats[i].uid for j in pair for i in parts[j]}
        block=records[pair]
        assert len(block)==len(in_pair) and {r['chat_id'] for r in block}==in_pair
        keep={chats[i].uid for i in parts[other]}
        expected.update(keep)
        rows.extend(r for r in block if r['chat_id'] in keep)
    assert len(rows)==len(expected) and {r['chat_id'] for r in rows}==expected
    assert expected.isdisjoint(chats[i].uid for i in parts[outer])
    return rows

# Context of the candidate, including non-adjacent questions and changes of topic.
from scipy import sparse as sp
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
import avito08 as N

def rx(pattern):
    return re.compile(pattern,re.I)

SELL=rx(r'\b(?:выкуп\w*|скуп\w*|принимаете|покупаете|заберете|купите|сда[мть]\w*|дадите|продам|продаю|продать|оцените|отдаю|за сколько (?:возьмете|купите|заберете)|по чем берете|на разбор)\b')
BUY=rx(r'\b(?:купим|куплю|заберу|принимаем|готовы? (?:купить|забрать|дать|взять)|скуп\w*|выкуп\w*|по чем отда\w+|продать|отдать|покупаем|предложить можем)\b')
ASK_PRICE=rx(r'(?:за сколько|почем|скольк\w*.{0,15}(?:хот|готов|видите|отда|предлаг|рассчит|планир|дал[аи]|оцен)|(?:сумм|цен|стоимост|бюджет|предложен|ставк)\w*.{0,25}(?:ваш|вас|вы|нуж|план|хот|оцен|видите|интерес|устро|сами|жел|располаг|рассмат)|(?:ваш|како|назов|желаем|дайте|устро|видите|озвуч|адекват|крайн|приемлем)\w*.{0,16}(?:сумм|стоимост|бюджет|цен|ставк|предложен)|предлагайте|на сколько рассчитыва|на (?:что|какую сумму) рассчитыва|бюджет|цен[ау]\s*\?|ваш минимум|сколько за|по деньгам)')
DETAIL=rx(r'фот[оку]|снимк|скиньте|пришли|характерист|комплектац|комплект|пробег|описа[нт]|документ|дефект|на учете|владельц|состоян|собствен|в профил|участк|поврежд|дтп|осмотр|коробк|оригинал|процессор|памят')
PREF=rx(r'\b(?:желаем\w*|потолок|край\w*|ориентир\w*|хотел\w*|хочу|хотим|минимум|максимум|предел\w*|готов\w*|хватит|давай\w*|оценива\w*|рассчит\w*|рассмотр\w*|бюджет\w*|предлагаю|потяну|соглас\w*|заплачу|лучше|нужн\w*|надеял\w*|думал\w*|решил\w*|есть только|всего|улож\w*|не (?:выше|ниже|более|дороже|меньше)|на рук\w*)\b')
ACTION=rx(r'\b(?:можн\w*|може\w*|смож\w*|возьм\w*|забер\w*|сдела\w*|договор\w*|согла\w*|предлож\w*|отда\w*|приед\w*|забра\w*|готов\w*|устро\w*|сойде\w*|выйде\w*|получи\w*|хватит|торг\w*|уступ\w*|улож\w*|возможн\w*|рассмотр\w*|подойде\w*|пойдет|интересн\w*|реальн\w*|давай\w*|выполн\w*)\b')
YOU=rx(r'\b(?:[а-я]{3,}(?:ете|ите|ешь|ишь)|можно|возможно|реально|согласны|интересно|готовы|сойдемся|договоримся)\b')
AIM=rx(r'\b(?:за|на|по|до|в районе|порядка|около|в пределах|примерно|под|хочу|хотим|нужно|надо|имею|отдам|окончательно|даю|лучше|не выше|не ниже|только|готов|дам|цена|цену|сумм[ау]|оплата|бюджет|стоимость|максимум|минимум|минималка|есть|за все|тысяч|рублей)\s*[:=\-]?\s*$')
SETTLED=rx(r'\b(?:уже|наш[ле]\w*|заказал\w*|сторгов\w*|договорил\w*|закрыл\w*|получил\w*|успел\w*|в итоге|заплатил\w*|решили|спасибо|не актуал\w*|вариант\w* есть)\b')
ALT=rx(r'\b(?:друг\w*|предлагал\w*|предлагают|предложил\w*|говорят|дали|дают|берут|просил\w*|просят|считали|выставлял\w*|конкурент\w*|коллег\w*|дешевле|на рынке|у (?:нас|них)|там|везде|в фирме|другом|покупал\w*|купил\w*|брал\w*|раньше)\b')
CHECK=rx(r'сколько сто|какая стоимост|это (?:за|с |все|вместе|цена)|что вход|у вас|указан|на сайте|написан|в объявлен|актуальн|правильно|так и есть|за что|тариф|получается|верно|ваша цена|подскажите|уточнить')
OBJECTION=rx(r'дорог|слишком|не (?:интерес|потян|устраив|подход|укладыва|готов|смог|возьм|соглас|надо|реальн|буду)|маловато|мало\b|дешево|перебор|многовато|не вариант|завышен')
COUNTER=rx(r'^(?:нет\b|не\b|давай|да\b|могу|неа|ок\b|хорошо|понял|соглас|извините|дорого|мало|к сожалению|дешево|спасибо|нет уж|торг|только|готов|без проблем|даже|минимум|за столько|вряд|максимум|откаж|ниже|дороже)|предложен|не (?:мог|смож|получ|готов)|за так|такие деньги|надума|сумм|скидк|реально по цен')
QUANTITY=rx(r'размер|количеств|площад|сколько (?:шт|лет|метр|кг|людей|чел|мест|вас|дн|дней|час|гост)|какое (?:время|число)|длина|ширина|высота|уровень|этаж|мощност|вес|пробег|какого (?:года|числа)|во сколько|когда|на когда|врем[яе]|какая дата|объем|метраж|возраст|месяц|километр|памят')
NONPRICE=rx(r'^\s*(?:[°%:]|[xх×*]\s*\d|(?:человек\w*|чел|мест\w*|гост\w*|час\w*|минут\w*|дн\w*|день|лет|год\w*|числ\w*|кг|гр|л|тн|тонн\w*|единиц\w*|штук\w*|шт|комнат\w*|этаж\w*|кв|м[²³23]?|км|мм|см|метр\w*|куб\w*|гб|gb|герц|вт|квт)\b)')
FEE=rx(r'залог|взнос|переплат|депозит|аванс|комисс|доплат|скидк|уступк|штраф|сверху|снизить на|скинуть|вычет|предоплат|задаток|за доставк|доход|кредит|займ|долг|зарплат|перевод|рассрочк')
RATE=rx(r'(?:/|за |на |в |кажд\w* )\s*(?:(?:1|од\w+)\s+)?(?:кв|м[²2]|метр|штук|км|час|месяц|день|сутк|смен|чел|гост|единиц|слайд|шт|фото|рейс|раз\b|пару|выход|грамм|тонн|позиц|кг)')
MONEY=rx(r'(?:тыс\w*|тыщ\w*|руб\w*|миллион\w*|млн|лям\w*|[ркkт]|[₽$€])\.?$')
BREAK=rx(r'[!?;\n]|(?<!\d)[,.]|[,.](?!\d)|\b(?:но|однако|а|хотя|зато)\b')
NUMBER=rx(r'\d+(?:[.,]\d+)*')
def hit(rx0,text):
    return bool(rx0.search(text))

def amount(text):
    matches=L.mentions(text,None)
    return matches[0]['value'] if matches else 0.

def compare(value,others):
    ratios=[v/value for v in others if v and value]
    normalized=[x/1000 if x>100 else x*1000 if x<.01 else x for x in ratios]
    return [1 in normalized,any(.45<=q<1 for q in normalized),any(1<q<=2.2 for q in normalized),
            any(.1<=q<=10 for q in normalized),bool(ratios)]

def stems(prefix,text):
    return [prefix+t[:5] for t in re.findall(r'[а-яa-z]+',text)]

class TextView:
    """One unlabelled representation per (chat, literal amount)."""
    def __init__(self,chat):
        self.chat=chat
        self.msg=[L.MASK.sub(' ',s).lower().replace('ё','е').strip() for _,s in chat.turns]
        self.sellers=[i for i,(r,_) in enumerate(chat.turns) if r and self.msg[i]]
        self.buyers=[i for i,(r,_) in enumerate(chat.turns) if not r and self.msg[i]]
        self.buyer=' '.join(self.msg[i] for i in self.buyers)
        self.seller=' '.join(self.msg[i] for i in self.sellers)
        self.numbers=[[m['value'] for m in L.mentions(s,None) if m['value']] for s in self.msg]
        self.sale=hit(SELL,self.buyer) or hit(BUY,self.seller)
        self.spec=hit(DETAIL,self.buyer+' '+self.seller)
        self.ask=hit(ASK_PRICE,self.seller)
        self.n=sum(len(self.numbers[i]) for i in self.buyers)

    def occurrence(self,i,left,name,right):
        earlier=[j for j in self.sellers if j<i]
        later=[j for j in self.sellers if j>i]
        last=[j for j in self.buyers if j<i]
        next_b=[j for j in self.buyers if j>i]
        prev=self.msg[earlier[-1]][-220:] if earlier else ''
        reply=self.msg[later[0]][:220] if later else ''
        before=self.msg[last[-1]][-110:] if last else ''
        after=self.msg[next_b[0]][:110] if next_b else ''
        recent=' '.join(self.msg[j] for j in earlier[-4:])[-640:]
        following=' '.join(self.msg[j] for j in later[:3])[:420]
        ask=hit(ASK_PRICE,prev)
        remote=hit(ASK_PRICE,recent) and not ask
        previous_money=hit(M.MONEY_CONTEXT,prev)
        response=hit(COUNTER,reply)
        spec=hit(QUANTITY,prev)
        short=len((left+right).strip(' .!,?-₽'))<9
        l=BREAK.split(left[-115:])[-1].strip()
        r=BREAK.split(right[:115],1)[0].strip()
        clause=NUMBER.split(l)[-1]+' @ '+NUMBER.split(r)[0]
        near=left[-48:]+' @ '+right[:48]
        local=(before+' ' if short and last and (not earlier or last[-1]>earlier[-1]) else '')+near
        own=hit(PREF,clause)
        link=hit(AIM,left)
        action=hit(ACTION,clause)
        addressed=hit(YOU,clause) or hit(YOU,after[:55])
        settled=hit(SETTLED,local)
        quoted=hit(ALT,local)
        deny=hit(OBJECTION,clause)
        query=hit(CHECK,near)
        unit=hit(NONPRICE,right)
        rate=hit(RATE,near)
        fee=hit(FEE,clause)
        fee_ask=hit(FEE,prev)
        money=hit(MONEY,name)
        value=amount(name)
        pre=compare(value,[v for j in earlier[-4:] for v in self.numbers[j]])
        post=compare(value,[v for j in later[:3] for v in self.numbers[j]])
        reply_action=hit(COUNTER,following) or hit(OBJECTION,following)
        previous_offer=hit(PREF,before) or hit(ACTION,before)
        proposed=own or action or link or (short and (ask or remote))
        explicit=money or (value>=100 and value%10==0)
        bilateral=(pre[1] or pre[2] or post[1] or post[2])
        strength=2*int(own)+link+action+money+int(short and (ask or remote))-2*int(unit)-fee-deny
        # Include both direct and indirect responses to price questions. A user
        # may supply technical details or photos between the question and amount.
        vars0=[own,link,action,addressed,settled,quoted,deny,query,unit,rate,fee,fee_ask,money,
               short,ask,remote,self.ask,self.sale,self.spec,spec,previous_money,response,reply_action,
               bilateral,previous_offer,explicit,proposed,hit(SELL,clause),hit(BUY,prev),hit(BUY,reply),
               hit(DETAIL,prev),hit(DETAIL,reply),hit(DETAIL,near),hit(QUANTITY,near),
               hit(PREF,before),hit(PREF,after),hit(ACTION,after),hit(ALT,after),
               hit(OBJECTION,before),hit(OBJECTION,after),hit(SETTLED,after),hit(CHECK,after),
               hit(ASK_PRICE,reply),'?' in right[:25],'?' in prev,'?' in reply,
               i==0,i==len(self.msg)-1,not earlier,not later,not value,value>0 and value<100,
               value>=100,value>0 and value%100==0,1900<=value<=2035,
               bool(re.search(r'\d\s*(?:-|/|:|х|x|×)\s*$',left)),
               bool(re.match(r'\s*(?:-|/|:|х|x|×)\s*\d',right)),
               bool(re.search(r'\b(?:за|по|до)\s*$',l)),hit(NUMBER,r),hit(NUMBER,l),
               bool(re.search(r'\b(?:цена|сумма|бюджет|стоимость|оплата)\s*[:=]?\s*$',l)),
               bool(re.search(r'\b(?:на|от|в|с)\s*$',l)),
               bool(re.search(r'за все|за весь|итого|за работу|вместе|в сумме|под ключ|полностью|со всем',near))]
        cross=[short and ask,short and remote,short and self.ask,
               short and spec,short and fee_ask,short and previous_offer,short and bilateral,
               short and response,self.sale and self.ask,self.sale and self.spec,
               self.sale and proposed,self.sale and (settled or quoted),
               self.sale and (ask or remote) and response,proposed and response,explicit and response,
               addressed and explicit,addressed and link,proposed and not unit,
               proposed and not (quoted or deny or settled),own and bilateral,own and money,
               bilateral and not pre[0],bilateral and response,query and pre[0],
               pre[0] and not own,pre[0] and deny,post[0] and not pre[0],settled and quoted,
               deny and not action,fee and not action,rate and money,unit and not money,
               not self.sale and not proposed and not money,previous_money and not spec and short,
               short and self.sale and self.spec,quoted and not own,quoted and bilateral,
               explicit and not fee and not spec,remote and explicit,own and not (unit or fee),
               (link or addressed) and (hit(OBJECTION,before) or hit(OBJECTION,reply))]
        values=vars0+cross+pre+post
        words=stems('left_',l[-46:])+stems('right_',r[:46])+stems('seller_',prev[-80:])
        words+=stems('reply_',reply[:85])+stems('buyer_',before[-47:])+stems('later_',after[:47])
        return strength,values,words

    def get(self,raw):
        target=raw.lower().replace('ё','е')
        pattern=re.compile((r'(?<!\d)' if target[0].isdigit() else '')+re.escape(target)+
                           (r'(?!\d)' if target[-1].isdigit() else ''))
        hits=[]
        for i in self.buyers:
            s=self.msg[i]
            for match in pattern.finditer(s):
                hits.append(self.occurrence(i,s[:match.start()],target,s[match.end():]))
        if not hits:
            # Source offsets come from unmodified buyer text, before masking.
            for i,(role,s) in enumerate(self.chat.turns):
                if not role and raw in s:
                    a=s.index(raw)
                    hits.append(self.occurrence(i,L.clean(s[:a]),target,L.clean(s[a+len(raw):])))
                    break
        assert hits
        winner=max(hits,key=lambda item:item[0])
        x=np.array(winner[1],np.float32)
        pooled=np.max(np.asarray([h[1][:32] for h in hits]),axis=0)
        length=[np.log1p(len(hits)),np.log1p(len(self.msg))/4,np.log1p(self.n)/3,
                np.log1p(len(self.buyer))/8,np.log1p(len(self.seller))/8]
        return np.asarray([*x,*(pooled-x[:32]),*length],np.float32),' '.join(winner[2])

# The two experts use separate examples, targets and fits. An accepted amount
# can be a wrong string for a real offer. It is not evidence of a price-free chat.
R_CUT=.40
J_CUT=.60
METHODS=('M','N','Rank','Recovery','Rejection','Tree','Blend','O')
ARCHIVE_COLUMNS=COLS+('N','Rank')

def archive_rows(source,split):
    def parse(stream):
        results={}
        for raw in csv.DictReader(stream):
            row={k:raw[k] for k in ARCHIVE_COLUMNS}
            for field in ('threshold','score','second_score','gate'):
                row[field]=float(row[field])
            row['fold']=int(row['fold'])
            assert row['chat_id'] not in results
            assert row['M']==(row['best'] if row['score']>=row['threshold'] else NONE)
            assert (row['Rank']==NONE)==(row['M']==NONE)
            results[row['chat_id']]=row
        return results
    member='predictions_'+split+'.csv'
    if Path(source).is_dir():
        with (Path(source)/member).open(encoding='utf8',newline='') as stream:
            return parse(stream)
    with zipfile.ZipFile(source) as z,io.TextIOWrapper(z.open(member),encoding='utf-8-sig',newline='') as stream:
        return parse(stream)

def logodds(x):
    return logit(np.clip(x,.001,.999))

class Representations:
    """Memoize only unlabelled text features, never the predictions or decisions."""
    def __init__(self,chats):
        self.lookup={c.uid:c for c in chats}
        assert len(self.lookup)==len(chats)
        self.cache={}

    def get(self,row):
        key=(row['chat_id'],row['best'])
        if key not in self.cache:
            c=self.lookup[key[0]]
            assert c.v==row['vertical'] and key[1]!=NONE
            self.cache[key]=TextView(c).get(key[1])
        return self.cache[key]

def to_matrix(view,rows):
    text,words=zip(*(view.get(r) for r in rows))
    x=np.stack(text)
    cat=np.asarray([[r['vertical']==v for v in L.CATS] for r in rows],np.float32)
    p,q,g,cut=np.asarray([[r['score'],r['second_score'],r['gate'],r['threshold']] for r in rows]).T
    borders=np.asarray([[r['second']!=NONE,
               r['second']!=NONE and (r['best'].startswith(r['second']) or r['second'].startswith(r['best'])),
               r['second']!=NONE and NUMBER.findall(r['best'])==NUMBER.findall(r['second'])]
              for r in rows])
    scores=np.column_stack([p,q,g,p+q,g-p,p-q,p/np.maximum(.001,p+q),p-cut,
            logodds(p)*.42,logodds(g)*.42,logodds(p+q)*.32,
            logodds(q)*.22,logodds(g-p)*.22,borders])
    shared=np.column_stack([cat*1.8,scores,cat*logodds(p)[:,None]*.36,cat*logodds(g)[:,None]*.36])
    # Modest vertical-specific deviations from the shared context coefficients.
    context=np.column_stack([x,.58*x[:,:35]*cat[:,3:4]])
    return shared,context,L.hashed(words,'words'),p,g

def corrected_logit(train,test,y,offset,other,weights,penalty):
    """Penalized logistic regression with an offset for the base model's confidence."""
    assert len(y)==train.shape[0] and len(np.unique(y))==2
    def loss(w):
        z=offset+train@w[:-1]+w[-1]
        grad=weights*(expit(z)-y)
        value=weights@(np.logaddexp(0.,z)-y*z)+.5*penalty*(w[:-1]@w[:-1])
        return value,np.r_[train.T@grad+penalty*w[:-1],grad.sum()]
    result=minimize(loss,np.zeros(train.shape[1]+1),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=120,maxcor=8,ftol=1e-8))
    if not result.success and result.status!=1:raise RuntimeError(result.message)
    return expit(other+test@result.x[:-1]+result.x[-1])

def fit_expert(view,tr,labels,ev,va,recover):
    assert all((r['M']==NONE)==recover and r['best']!=NONE for r in tr+va)
    if not va:return np.empty((0,3))
    truth=np.asarray([labels[r['chat_id']] for r in tr],object)
    assert all(t and t.strip() for t in truth)
    y=(truth==np.asarray([r['best'] for r in tr]) if recover else truth==NONE).astype(float)
    a,x,w,p,g=to_matrix(view,tr)
    b,z,h,q,k=to_matrix(ev,va)
    u,v=L.tfidf(w,h)
    weights=np.where(a[:,3]>0,1.,.62)
    off=logodds(p) if recover else -logodds(g)
    pred_off=logodds(q) if recover else -logodds(k)
    def design(s,t,lex):
        return sp.hstack([sp.csr_matrix(s),sp.csr_matrix(.8*t),lex*2.5],format='csr',dtype=np.float64)
    lr=corrected_logit(design(a,x,u),design(b,z,v),y,off,pred_off,weights,18.)
    tree=HistGradientBoostingClassifier(max_iter=78,max_leaf_nodes=6,min_samples_leaf=32,
           learning_rate=.075,l2_regularization=5.,early_stopping=False,random_state=L.SEED)
    tree.fit(np.column_stack([a,x]),y,sample_weight=weights)
    nonlinear=tree.predict_proba(np.column_stack([b,z]))[:,1]
    return np.column_stack([.65*lr+.35*nonlinear,lr,nonlinear])

def eligible(rows,recover):
    return [r for r in rows if r['best']!=NONE and (r['M']==NONE)==recover]

def decide(row):
    row.update(Recovery=row['Rank'],Rejection=row['Rank'],Tree=row['Rank'],Blend=row['Rank'],
               O=row['Rank'],action='keep')
    if row['vertical']!=FOCUS:return
    if row['best']!=NONE:
        for name,field in [('Tree','tree_head'),('Blend','blend_head')]:
            if row['M']==NONE and row[field]>=R_CUT:row[name]=row['best']
            if row['M']!=NONE and row[field]>=J_CUT:row[name]=NONE
    if row['best']==NONE:
        row['action']='no_candidate'
    elif row['M']==NONE and row['p_recover']>=R_CUT:
        row.update(Recovery=row['best'],O=row['best'],action='recover')
    elif row['M']!=NONE and row['p_reject']>=J_CUT:
        row.update(Rejection=NONE,O=NONE,action='reject')
    elif row['M']!=row['Rank']:
        row['action']='rerank'

def predict(view,train,labels,ev,held):
    fit_ids={r['chat_id'] for r in train}
    assert len(train)==len(fit_ids) and fit_ids==set(labels)
    assert fit_ids.isdisjoint(r['chat_id'] for r in held)
    result=[{**{k:r[k] for k in ARCHIVE_COLUMNS},'p_recover':'','p_reject':'',
             'blend_head':'','tree_head':''} for r in held]
    focus=[r for r in result if r['vertical']==FOCUS]
    for recover in (True,False):
        tr=eligible(train,recover)
        va=eligible(focus,recover)
        scores=fit_expert(view,tr,labels,ev,va,recover)
        for row,(p,lr,tree) in zip(va,scores,strict=True):
            row['p_recover' if recover else 'p_reject']=float(lr)
            row['blend_head']=float(p)
            row['tree_head']=float(tree)
    for r in result:decide(r)
    return result

def check(rows,chats):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    for r,c in zip(rows,chats,strict=True):
        assert (r['chat_id'],r['vertical'])==(c.uid,c.v)
        for key in METHODS:
            t=r[key]
            assert t in (r['best'],r['second'],NONE) and t and t==t.strip()
            assert t==NONE or any(not side and t in text for side,text in c.turns)
        if c.v!=FOCUS:assert r['O']==r['M']
        if r['action']=='recover':assert r['M']==NONE and r['O']==r['best']!=NONE
        if r['action']=='reject':assert r['M']!=NONE and r['O']==NONE
        if c.v==FOCUS and r['best']!=NONE:
            assert (r['p_recover']=='')!=(r['p_reject']=='')
            assert 0<=float(r['p_recover'] if r['M']==NONE else r['p_reject'])<=1

def attach(rows,truth):
    for r,t in zip(rows,truth,strict=True):
        r['target']=t
        r['missed_leader']=int(t==r['best']!=NONE and r['M']==NONE)
        for name in ('M','N','O'):
            ans=r[name]
            r['error_'+name]='ok' if t==ans else 'extra' if t==NONE else 'missed' if ans==NONE else 'wrong'

# Diagnostics run after scoring. No lists of errors enter the estimator.
def diagnostics(rows):
    options=[r for r in rows if r['M']==NONE and r['best']!=NONE]
    bins=[]
    for low,high in [(0.,.1),(.1,.2),(.2,.25),(.25,.3),(.3,1.01)]:
        part=[r for r in options if low<=r['score']<high]
        bins.append(dict(lower=low,upper=high,n=len(part),
             exact_leaders=sum(r['missed_leader'] for r in part),
             true_none=sum(r['target']==NONE for r in part),
             restored=sum(r['missed_leader'] and r['O']==r['target'] for r in part)))
    return bins

def summarize_actions(service):
    info=[]
    for name in ('recover','reject','rerank'):
        chosen=[r for r in service if r['action']==name]
        info.append(dict(action=name,n=len(chosen),
            corrected=sum(r['error_M']!='ok' and r['error_O']=='ok' for r in chosen),
            lost=sum(r['error_M']=='ok' and r['error_O']!='ok' for r in chosen),
            stayed_wrong=sum(r['error_M']!='ok' and r['error_O']!='ok' for r in chosen)))
    return info

def report(rows,chats,dest,name):
    stats=L.performance(rows,METHODS)
    service=[r for r in rows if r['vertical']==FOCUS]
    intervals=[]
    for reference in ('M','N','Rank'):
        # Template-level paired resampling on the same dialogues in both arms.
        base=[dict(chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],
                   L=r[reference],M=r['O']) for r in rows]
        for entry in M.paired(base,chats):
            intervals.append(dict(baseline=reference,**entry))
    byname={'predictions':rows,'services':service,'summary':stats,'intervals':intervals,
            'missed_leaders':[r for r in service if r['missed_leader']],
            'changes':[r for r in service if r['M']!=r['O']],
            'errors':[r for r in service if r['error_O']!='ok'],
            'actions':summarize_actions(service),'bins':diagnostics(service)}
    for key,part in byname.items():L.save(dest,key+'_'+name,part)
    for v in [FOCUS,'Macro']:
        print(name,v,[(r['model'],round(r['F1'],6)) for r in stats if r['vertical']==v],flush=True)
    print('Actions',byname['actions'],flush=True)

def evaluate(view,chats,y,parts,inner,source,dest,name):
    archive=archive_rows(source,name)
    assert set(archive)=={chats[i].uid for part in parts for i in part}
    rows=[];order=[];blocks=[]
    for k,held in enumerate(parts):
        labels={chats[i].uid:y[i] for j,block in enumerate(parts) if j!=k for i in block}
        validation=[chats[i] for i in held]
        latest=[archive[c.uid] for c in validation]
        if not all(r['fold']==k+1 for r in latest):
            raise ValueError('M/N archive and current scikit-learn folds disagree. Rebuild the archive.')
        train=train_records(chats,parts,inner,k)
        results=predict(view,train,labels,view,latest)
        check(results,validation)
        attach(results,y[held])
        blocks.extend(dict(fold=k+1,**s) for s in L.performance(results,METHODS))
        rows.extend(results);order.extend(validation)
        print(name,'fold',k+1,'decisions',Counter(r['action'] for r in results if r['vertical']==FOCUS),flush=True)
    assert len(rows)==len(archive)==len({r['chat_id'] for r in rows})
    L.save(dest,'folds_'+name,blocks)
    report(rows,order,dest,name)
    # These first-stage OOF predictions may now be used for the final fit for test.
    return [{k:r[k] for k in COLS} for r in rows]

def deploy(view,chats,y,templates,train,path,source,dest):
    labels={c.uid:y[i] for i,c in enumerate(chats) if c.template not in templates}
    for name in ('test','val'):
        held=[]
        for r in L.read_rows(path,name):
            r.pop('target',None)
            held.append(L.dialog(r))
        archive=archive_rows(source,name)
        assert {c.uid for c in held}==set(archive) and all(r['fold']==0 for r in archive.values())
        rows=predict(view,train,labels,Representations(held),[archive[c.uid] for c in held])
        check(rows,held)
        if name=='test':
            L.save(dest,'predictions_test',rows)
            L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['O']) for r in rows],held,dest)
        else:
            truth={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
            attach(rows,[truth[c.uid] for c in held])
            report(rows,held,dest,name)

def package(dest,repeat):
    with (dest/'predictions_test.csv').open(encoding='utf8',newline='') as stream:
        companion=[dict(chat_id=r['chat_id'],target_price=r['Recovery']) for r in csv.DictReader(stream)]
    assert len(companion)==3349 and all(r['target_price'] for r in companion)
    L.save(dest,'answer_recovery',companion)
    files=['answer','answer_recovery','predictions_test']
    for split in ['strict','val']+(['repeat'] if repeat else []):
        files.extend(k+'_'+split for k in ('predictions','summary','services','intervals',
                                           'missed_leaders','changes','errors','actions','bins'))
        if split!='val':files.append('folds_'+split)
    with zipfile.ZipFile(dest/'avito_09_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for key in files:
            filename=dest/(key+'.csv')
            if not filename.exists() and key.startswith('changes_'):continue
            z.write(filename,filename.name)

def run(path,source=None,dest='outputs/experiment_09',repeat=True):
    dest=Path(dest)
    if source is None:
        from avito08 import run as run_previous
        source=dest/'baselines'/'experiment_08'/'avito_08_results.zip'
        run_previous(path,None,source.parent,repeat=repeat)
    with threadpool_limits(limits=1):
        chats,y,templates=L.train_data(path)
        view=Representations(chats)
        blocks=[('strict',L.SEED)]+([('repeat',M.REPEAT)] if repeat else [])
        groups={name:partitions(chats,y,templates,seed) for name,seed in blocks}
        for name,_ in blocks:
            checks=archive_rows(source,name)
            if not all(checks[chats[i].uid]['fold']==k+1 for k,part in enumerate(groups[name]) for i in part):
                raise ValueError('Incompatible folds. Rebuild the M/N archive in this environment.')
        events=M.Events(L.Matrix(chats))
        for name,seed in blocks:
            parts=groups[name]
            records=honest_pairs(events,y,parts)
            oof=evaluate(view,chats,y,parts,records,source,dest,name)
            if name=='strict':train=oof
            del records
        del events
        deploy(view,chats,y,templates,train,path,source,dest)
        package(dest,repeat)




