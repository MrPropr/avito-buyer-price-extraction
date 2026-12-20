"""Experiment 07. Budget detection, latent price mentions, soft experts and hard examples."""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import avito06 as L

REPEAT = 17401
NONE = L.NONE
METHODS = ('L','M1','M12','M123','M_core','M')
# Each pattern describes a semantic class, never a specific amount or conversation.
LIMIT = re.compile(r'бюдж|предел|потолок|рассчитыва|ориентир|улож|впиш|максим|не дороже|сверх|готов.{0,9}плат|по карману|денег|располаг|могу выдел|на руках|закладыва|залож|в идеале|хотел[аи]? бы|думал[аи]?\b')
WANT = re.compile(r'\b(?:я|мы|мне|нам|нас|хочу|хотим|хотел\w*|готов\w*|надо|желательн\w*|лучше|предлага\w*|жел[а-я]*|давайте|остановимся|минимум|минимал\w*|край\w*|хотя бы|ориентировочн\w*|примерно|предлож\w*)\b')
LINK = re.compile(r'\b(?:за|по|до|на|от|хочу|хотим|хотел[аи]?|лучше|надо|могу|есть|нужно|буду|в районе|минимум|в пределах|хотя бы|цен[аеу]|сумм[ауые]|оплат[ау]|примерно|выйдет|заплачу|желаем\w*|край|максимум|бюджет)\s*[=:\-]?\s*$')
SERVICE = re.compile(r'сможе|сдела|возьмет|отвез|выполн|перевез|собер|достав|устро|договор|реальн|сойдет|пойдет|сторгу|поед|возможн|полож|решим|соглас|выйде|получит|интересн|забер|готов|давай|прие[дз]|предлож|впис|приед|обсуд|по рукам|улож')
SELL = re.compile(r'прода[мють]|продат|отда[мю]|заберете|забирайте|дади[тш]|купите|возьмете|выкуп|скуп|принимае|оценит|даете|покупаете|по чем берете|взять|по чем возьмете')
PURCHASE = re.compile(r'купл[юи]|взя[лт]|брал|брали|было|обошл|покупа[лн]|отда[вл]|плати[лв]|стоил|обходил|получи[лв]|был[аио]? цен|получал|приобрет|продал|покупк|покупали|заказыва[лв]|дела[лв]|договорил|оплати|уже [а-я]+ли')
QUOTE = re.compile(r'предл[ао][гж](?:а[лю]|ил|ен)|говори[лт]|сказа|просят|наш[ле]|нашол|други|другом|уже (?:за|есть|наш)|договорил|сторгов|фирм|мастер[аы]? |забирают|у них|дешевле|считали|предложени[яей]|объявлен|указан|пиш[уе]т|написан|в магазин|на рынке|тариф|прайс|альтернатив|конкурент|за столько|по городу|вариант[ыа]? за|ваша цена|вы писали')
DENY = re.compile(r'не ?(?:по[дй]|могу|устраив|потян|готов|нужно|надо|интерес|соглас|выход|буд[уе]|возьм|хочу|смог|смож|сто[ия]|возможн|выгодн|пойдет)|дорого|дороговато|много\b|лишн|перебор|не реал|нереал|слишком|заоблач|откаж|мало\b|не хват|высок|дешев[оа]\b|завыш|космос|не вариант|спасибо[,. ]+нет')
CHECK = re.compile(r'что вход|какая стоим|что значит|получается|это (?:за|с |цена)|верно|правильно|имеете|у вас|почему|уточн|сколько сто|написано|актуальн|подтвер|точно |это вы|так и есть|подскажите|будет стоить')
ASK = re.compile(r'скольк[оа]|почем|цен[уаые]|бюдж|максимум|хотите|хотели|предложит|рассчитыва|по деньгам|сумм|готовы|желаем|видите|устроит|минимум|деньг|можете дать|планир|рассматрива|предлагай|ставк')
BUYER_ROLE = re.compile(r'выкуп|скуп|купл[юия]|купим|покупа[ею]|забер[уе]|возьм[еу]|можем дать|забрать|готов дать|прода[ете]|продат|отдать|отдаете|за сколько хотите|сколько хотите|оцен[ик]')
ANSWER = re.compile(r'не[т ,.]|мал[ао]|дорог|дешев|низк|много|давай|готов|только|миним|цен[ауе]|торг|уступ|бюдж|н[ие]же|скид|надума|край|соглас|к сожалению|невозмож|сможем|отказ|за эти|за так|не получ|от [0-9]|реально|нереал|сумм|руб|тыс|предлож|макси|понял|хорошо|спасибо')
ACCEPT = re.compile(r'^(?:да\b|ок\b|хорошо|соглас|ладно|можно|давай|по рукам|договор|приезж|могу|понял|готов|забирай|отлично|пишите|без проблем|бер[уе]|пойдет|устроит)')
RATE = re.compile(r'(?:[/\\]|за\s+|в\s+|на\s+|кажд\w* )\s*(?:(?:од\w+|1)\s*)?(?:час|км|метр|чел|шт|сут|день|смен|мин|мес|кв|м[²2]|единиц|пог|кг|тонн|выезд|рейс|точк|работ|позиц|пар[уы]|фот|слайд|гост|посад|заказ|занят|ночь|раз\b|мест|пассаж|достав|комплект|квадрат|погон)')
QUANTITY = re.compile(r'^\s*(?:[xх×*]\s*\d|[°%:]|(?:литр|тонн|час|минут|мест|кв|квадрат|кг|штук|шт|единиц|чел|гост|метр|соток|лист|дн|лет|месяц|сантиметр|комнат|окон|двер|слайд|пассажир|пар[ыау]|позиц|поддон|куб|км|кг|этаж|девуш|мес|год|вт\b|квт|гб|gb|mhz|см|мм|м[²2³3]?\b|раз|сут|числ|градус|го|ой|день|рубаш)\w*\b)')
SPEC = re.compile(r'количеств|сколько (?:вас|нужно|человек|лет|часов|мест|гостей|штук|метров)|размер|высот|длин|ширин|мощност|памят|модел|марк|площад|вес|объем|пробег|км\b|метраж|расстоян|грузопод|номер|год[ау]? |дата|время|во сколько|адрес|числа|этаж|человек|гость|телефон|диагональ|возраст|характеристик')
MONEY_CONTEXT = re.compile(r'цен[ауые]|бюдж|торг|стоимост|сумм|предлож|плат|платить|руб|тыс|дорог|дешев|скидк|сколько|для вас|скуп|выкуп|заб[еи]р|отда|взять|предлага|покуп|денег|деньг|по чем|почем')
FEE = re.compile(r'скидк|скин|уступк|доставк|предоплат|залог|сверху|комисси|взнос|доплат|под ключ|аванс|остаток|надбав|ремонт|расход|обмен|кредит|доход|займ|долг|дополнител|прибыл|оборот|выручк|зарплат|потрат|обойдется')
COMPUTER = re.compile(r'ноут|пк\b|компьют|процессор|видеокарт|видеопамят|ssd|игров|айфон|телефон|диск|видеочип|rtx|intel|монитор|памят|сборк|гб\b|iphone|акб\b|приставк|смартфон')
AUTO = re.compile(r'\b(?:авто|машин|разбор|резин|диск|дтп|двигател|мотор|шин|пробег|колес|кузов|комплект|аварийн|ходу|автомобил|ремонт|запчаст|владельц)')
DATE = re.compile(r'январ|феврал|март|апрел|ма[яй]\b|ию[лн]|август|сентябр|октябр|ноябр|декабр|числ[оае]|дат[уеа]|времен|время|завтра|сегодня|часов|выезд|свободн|записат|начал[ао]|во сколько')
CLAMP = re.compile(r'\b(?:не (?:дороже|больше|ниже|выше|более|меньше)|не (?:дам|дал бы) больше|до|не больше чем|как минимум|не дороже чем|хотя бы|хотим|хочу|лучше|соглас\w*|устроит|предлагаю|готов\w*|максимум|край|считаю|ставк[ау]|желаемая цена|оплата|заплачу|давай(?:те)?)\s*[:=–-]?\s*$')
CLUE = re.compile(r'^(?:\s*[?!,.]*\s*)(?:интересно|пойдет|можно|устроит|устроил|соглас|готов|забер|дадите|дорог|дешев|мало|много|реально|не|максимум|край|сдела|смож|предлож|за все|за всё|примерно|за работу|давайте|возьме|по рукам|подойдет|есть|цена|руб|одам|отда|итог|минимум|хотел|хочу|выйдет|предлаг|обсуд|ниже|больше|меньше|предлож|торг|за оба|ок\b)')
NUMBER = re.compile(r'\d+')
def has(rx,s):
    return bool(rx.search(s))

def role_features(buyer,seller):
    return [float(has(r,t)) for t in (buyer,seller) for r in
            (LIMIT,WANT,SERVICE,SELL,PURCHASE,QUOTE,DENY,CHECK,ASK,BUYER_ROLE,ANSWER,
             RATE,QUANTITY,SPEC,MONEY_CONTEXT,FEE,COMPUTER,AUTO,DATE,NUMBER)]

def ratio_features(value,others):
    # Compare only plausible scales, including colloquial references to thousands.
    if value <= 0:
        return [False]*7
    ratios=[x/value for x in others if x>0]
    near=[r for r in ratios if .33<=r<=3]
    loose=[q for r in ratios for q in (r/1000,r*1000) if .33<=q<=3]
    return [1 in near,1 in loose,any(1<q<=2 for q in near),any(.5<=q<1 for q in near),
            any(1<q<=2 for q in loose),any(.5<=q<1 for q in loose),bool(near or loose)]

def timeline(chat):
    text=[L.MASK.sub(lambda m:' '*len(m[0]),s).lower().replace('ё','е') for _,s in chat.turns]
    buyer,seller=[' '.join(t for (r,_),t in zip(chat.turns,text) if r==who) for who in (False,True)]
    context=role_features(buyer,seller)+[np.log1p(len(text))/4,np.log1p(len(buyer))/8,np.log1p(len(seller))/8]
    people=[r for r,_ in chat.turns]
    events=[]
    sellers={}
    for i,(r,s) in enumerate(zip(people,text)):
        if r:
            sellers[i]=[t['value'] for t in L.mentions(s,None) if t['value']]
            continue
        if not s.strip():continue
        joined=L.join_spans(s,chat.v)
        seen=set()
        for t in L.mentions(s,L.WRITTEN):
            a,b=t['a'],t['end']
            variants=[(a,k) for k in t['ends']]
            for k in t['ends']:
                variants.extend((u,w) for u,w,_ in joined if u<=a and w>=k and w-u>k-a)
                rent=L.MONTH.match(s,k) if chat.v=='Realty' else None
                if rent:variants.append((a,rent.end()))
            spans=[]
            for u,w in variants:
                if (u,w) in seen:continue
                name=chat.turns[i][1][u:w]
                if name and name==name.strip():
                    spans.append((name,i,u,w))
                    seen.add((u,w))
            if spans:events.append((i,t,spans))
    return context,events,(text,people,sellers,buyer,seller)

def event_features(k,events,info):
    text,people,sellers,buyer,seller=info
    i,t,spans=events[k]
    s=text[i]
    a,b,v=t['a'],t['end'],t['value']
    left,right=s[:a][-95:],s[b:][:95]
    def neighbor(role,forward):
        seq=range(i+1,len(text)) if forward else range(i-1,-1,-1)
        return next((j for j in seq if people[j]==role and text[j].strip()),None)
    back,ahead=neighbor(True,False),neighbor(True,True)
    prior,nxt=neighbor(False,False),neighbor(False,True)
    prev=text[back].strip()[-220:] if back is not None else ''
    reply=text[ahead].strip()[:190] if ahead is not None else ''
    last=text[prior].strip()[-95:] if prior is not None else ''
    later=text[nxt].strip()[:95] if nxt is not None else ''
    l=L.PHRASE.split(left)[-1].strip()
    r=L.PHRASE.split(right,1)[0].strip()
    clause=l+' @ '+r
    short=len((left+right).strip(' .-?!\n,'))<8
    near=left[-37:]+' @ '+right[:37]
    block=(last+' ' if short and prior is not None and (back is None or prior>back) else '')+near
    prevvals=[x for j in sellers if j<i for x in sellers[j]]
    q=ratio_features(v,prevvals)
    p=ratio_features(v,sellers.get(back,[]))
    response=ratio_features(v,sellers.get(ahead,[]))
    earlier=ratio_features(v,[u['value'] for j,u,_ in events[:k]])
    later_values=ratio_features(v,[u['value'] for j,u,_ in events[k+1:]])
    money=t['cash'] or t['factor']>1
    amount=bool(money or (v>=100 and v%10==0))
    unit=has(QUANTITY,right) or has(L.MEASURE,right)
    anchored=has(LINK,left) or has(CLUE,right)
    active=has(SERVICE,clause)
    budget=has(LIMIT,clause) or has(CLAMP,left)
    ask=has(ASK,prev)
    intent=has(WANT,clause)
    seller_price=has(MONEY_CONTEXT,prev)
    decline=has(DENY,reply)
    response_money=has(MONEY_CONTEXT,reply) or has(ANSWER,reply)
    trade=has(SELL,buyer) or has(BUYER_ROLE,seller)
    own=budget or intent or active
    rated=has(RATE,near)
    citation=has(QUOTE,block) or has(PURCHASE,block)
    rejected=has(DENY,near)
    spec=has(SPEC,prev) or unit or has(SPEC,clause)
    counter=p[2] or p[4] or response[2] or response[4]
    same=q[0] or q[1]
    data=q+p+response+earlier+later_values
    data += [short,unit,money,amount,v>0 and v%100==0,v>0 and v%1000==0,
        v>0 and v%5==0,v>=100,1000<=v<1000000,1900<=v<=2035,has(CLAMP,left),
        has(LINK,left),has(CLUE,right),bool(re.search(r'\b(?:по|за)\s*$',left)),
        bool(re.search(r'\bдо\s*$',left)),bool(re.search(r'в\s*$',left)) and v<25,
        bool(re.search(r'\b(?:от|с)\s*$',left)),t['upper'],t['lower'],
        t['upper'] and k>0 and v<events[k-1][1]['value'],t['lower'] and k+1<len(events) and v>events[k+1][1]['value'],
        len(spans)>1,len(events)>1,k==0,k==len(events)-1,k/max(len(events)-1,1),
        bool(prev),bool(reply),back==i-1,ahead==i+1,i==0,i==len(text)-1,
        '?' in right[:5],'?' in s,'?' in prev,'?' in reply,has(ACCEPT,reply),
        len(prev)<30,len(reply)<30,len(left)<3,len(right)<3,len(s)<30,
        bool(re.search(r'(?:[a-z]\s*|[a-zа-я]{2}\s*[-/])$',left)),
        bool(re.match(r'[a-z]|\s*[/×*хx:-]\s*\d',right)),
        bool(re.search(r'\d\s*[/×*хx:-]\s*$',left)),
        bool(re.search(r'\d',l)),bool(re.search(r'\d',r)),
        bool(re.search(L.FIX,near)),bool(re.search(L.FIX,later)),
        bool(re.search(r'на (?:что|какую)|бюдж|рассчит|выдел|в какую сумму|по деньгам',prev)),
        bool(re.search(r'плат|отда|взять|забр|продать|цену вид|хотите',prev)),
        bool(re.search(r'за (?:все|оба|комплект)|всего|за весь|в сумме|итог|целиком|полностью|общая|вместе|с работой',near)),
        bool(re.search(r'(?:плюс|минус|со скидк|[+\-])\s*$',left)),
        bool(re.search(r'если|можно|договор|соглас|улож|хотя бы|сойдет|хватит|готов|предлага|бы за',near)),
        bool(re.search(r'предложили|предлагают|предлагали|договорились|наш[ел]|купил|продал',block)),
        bool(re.search(r'уже |не актуал|поздно|спасибо|не надо|в итоге|отказал|наш[ле]',near+' '+later)),
        bool(re.search(r'\b(?:не|от|до|за|по|около|тысяч|рублей|тыщ)\s*$',left)),
        bool(re.search(r'^(?:\s*[.,]?\s*)(?:но|если|да\b|или|а\b|не |это |за )',right)),
        bool(re.search(r'(?:за сколько|сколько (?:дадите|хоч|стои)|отда[мт]|выкуп|покупает|продаю|скупк)',buyer)),
        bool(re.search(r'какой год|фото|состоян|куплю|заберу|осмотр|документ|на учете|забрать|скуп|выкуп',seller))]
    for obj in [clause,prev,reply]:
        data += [has(rx,obj) for rx in (LIMIT,WANT,SERVICE,SELL,PURCHASE,QUOTE,DENY,CHECK,ASK,BUYER_ROLE,
                                       ANSWER,RATE,SPEC,MONEY_CONTEXT,FEE,COMPUTER,AUTO,DATE,NUMBER)]
    for obj in [left[-42:],right[:42],last,later]:
        data += [has(rx,obj) for rx in (LIMIT,WANT,SERVICE,SELL,PURCHASE,QUOTE,DENY,CHECK,MONEY_CONTEXT,SPEC,FEE)]
    data += [short and ask,ask and amount,short and seller_price,short and has(SPEC,prev),
             rejected and same,rejected and counter,same and not own,same and has(CHECK,near),
             same and short,counter and anchored,counter and not same,own and anchored,
             trade and ask,decline and short,decline and amount,decline and not unit,
             short and response_money,amount and response_money,unit and not money,
             budget and not unit,budget and money,citation and not own,spec and not anchored,
             (has(DATE,near) or has(DATE,prev)) and 0<v<=31, t['upper'] and not unit,
             has(COMPUTER,near) and not money,has(FEE,near) and not active,
             has(SELL,near) and has(BUYER_ROLE,reply),rated and money,active and not unit,
             v>0 and v<100 and not money and not ask and not anchored]
    # Fractional membership allows e.g. a budget and a counter-offer to coexist.
    weights=[
        (2*budget+has(LIMIT,block)+has(LIMIT,prev)+intent)/5,
        (active+anchored+ask+counter+decline+has(ACCEPT,reply))/6,
        (2*citation+same+has(CHECK,block)+rejected)/5,
        (2*trade+has(SELL,block)+has(BUYER_ROLE,prev)+has(BUYER_ROLE,reply))/5,
        (2*rated+has(RATE,buyer)+has(RATE,prev))/4,
        (2*unit+spec+has(COMPUTER,near)+has(DATE,near))/5]
    core=[short,unit,money,amount,anchored,active,budget,ask,decline,response_money,
          own,citation,rejected,trade,has(CHECK,near),counter,same,t['upper'],k==len(events)-1]
    return data,weights,core

class Events:
    """Unlabelled features indexed by chat, mention and exact substring."""
    def __init__(self,f):
        self.f=f
        contexts=[];anchors=[];features=[];experts=[];core=[];link=[];indices=[];ends=[];offsets=[]
        index=0
        for j,chat in enumerate(f.chats):
            context,events,info=timeline(chat)
            contexts.append(context)
            lookup={f.names[k]:k for k in range(index,index+f.count[j])}
            index+=f.count[j]
            used=set()
            for k,(_,t,spans) in enumerate(events):
                d,w,c=event_features(k,events,info)
                features.append(d);experts.append(w);core.append(c)
                anchors.append(j)
                for name,i,a,b in spans:
                    used.add(name)
                    ix=lookup[name]
                    indices.append(ix)
                    offsets.append((i,a,b))
                    link.append(len(anchors)-1)
                    ends.append([a==t['a'],b==t['end'],b<t['end'],a<t['a'] or b>t['end'],
                                 b==t['end']-1 and chat.turns[i][1][b]=='.',
                                 len(name)/15,name.endswith('.'),name[-1].isdigit(),len(spans)>1])
            assert set(lookup)==used
        self.doc=np.asarray(contexts,np.float32)
        self.chat=np.asarray(anchors,int)
        self.x=np.asarray(features,np.float32)
        self.core=np.asarray(core,np.float32)
        self.weights=np.asarray(experts,np.float32)
        self.mention=np.asarray(link,int)
        self.candidate=np.asarray(indices,int)
        self.bound=np.asarray(ends,np.float32)
        self.offsets=np.asarray(offsets,int)
        assert np.array_equal(f.groups[self.candidate],self.chat[self.mention])
        print('M mentions',len(self.chat),'exact spans',len(self.mention),flush=True)

# Grouped learning. Multiple mentions may provide the same winning substring.
class Segments:
    def __init__(self,g):
        self.ids,self.starts,self.count,self.top=L.group_views(g)
        self.group=np.repeat(np.arange(len(self.ids)),self.count)

    def maximum(self,x):
        return np.maximum.reduceat(x,self.starts,axis=0)

    def sum(self,x):
        return np.add.reduceat(x,self.starts,axis=0)

    def probabilities(self,z,none=False):
        peak=self.maximum(z)
        if none:peak=np.maximum(0.,peak)
        e=np.exp(z-peak[self.group])
        denom=self.sum(e)
        if none:denom+=np.exp(-peak)
        return e/denom[self.group],peak+np.log(denom)

def fit_choice(x,group,gold,penalty,none=False,weights=None):
    """Negative log probability of any gold mention, with optional NONE of logit 0."""
    seg=Segments(group)
    positive=seg.maximum(gold)
    if not none:assert positive.all()
    wt=np.ones(len(positive)) if weights is None else weights
    assert wt.shape==positive.shape
    # Centre within choices in conditional fits. Identical context then cancels.
    bias=np.zeros(len(group))
    if none:
        x=np.column_stack([x,np.ones(len(group))])
        bias=-np.log(seg.count[seg.group])
    else:
        x=x-(seg.sum(x)/seg.count[:,None])[seg.group]
    matrix=sp.csr_matrix(x,dtype=np.float64)
    def objective(w):
        z=matrix@w+bias
        p,logz=seg.probabilities(z,none)
        # Empty positive set means NONE in the joint model.
        peak=seg.maximum(np.where(gold,z,-np.inf))
        peak[~positive]=0.
        numer=np.exp(np.where(gold,z-peak[seg.group],-np.inf))
        total=seg.sum(numer)
        total[~positive]=1.
        target=numer/total[seg.group]
        loss=(logz-peak-np.log(total))@wt+.5*penalty*(w@w)
        grad=matrix.T@((p-target)*wt[seg.group])+penalty*w
        return loss,grad
    result=minimize(objective,np.zeros(matrix.shape[1]),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=180,ftol=1e-8,maxcor=8))
    if not result.success and result.status!=1:raise RuntimeError(result.message)
    return result.x

def apply_choice(x,group,coef,none=False):
    seg=Segments(group)
    z=x@coef if not none else x@coef[:-1]+coef[-1]-np.log(seg.count[seg.group])
    return seg.probabilities(z,none)[0]

def subscores(raw):
    return np.column_stack([raw,L.clipped(raw)*.4,raw.mean(1),raw.std(1),L.clipped(raw.mean(1))*.45])

class Block:
    """Supervision is kept outside the feature constructor, also for the training part."""
    def __init__(self,e,rows,idx,probs):
        f=e.f
        assert np.array_equal(f.positions(rows),idx)
        assert np.all(np.diff(rows)>0)
        self.e=e
        self.rows=rows
        self.idx=idx
        self.probs=probs
        use=np.zeros(len(f.chats),bool)
        use[rows]=True
        self.anchors=a=np.flatnonzero(use[e.chat])
        self.spans=s=np.flatnonzero(use[e.chat[e.mention]])
        self.j=j=np.searchsorted(idx,e.candidate[s])
        self.seg=t=Segments(e.chat[a])
        self.word=w=Segments(e.mention[s])
        self.chat=c=np.searchsorted(rows,t.ids)
        assert np.array_equal(w.ids,a)
        assert np.array_equal(idx[j],e.candidate[s])
        # Pool probability mass over possible spellings of THIS occurrence only.
        lead=w.top(probs[j].mean(1))
        fi=idx[j[lead]]
        span_score=subscores(probs[j])
        boundary_keys=['base','rent','written','millions','grouped','mshort','prefix','mixed','full',
                       'period','skipped_unit','money','multi','explicit','spaced','dot','shortdot',
                       'before_letter','after_letter','amount_form','len_text','ends',*L.CATS]
        fmt=f.X[idx[j]][:,[f.keys.index(k) for k in boundary_keys]]
        self.format=np.column_stack([e.bound[s],fmt,span_score])
        mass=np.minimum(.998,w.sum(probs[j]))
        p=mass.mean(1)
        self.p=p
        self.first=t.top(p)
        base=np.column_stack([subscores(mass),span_score[lead],w.maximum(span_score),np.log(w.count)])
        top=t.maximum(base)
        diff=base-top[t.group]
        view=np.column_stack([base,diff])
        rank_cols=['solo','lead','limit','at_end','high','low','money','year','is_tiny','is_big',
            'length','price_rank','logval','position','event_active','event_firm','event_trade',
            'event_bid','event_other','event_spec','event_ask','event_echo','event_correction',
            'event_withdrawn','event_range_end','event_budget','event_cash','event_sale','event_unit',
            'event_reject','event_fee','event_rate','event_bought','event_reply_empty','event_response']
        static=f.X[fi][:,[f.keys.index(k) for k in rank_cols]]
        self.event=np.column_stack([view,.64*static,.76*e.x[a]])
        # M3. Shared coefficients plus six regularized residual experts. Their
        # logit contributions are scaled by soft, non-exclusive memberships.
        cat=f.cat[fi]
        inputs=np.column_stack([e.core[a],cat,p,L.clipped(p)*.4,np.ones(len(p))])
        routed=(inputs[:,:,None]*e.weights[a,None,:]).reshape(len(a),-1)
        local=(e.core[a,:,None]*cat[:,None,:]).reshape(len(a),-1)
        self.expert=np.column_stack([.9*routed,.48*local,e.weights[a]])
        # M1 computes one vector per chat, including chats with no candidates.
        ids,loc,n,top_c=L.group_views(f.groups[idx])
        assert np.array_equal(ids,t.ids)
        champ=top_c(probs.mean(1))
        best=probs[champ]
        summed=np.add.reduceat(probs,loc,axis=0)
        best_val=np.maximum.reduceat(probs,loc,axis=0)
        signal=np.column_stack([subscores(best),subscores(best_val),summed,
                  np.log(n),np.log(t.count),.6*f.X[idx[champ]],.35*np.maximum.reduceat(f.X[idx],loc,axis=0),
                  cat[self.first]*L.clipped(best.mean(1))[:,None]*.4])
        def complete(values):
            result=np.zeros((len(rows),values.shape[1]),np.float32)
            result[c]=values
            return result
        self.basic=np.column_stack([f.count[rows]>0,e.doc[rows]*.45,complete(signal)])
        self.plus=complete(np.column_stack([.66*e.x[a[self.first]],.32*t.maximum(e.x[a]),top*.48]))
        self.special=complete(np.column_stack([self.expert[self.first],.5*t.maximum(self.expert)]))

    def gate_x(self,level):
        return sp.hstack([sp.csr_matrix(x) for x in [self.basic,self.plus,self.special][:level]],format='csr')

    def event_x(self,level):
        if level==2:return self.event
        return np.column_stack([self.event,self.expert])

    def combine(self,values,boundary):
        return np.bincount(self.j,weights=values[self.word.group]*boundary,minlength=len(self.idx))

def targets(block,y):
    f=block.e.f
    truth=y[block.rows]
    assert all(v is not None and v!='' for v in truth)
    correct=f.names[block.idx]==y[f.groups[block.idx]]
    ok=block.word.maximum(correct[block.j])
    return truth!=NONE,correct[block.j],ok

def hard_examples(block,present,gold):
    """Use only inner OOF scores of this training block. Bound the effect of noise."""
    t=block.seg
    first=block.first
    rival=t.maximum(np.where(gold,0.,block.p))
    actual=t.maximum(np.where(gold,block.p,0.))
    wrong=(~gold[first])&(rival>.30)
    missed=present[block.chat]&(actual<.35)&t.maximum(gold)
    chat_weight=np.ones(len(present))
    chat_weight[block.chat]+=.45*(wrong&~present[block.chat])+.45*missed
    rank_weight=1.+.65*(wrong&t.maximum(gold))+.25*(rival>.2)
    return chat_weight,rank_weight

def fit_boundary(a,b,match,gold):
    # The exact string head learns only from anchors that can reproduce the target.
    keep=(gold&(a.word.count>1))[a.word.group]
    theta=fit_choice(a.format[keep],a.word.group[keep],match[keep],3.)
    return apply_choice(b.format,b.word.group,theta)

def gate_and_rank(a,b,present,gold,level,hard=False):
    cw,rw=hard_examples(a,present,gold) if hard else (np.ones(len(present)),np.ones(len(a.chat)))
    # The gate target does not depend on whether the correct string was found.
    clf=L.linear(.108).fit(a.gate_x(level),present,sample_weight=cw)
    gate=clf.predict_proba(b.gate_x(level))[:,1]
    if level==1:
        # Before learning the latent event model, use pooled odds as a simple baseline.
        rank=b.seg.probabilities(L.clipped(b.p))[0]
        return gate[b.chat[b.seg.group]]*rank,gate
    x=a.event_x(level)
    z=b.event_x(level)
    available=a.seg.maximum(gold)
    valid=available&(a.seg.count>1)&a.seg.maximum(~gold)
    keep=valid[a.seg.group]
    cond=fit_choice(x[keep],a.seg.group[keep],gold[keep],7.5,weights=rw[valid])
    ranking=apply_choice(z,b.seg.group,cond)
    # Joint alternate head, with NONE as competitor. Do not teach a false
    # negative when an annotated amount cannot be generated.
    eligible=available|~present[a.chat]
    keep=eligible[a.seg.group]
    joint_weight=np.where(available,.5*(cw[a.chat]+rw),cw[a.chat])
    joint=fit_choice(x[keep],a.seg.group[keep],gold[keep],10.,True,joint_weight[eligible])
    joint_prob=apply_choice(z,b.seg.group,joint,True)
    return .70*gate[b.chat[b.seg.group]]*ranking+.30*joint_prob,gate


def forest_expert(a,b,present,gold,hard):
    # Low-depth interactions between seller comparisons, role and local syntax.
    from sklearn.ensemble import HistGradientBoostingClassifier
    def features(block):
        e=block.e
        m=block.anchors
        lead=block.word.top(block.probs[block.j].mean(1))
        pos=block.idx[block.j[lead]]
        return np.column_stack([e.x[m],e.weights[m],e.f.X[pos],e.doc[e.chat[m]],
            block.p,block.seg.maximum(block.p)[block.seg.group]-block.p,
            block.p==block.seg.maximum(block.p)[block.seg.group],block.probs[block.j[lead]]])
    cw,rw=hard_examples(a,present,gold)
    valid=a.seg.maximum(gold)|~present[a.chat]
    keep=valid[a.seg.group]
    wt=1/np.maximum(1,a.seg.sum(gold))[a.seg.group]**.5
    if hard:wt*=np.where(a.seg.maximum(gold),rw,cw[a.chat])[a.seg.group]
    model=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=11,
          min_samples_leaf=25,l2_regularization=4,learning_rate=.075,
          max_features=.65,early_stopping=False,random_state=L.SEED)
    model.fit(features(a)[keep],gold[keep],sample_weight=wt[keep])
    p=model.predict_proba(features(b))[:,1]
    # Repeated mentions of an amount are not independent votes.
    j=b.j[b.word.top(b.probs[b.j].mean(1))]
    p/=np.bincount(j)[j]**.6
    return p/np.maximum(1.,b.seg.sum(p)[b.seg.group])

def predict(a,y,b,fold,ablation=True):
    f,ev=a.e.f,b.e.f
    assert {f.chats[i].uid for i in a.rows}.isdisjoint(ev.chats[i].uid for i in b.rows)
    present,match,gold=targets(a,y)
    cuts=L.cutoffs(f,y,a.rows,a.idx,a.probs)
    l_score=np.mean(L.heads2(f,y,a.idx,a.probs,ev,b.idx,b.probs),axis=0)
    scores={'L':l_score}
    boundary=fit_boundary(a,b,match,gold)
    for name,level,hard in [('M1',1,False),('M12',2,False),('M123',3,False),('M',3,True)]:
        if not ablation and name!='M':continue
        value,gate=gate_and_rank(a,b,present,gold,level,hard)
        scores[name]=b.combine(value,boundary)
    scores['M_core']=scores.pop('M')
    tree=forest_expert(a,b,present,gold,True)
    value=(2*value+tree)/3
    scores['M']=b.combine(value,boundary)
    rows=[dict(chat_id=ev.chats[i].uid,vertical=ev.v[i],fold=fold,threshold=cuts[ev.v[i]],
               gate=float(gate[t]),candidates=int(ev.count[i])) for t,i in enumerate(b.rows)]
    seg=Segments(ev.groups[b.idx])
    assert np.array_equal(b.seg.ids,seg.ids)
    for name,proba in scores.items():
        assert np.isfinite(proba).all() and np.all((proba>=0)&(proba<=1.000001))
        winners=seg.top(proba)
        for row in rows:
            row[name]=NONE
            if name=='M':row.update(best=NONE,second=NONE,score=0.,second_score=0.,span='')
        if name=='M':
            alt=proba.copy()
            alt[winners]=-1.
            runners=seg.top(alt)
            contrib=value[b.word.group]*boundary
            best=np.full(len(proba),-1.)
            np.maximum.at(best,b.j,contrib)
            sentinel=len(b.e.mention)
            occurrence=np.full(len(proba),sentinel,int)
            np.minimum.at(occurrence,b.j,np.where(contrib==best[b.j],b.spans,sentinel))
            assert np.all(occurrence<sentinel)
        for k,(chat,pos) in enumerate(zip(b.chat,winners)):
            row=rows[chat]
            chosen=ev.names[b.idx[pos]]
            if proba[pos]>=row['threshold']:row[name]=chosen
            if name=='M':
                j=runners[k]
                row.update(best=chosen,score=float(proba[pos]),
                           second=ev.names[b.idx[j]] if seg.count[k]>1 else NONE,
                           second_score=float(proba[j]) if seg.count[k]>1 else 0.,
                           span=':'.join(map(str,b.e.offsets[occurrence[pos]])))
    return rows,cuts

def label(rows,truth):
    for row,value in zip(rows,truth,strict=True):
        row['target']=value
        for name in ('L','M'):
            p=row[name]
            row['error_'+name]='ok' if p==value else 'extra' if value==NONE else 'missed' if p==NONE else 'wrong'

def check(rows,chats):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    for row,c in zip(rows,chats,strict=True):
        assert (row['chat_id'],row['vertical'])==(c.uid,c.v)
        if row['best']!=NONE:
            i,a,b=map(int,row['span'].split(':'))
            role,text=c.turns[i]
            assert not role and text[a:b]==row['best']
        for name in METHODS:
            p=row.get(name,NONE)
            assert p.strip()==p and p and (p==NONE or any(p in text for role,text in c.turns if not role))
        assert row['M']==(row['best'] if row['score']>=row['threshold'] else NONE)

def paired(rows,chats,reps=5000):
    """Paired template-level bootstrap, conditional on the fitted OOF predictions."""
    grouped={}
    for r,c in zip(rows,chats,strict=True):
        assert r['chat_id']==c.uid
        d=grouped.setdefault(c.template,np.zeros((4,4),int))
        t=r['target']
        d[L.CATS.index(c.v)]+=[int(r['L']==t!=NONE),int(t!=NONE)+int(r['L']!=NONE),
                                 int(r['M']==t!=NONE),int(t!=NONE)+int(r['M']!=NONE)]
    patterns,counts=np.unique(np.reshape(list(grouped.values()),(-1,16)),axis=0,return_counts=True)
    rng=np.random.default_rng(L.SEED)
    draw=rng.multinomial(len(grouped),counts/len(grouped),size=reps)
    a,b,c,d=(draw@patterns).reshape(reps,4,4).transpose(2,0,1)
    delta=2*c/np.maximum(d,1)-2*a/np.maximum(b,1)
    result=[]
    for cat,x in zip(L.CATS+('Macro',),[*delta.T,delta.mean(1)]):
        lo,hi=np.quantile(x,[.025,.975])
        result.append(dict(vertical=cat,low=lo,high=hi,repeats=reps,groups=len(grouped)))
    return result

def report(rows,chats,dest,name):
    methods=[m for m in METHODS if m in rows[0]]
    results=L.performance(rows,methods)
    intervals=paired(rows,chats)
    for cat in (*L.CATS,'Macro'):
        old,new=[r for r in results if r['vertical']==cat and r['model'] in ('L','M')]
        print(name,cat,round(old['F1'],6),'->',round(new['F1'],6),flush=True)
    changed=[r for r in rows if r['M']!=r['L']]
    L.save(dest,'predictions_'+name,rows)
    L.save(dest,'services_'+name,[r for r in rows if r['vertical']=='Services'])
    L.save(dest,'errors_'+name,[r for r in rows if r['error_M']!='ok'])
    L.save(dest,'changes_'+name,changed)
    L.save(dest,'summary_'+name,results)
    L.save(dest,'intervals_'+name,intervals)
    return results

def evaluate(e,y,templates,dest,name,seed,ablation=True,load_scores=None):
    f=e.f
    use=np.array([i for i,c in enumerate(f.chats) if c.template not in templates])
    oof=np.full((len(f.groups),3),np.nan)
    rows=[];chats=[];stats=[];thresholds=[]
    for k,(tr,va) in enumerate(L.folds(f.chats,y,use,5,seed,True),1):
        # Keep validation labels out of fitting, including hard-example selection.
        masked=np.full(len(y),None,object)
        masked[tr]=y[tr]
        if load_scores is None:
            a,inner,b,outer=L.first_stage(f,masked,tr,f,va,3,seed+k,True)
        else:
            a,inner,b,outer=load_scores(name,k,tr,va)
        assert np.isnan(oof[b]).all()
        oof[b]=outer
        part,cuts=predict(Block(e,tr,a,inner),masked,Block(e,va,b,outer),k,ablation)
        held=[f.chats[i] for i in va]
        check(part,held)
        label(part,y[va])
        methods=METHODS if ablation else ('L','M_core','M')
        scores=L.performance(part,methods)
        stats.extend(dict(fold=k,**r) for r in scores)
        thresholds.append(dict(fold=k,**cuts))
        rows.extend(part);chats.extend(held)
        print(name,k,'Services',[(r['model'],round(r['F1'],5)) for r in scores
                                  if r['vertical']=='Services'],flush=True)
    assert len(rows)==len(use)==len({r['chat_id'] for r in rows})
    assert np.isfinite(oof[f.positions(use)]).all()
    L.save(dest,'folds_'+name,stats)
    L.save(dest,'thresholds_'+name,thresholds)
    report(rows,chats,dest,name)
    return use,oof

def deploy(e,y,tr,oof,path,dest):
    f=e.f
    def read(part):
        for row in L.read_rows(path,part):
            row.pop('target',None)
            yield L.dialog(row)
    val,test=list(read('val')),list(read('test'))
    assert len(val)==3621 and len(test)==3349
    assert not {t.template for t in val} & {f.chats[i].template for i in tr}
    ev=L.Matrix(val+test)
    held=Events(ev)
    va=np.arange(len(ev.chats))
    masked=np.full(len(y),None,object)
    masked[tr]=y[tr]
    b,external=L.base_predict(f,masked,tr,ev,va)
    a=f.positions(tr)
    rows,cuts=predict(Block(e,tr,a,oof[a]),masked,Block(held,va,b,external),0,False)
    valid,unlabelled=rows[:len(val)],rows[len(val):]
    check(valid,val);check(unlabelled,test)
    L.save(dest,'thresholds_final',[cuts])
    L.save(dest,'predictions_test',unlabelled)
    L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['M']) for r in unlabelled],test,dest)
    truth={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
    label(valid,[truth[c.uid] for c in val])
    report(valid,val,dest,'val')

def package(dest,repeat=True):
    with (dest/'predictions_test.csv').open(encoding='utf-8',newline='') as src:
        core=[dict(chat_id=r['chat_id'],target_price=r['M_core']) for r in csv.DictReader(src)]
    assert len(core)==3349 and all(r['target_price'] for r in core)
    L.save(dest,'answer_core',core)
    items=['answer','answer_core','predictions_test','thresholds_final']
    for name in ['strict','val']+(['repeat'] if repeat else []):
        items.extend(k+'_'+name for k in ('predictions','summary','intervals','services','errors','changes'))
        if name!='val':
            items.extend(k+'_'+name for k in ('folds','thresholds'))
    with zipfile.ZipFile(dest/'avito_07_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in items:z.write(dest/(name+'.csv'),name+'.csv')

def run(path,dest='outputs/experiment_07',repeat=True):
    dest=Path(dest)
    with threadpool_limits(limits=1):
        chats,y,templates=L.train_data(path)
        events=Events(L.Matrix(chats))
        tr,oof=evaluate(events,y,templates,dest,'strict',L.SEED)
        if repeat:
            evaluate(events,y,templates,dest,'repeat',REPEAT,False)
        deploy(events,y,tr,oof,path,dest)
        package(dest,repeat)



