"""P: infer whose price a buyer mentions and which question it answers."""
from __future__ import annotations
import csv
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito08 as N
import avito09 as O

NONE, FOCUS = O.NONE, O.FOCUS
rx, hit = O.rx, O.hit
BASE = O.ARCHIVE_COLUMNS + ('Recovery', 'O')
METHODS = ('M','N','Rank','Recovery','O','ScoreOnly','Owner','Link','Return','P1','Guard','P')
# Both cuts are fixed. Require stronger negative evidence to undo a positive.
PROMOTE, REMOVE = .40, .30

def baseline(path, split):
    """Explicit whitelist. Neither true prices nor error flags enter P."""
    with zipfile.ZipFile(path) as z, io.TextIOWrapper(
        z.open('predictions_'+split+'.csv'),encoding='utf-8-sig',newline='') as f:
        records={}
        for item in csv.DictReader(f):
            row={k:item[k] for k in BASE}
            row['fold']=int(row['fold'])
            for k in ('gate','threshold','score','second_score'):
                row[k]=float(row[k])
            assert row['chat_id'] not in records
            assert row['M']==(row['best'] if row['score']>=row['threshold'] else NONE)
            assert (row['M']==NONE)==(row['Rank']==NONE)
            assert row['Recovery'] in ((row['Rank'],) if row['M']!=NONE else (row['best'],NONE))
            records[row['chat_id']]=row
    return records

# Evidence for ownership. A mention can have several conflicting readings.
WALLET=rx(r'\b(?:бюджет\w*|лимит\w*|потолок|рас+чит\w*|расч[её]т на|планир\w*|располага\w*|хватит|потяну|впиш\w*|улож\w*|закладыва\w*|надеял\w*|думал\w*|в идеале|ориентир\w*|по карману|на рук\w*|в наличии|могу выделить|денег|имеется|есть только|у (?:меня|нас) (?:всего|только|есть|на)\b)')
LIMIT=rx(r'\b(?:в пределах|в районе|до|хотя бы|хоть|примерно|максимум|минимум|макс|край\w*|предел|от силы|не (?:дороже|больше|выше|меньше|более|ниже)|меньше|осталось|имею|всего|есть|хочется|надо|нужно|готов\w*|желательно)\s*(?:(?:бы|на|за|около|до|от|в|по)\s*)?[:=\-]?\s*@')
FIRST=rx(r'\b(?:я|мы|нам|мне|меня|нас|мой|моя|наш[аи]?|мо[ие])\b')
PROPOSE=rx(r'\b(?:хоч[уе]\w*|хотим|хотел\w*|хотелось|готов\w*|оценива[юе]\w*|вижу|прошу|предлага[юе]\w*|предложу|могу|можем|заплач\w*|плачу|платим|забер[уе]\w*|забирать|куплю|беру|покупа[юе]\w*|да[юм]|дадим|отдам|отда[юе]\w*|продам|продаю|выстав\w*|давай\w*|соглас\w*|устроит|уложимся|подойдет|лучше|нужен|выбираю|возьм[уе]\w*|сделал\w* бы|бы сделал\w*)\b')
BARGAIN=rx(r'\b(?:сойд[её]\w*|сойт\w*|сговор\w*|договор\w*|уступ\w*|торг\w*|округл\w*|скине\w*|сниж\w*|подвин\w*|по рукам|за все|за всю|за весь|все включено|вместе с|услови\w*|тогда за|если за|дешевле|оставим|сойдем|поторг\w*)\b')
REQUEST=rx(r'\b(?:возможно|интересн\w*|вариант\w*|получится|смож\w*|сделаете|возьмете|заберете|продадите|дадите|отдадите|устроит|рассмотр\w*|рассматрива\w*|пойдет|реально|можно|согласны|готовы|выполн\w*|уступите|подойдет|хватит|будете)\b')
DECLARED=rx(r'\b(?:цен[ауы]|по стоимости|сумм[ау]|оплат[ау]|ставк[ау]|вознаграждени[ея]|заплачу|расчет|оцениваю|предложение|ценник|бюджет\w*|по деньгам|стоимость|прошу)\s*(?:\w+\s+){0,2}(?:от|до|в|за)?\s*[:=—\-]?\s*@')
PEER=rx(r'\b(?:наш[её]л\w*|нашл\w*|наш[её]д\w*|предлагают|предложил\w*|предлагал\w*|обещал\w*|дают|давал\w*|просят|просил\w*|друг\w*|конкурент\w*|посчитал\w*|договорился|объявил\w*|говорят|берут|забирают|сказали|обошл\w*|ранее|раньше|в прошл\w*|покупал\w*|купил\w*|платил\w*|стоил\w*|брал\w*|продал\w*|заплатил\w*|делали|рынок|на рынке|в сосед\w*)\b')
LISTING=rx(r'\b(?:вы (?:сказал\w*|предлагал\w*|предложил\w*|писал\w*|написал\w*)|у вас|ваш[аиу]? (?:цена|тариф|стоимость)|прайс\w*|ценник\w*|объявлен\w*|актуальн\w*|указа\w*|написан\w*|на сайте|на фото|тариф\w*|по описанию)\b')
CLARIFY=rx(r'\b(?:это за|цена за что|за что|что (?:входит|включено)|правильно|верно|получается|я так понял\w*|имели в виду|итого|входит|стоит|стоить|стоимость|сколько будет|с учетом|имеете в виду|актуал\w*)\b')
ELEMENT=rx(r'\b(?:комисси\w*|скидк\w*|скин\w*|сброс\w*|доплат\w*|расход\w*|обмен\w*|задат\w*|аванс\w*|взнос\w*|залог\w*|зп|прибыл\w*|долг\w*|кредит\w*|рассроч\w*|переплат\w*|платеж\w*|перев[ео]л\w*|доход\w*|предоплат\w*|зарплат\w*|страховк\w*|штраф\w*|сверху)\b')
ITEM=rx(r'\b(?:за|по|на|до|в|от|около|рублей|рубля|тысяч\w*|тыщ\w*)\s*[:=\-]?\s*@')
PHYSICAL=rx(r'(?:\b(?:кг|км|см|вес\w*|метр\w*|размер\w*|высот\w*|года?|возраст\w*|этаж\w*|памят\w*|гб|объем\w*|тираж\w*|площадь|пробег\w*|модель\w*|дат[ауе])\s*[:=]?\s*@|@\s*(?:%|[:хx/*]\s*\d|год\w*|месяц\w*|сут\w*|лет|кг|кило\w*|мину\w*|час\w*|этаж\w*|литр\w*|чел\w*|штук\w*|комнат\w*|гб|gb|шт|мм|см|мест\w*|гост\w*|дн\w*|[мm][²³23]?|км|метр\w*|тел\w*)\b)')
UPPER=rx(r'(?:\d|тыс\w*|руб\w*|[₽ркт])\s*(?:[-–—]|до|или)\s*@')
LOWER=rx(r'@\s*(?:[-–—]|до|или)\s*\d')
CASH=rx(r'(?:руб\w*|тыс\w*|тыщ\w*|миллион\w*|млн|лям\w*|₽|[ктрk])\.?$')
NUM=rx(r'\d+(?:[.,]\d+)*')
SPACE=rx(r'\s+')

# Question-answer alignment. Link each occurrence to earlier seller turns,
# discounting intervening turns, other numeric replies and competing questions.
MONEY_Q=rx(r'(?:за сколько|во сколько (?:сами |вы )?оцен|по чем|почем|сколько.{0,20}(?:хот|готов|нужно|надо|видите|дорого|отдад|отда[те]|просите|предлага|дади|дадут|отдали|рас+чит|планир|стоит|просят)|на (?:какую|что).{0,18}(?:сумм|цен|рас+чит|бюджет)|(?:сумм|цен|стоимост|бюджет|денег|ценник|ставк)\w*.{0,28}(?:ваш|ожида|планир|хот|видите|интерес|рас+чит|устро|готов|предлож|предлаг|желаете|можете|рассмат)|(?:каков|ваш|како|скаж|пиш|интерес|назов|укаж|желаем|озвуч|минимальн|последн|крайн|определ|устро|готов|предлаг|предлож)\w*.{0,18}(?:сумм|цен|стоим|предложен|ценник|бюджет)|оценив|предлагайте|предложите|рас+чит[ыа]ва|бюджет|по деньгам|(?:цен[ау]|стоимость|сумма|сколько|мин[и.]мум|скок)\s*\?)')
NONPRICE_Q=rx(r'(?:како\w* (?:год|врем|модел|длин|вес|объем|возраст|мощност|срок|этаж|площад|метраж|тираж|количеств|состояни|номер|размер|пробег|дат|адрес|марка|число)|сколько.{0,12}(?:человек|людей|штук|метр|гост|час|лет|дней|суток|комнат|квадрат|мест|вас|получа|км|кг|километр|тонн|раз|памят|занима|платите|зарабат)|во сколько(?! оцен)|объем|диаметр|пробег|какого года|количеств|размер|площад|возраст|памят|скольки|метраж|тираж|доход|зарплат|кредит|задолжен|когда|адрес|модель|долг|вес\b|время|дата|срок|сколько их)')
PRICE_REACT=rx(r'дорог\w*|мало(?:вато)?\b|дешев\w*|за (?:столько|такие)|по такой цене|таким бюджетом|за эту (?:цену|сумму)|не (?:пойдет|интерес\w*|реальн\w*|подходит|устроит|заберу|возьму|получится|выгодно|могу|смогу)|нереально|низк\w* цен|торг|неинтерес\w*|минимум|максимум|крайняя|перебор|скидк|никак|меньше|больше|смешн\w* цен')
YES_NO=rx(r'^(?:неа|нет|не|да|вряд|извините|увы|откажусь|хорошо|ок|к сожалению|соглас\w*|давайте|ладно|подойдет|договор\w*|спасибо|понял\w*|пойдет)\b')
IMPLIED=rx(r'^(?:а |и |ну |вы |тогда )*(?:сколько|за сколько|ваша|цена|предложение|что предложите|предлагайте|предложите|хотите сколько|по деньгам|какую|сумма)[?!. ]*$')
ROLE=rx(r'\b(?:выкуп\w*|скуп\w*|оцени\w*|на разбор|купите|сдам|продаю|продам|отдам|заберете|дадите|принимаете|покупаете|хоч\w* продать|за сколько (?:возьмете|заберете|купите))\b')
ROLES=('own','answer','agreement','reference','tariff','component','quantity','uncertain')

def amounts(s):
    return [v['value'] for v in L.mentions(s,L.WRITTEN) if v['value']]

def relation(value, values):
    ratios=[v/value for v in values if value and v]
    adj=[r/1000 if r>100 else r*1000 if r<.01 else r for r in ratios]
    return [1. in adj,any(.3<=r<1 for r in adj),any(1<r<=3 for r in adj),bool(adj)]

class Thread:
    """Only dialogue text and speaker roles. Indices below refer to original turns."""
    def __init__(self,chat):
        self.chat=chat
        self.msg=[L.MASK.sub(lambda m:' '*len(m[0]),s).lower().replace('ё','е') for _,s in chat.turns]
        self.b=[i for i,(role,_) in enumerate(chat.turns) if not role and self.msg[i].strip()]
        self.s=[i for i,(role,_) in enumerate(chat.turns) if role and self.msg[i].strip()]
        self.values=[amounts(s) for s in self.msg]
        self.sale=hit(ROLE,' '.join(self.msg[i] for i in self.b)) or hit(N.REV_S,' '.join(self.msg[i] for i in self.s))
        self.q={}
        for j in self.s:
            s=self.msg[j].strip()
            monetary=hit(MONEY_Q,s) or hit(IMPLIED,s)
            other=hit(NONPRICE_Q,s) and ('?' in s or len(s)<70 or hit(O.QUANTITY,s))
            self.q[j]=(monetary,other,'?' in s,hit(O.DETAIL,s))
        self.nums=sum(len(self.values[j]) for j in self.b)

    def links(self,i):
        earlier=[k for k in self.s if k<i][-7:]
        later=[k for k in self.s if k>i][:3]
        # Other numeric answers can discharge an open question. Photos, greetings
        # and technical details do not automatically end a price negotiation.
        def pick(kind):
            ranked=[]
            for j,k in enumerate(reversed(earlier)):
                if not self.q[k][kind]:continue
                intervening=[t for t in self.b if k<t<i]
                bids=sum(bool(self.values[t]) for t in intervening)
                competing=sum(self.q[t][1-kind] for t in earlier if t>k)
                weight=1/(1+.2*j+.06*len(intervening)+.48*bids+.7*competing)
                ranked.append((weight,k,j,bids,competing))
            return max(ranked,default=(0.,-1,0,0,0))
        return earlier,later,pick(0),pick(1)

    def at(self,i,a,b,raw):
        msg=self.msg
        earlier,later,price,other=self.links(i)
        w,question,gap,answered,rivals=price
        u,detail,_,_,_=other
        previous=[j for j in self.b if j<i]
        following=[j for j in self.b if j>i]
        pre=msg[previous[-1]].strip()[-85:] if previous and (not earlier or previous[-1]>earlier[-1]) else ''
        post=msg[following[0]].strip()[:85] if following and (not later or following[0]<later[0]) else ''
        before=msg[earlier[-1]].strip()[-180:] if earlier else ''
        after=msg[later[0]].strip()[:180] if later else ''
        reaction=' '.join(msg[j].strip() for j in later)[:390]
        left,right=msg[i][:a].rstrip()[-145:],msg[i][b:].lstrip()[:145]
        short=len((left+right).strip('- ,?!:;.'))<8
        # Keep the nearest context, stopping at competing numbers.
        l=NUM.split(left)[-1][-66:]
        r=NUM.split(right)[0][:66]
        local=l+' @ '+r
        ctx=left[-58:]+' @ '+right[:58]
        turn=(pre[-44:]+' ' if short else '')+local+(' '+post[:45] if short else '')
        explicit=hit(CASH,raw)
        numeric=hit(NUM,raw)
        val=amounts(raw)
        value=val[0] if val else 0
        seen,small,big,spoke=relation(value,[v for j in earlier[-4:] for v in self.values[j]])
        repeat,less,more,reply_num=relation(value,[v for j in later for v in self.values[j]])
        nearby=small or big or less or more
        upper,lower=hit(UPPER,ctx),hit(LOWER,ctx)
        unit=hit(PHYSICAL,ctx)
        wallet,limit=hit(WALLET,turn),hit(LIMIT,local)
        offer,negotiate=hit(PROPOSE,local),hit(BARGAIN,turn)
        request=hit(REQUEST,turn) or hit(REQUEST,post[:45])
        stated=hit(DECLARED,local)
        third=hit(PEER,turn)
        listing=hit(LISTING,turn)
        clarify=hit(CLARIFY,local)
        part=hit(ELEMENT,local)
        personal=hit(FIRST,turn)
        objection=hit(O.OBJECTION,local)
        rate=hit(O.RATE,ctx)
        prefix=hit(ITEM,local)
        question_mark='?' in right or '?' in post[:2]
        bare=len((left+right).strip('- ,?!:;.'))==0
        plausible=explicit or (value>=100 and value%10==0) or not numeric
        bid=(wallet or limit or offer or negotiate or stated or request)
        active=(bid and not third and not unit and not part)
        cited=third or listing or clarify
        # Repeating a quoted figure can also be an explicit choice.
        choose=seen and (bid or (prefix and len(ctx)<22))
        response=hit(PRICE_REACT,reaction)
        assent=hit(YES_NO,after)
        linked=w>0 and w>=u and not unit
        nonprice=u>w and not explicit
        own=(active and not listing and not clarify)
        if unit or (nonprice and not bid):role='quantity'
        elif part and not stated and not negotiate:role='component'
        elif choose and not third:role='agreement'
        elif third and not negotiate:role='reference'
        elif own:role='own'
        elif linked and not cited:role='answer'
        elif seen or listing or clarify:role='tariff'
        else:role='uncertain'
        common=[explicit,numeric,not numeric,short,bare,prefix,unit,upper,lower,plausible,rate,
                value>=100,0<value<100,1900<=value<=2035,value>0 and value%100==0,
                question_mark,not earlier,not later,not previous,not following,self.sale,
                len(left)/145,len(right)/145,min(1,self.nums/6)]
        owner=[wallet,limit,offer,negotiate,request,stated,third,listing,clarify,part,personal,
               objection,seen,small,big,spoke,choose,bid,active,cited,own,
               hit(PEER,pre),hit(PEER,post),hit(LISTING,ctx),hit(DECLARED,turn),
               hit(PROPOSE,pre),hit(PROPOSE,post),hit(REQUEST,post),hit(WALLET,ctx),
               hit(BARGAIN,ctx),hit(O.SETTLED,turn),hit(O.CHECK,local),
               hit(N.PAST,turn),hit(N.DENY,turn),hit(O.AIM,left),hit(N.LIMIT,left),
               hit(O.ALT,ctx),hit(O.PREF,local),hit(O.YOU,local),
               personal and bid,limit and not unit,prefix and not unit,stated and not unit,
               bid and not objection,bid and explicit,explicit and request,explicit and not cited,
               cited and not bid,seen and not choose,third and objection,third and not offer,
               listing and question_mark,part and prefix,self.sale and own,
               self.sale and bid,self.sale and prefix,self.sale and third,self.sale and explicit,
               self.sale and short,negotiate and not unit,plausible and bid]
        qa=[w,u,w-u,linked,nonprice,question>=0,detail>=0,question>detail,question==detail!=-1,
            question>=0 and gap==0,gap>0,answered>0,rivals>0,any(self.q[k][3] for k in earlier),
            hit(MONEY_Q,before),hit(NONPRICE_Q,before),hit(IMPLIED,before),hit(O.ASK_PRICE,before),
            hit(N.ASK,before),hit(O.QUANTITY,before),hit(O.DETAIL,before),hit(O.BUY,before),
            response,assent,repeat,less,more,reply_num,hit(O.OBJECTION,after),hit(PRICE_REACT,after),
            hit(MONEY_Q,after),hit(NONPRICE_Q,after),hit(O.BUY,reaction),hit(O.DETAIL,after),
            hit(O.COUNTER,after),hit(O.MONEY,after),nearby,hit(O.CHECK,after),
            linked and short,linked and plausible,linked and w>.4,linked and response,
            linked and self.sale,linked and not answered,linked and explicit,
            nonprice and short,nonprice and not plausible,
            short and assent,short and response,plausible and response,short and nearby,
            response and self.sale,response and nearby,assent and nearby,assent and explicit,
            explicit and reply_num,self.sale and less,short and self.sale and reply_num]
        both=[role==name for name in ROLES]+[linked and bid,linked and not cited,linked and wallet,
            nonprice and not bid,own and response,bid and nearby,not bid and not linked,
            cited and response,cited and not linked,part and nonprice,choose and assent,
            third and less,third and more,seen and repeat,request and assent,negotiate and response]
        strength=(3*own+2*linked+2*negotiate+request+stated+wallet+explicit+response+nearby
                  -3*unit-2*nonprice-2*part-third-clarify)
        return strength,(common,owner,qa,both),role,question,detail,i,w,u

    def extract(self,raw):
        pattern=re.compile((r'(?<!\d)' if raw[0].isdigit() else '')+re.escape(raw)+
                           (r'(?!\d)' if raw[-1].isdigit() else ''))
        hits=[]
        for i in self.b:
            s=self.chat.turns[i][1]
            for m in pattern.finditer(s):
                if self.msg[i][m.start():m.end()].strip():
                    hits.append(self.at(i,m.start(),m.end(),raw))
        if not hits:
            for i,(side,s) in enumerate(self.chat.turns):
                if not side and raw in s:
                    a=s.index(raw)
                    hits.append(self.at(i,a,a+len(raw),raw))
                    break
        assert hits
        _,groups,role,q,d,i,w,u=max(hits,key=lambda h:h[0])
        blocks=[]
        for k,values in enumerate(groups):
            x=np.array(values,np.float32)
            maximum=np.maximum.reduce([np.array(h[1][k],np.float32) for h in hits])
            blocks.append(np.r_[x,.65*(maximum-x)])
        trace=dict(role=role,mention_turn=i+1,price_turn=q+1 if q>=0 else '',
                   other_turn=d+1 if d>=0 else '',price_link=round(w,4),other_link=round(u,4),
                   occurrences=len(hits))
        return blocks,trace

class Features:
    def __init__(self,chats):
        self.index={c.uid:c for c in chats}
        assert len(self.index)==len(chats)
        self.cache={}

    def get(self,row):
        k=(row['chat_id'],row['best'])
        if k not in self.cache:
            c=self.index[k[0]]
            assert c.v==row['vertical'] and k[1]!=NONE
            self.cache[k]=Thread(c).extract(k[1])
        return self.cache[k]

# Learn from nested M leaders. A free text-only fit can overrule a weak
# numerical prior, and a residual fit learns conditional on M's confidence.
def matrix(view,rows):
    data=[view.get(r) for r in rows]
    blocks=[np.stack(x) for x in zip(*(item[0] for item in data))]
    cats=np.array([[r['vertical']==v for v in L.CATS] for r in rows],np.float64)
    p,q,g=np.array([[r['score'],r['second_score'],r['gate']] for r in rows]).T
    logits=O.logodds(p)
    score=np.column_stack([cats, p,q,g,g-p,p-q,p/np.maximum(p+q,.001),
        .45*logits,.32*O.logodds(g),.25*O.logodds(p+q),.27*O.logodds(q),
        .36*cats*logits[:,None],.28*cats*O.logodds(g)[:,None],
        [r['second']!=NONE for r in rows],
        [r['second']!=NONE and (r['best'].startswith(r['second']) or
                                r['second'].startswith(r['best'])) for r in rows]])
    return blocks,cats,score,logits,[item[1] for item in data]

def design(batch,kind):
    blocks,cats,score,logits,_=batch
    indices={'ScoreOnly':(0,), 'Owner':(0,1), 'Link':(0,2), 'P':(0,1,2,3)}[kind]
    x=np.column_stack([blocks[j] for j in indices])
    x=np.column_stack([x,.55*x*cats[:,3:4]])
    return np.column_stack([cats*2,x]),np.column_stack([score,.82*x])

def infer(a,b,target,kind):
    independent,anchored=design(a,kind)
    outside,conditional=design(b,kind)
    weights=np.where(a[1][:,3]>0,1.,.55)
    # P(leader is the exact answer), including NONE and rival prices as negatives.
    prior=O.corrected_logit(anchored,conditional,target,a[3],b[3],weights,14.)
    clf=LogisticRegression(C=.095,solver='lbfgs',max_iter=220,tol=1e-6)
    clf.fit(independent,target,sample_weight=weights)
    semantic=clf.predict_proba(outside)[:,1]
    return .70*prior+.30*semantic,prior,semantic

def confirmed_answer(r,chat):
    """A price question followed by a matching answer and a price reaction."""
    if (not r['price_turn'] or r['price_link']<.5 or r['price_link']<=r['other_link']
            or r['role'] not in ('own','answer','agreement')):
        return False
    i=r['mention_turn']-1
    turns=chat.turns
    question=L.clean(turns[r['price_turn']-1][1])
    if not hit(MONEY_Q,question) or hit(NONPRICE_Q,question):return False
    reply=next((L.clean(t) for side,t in turns[i+1:] if side and L.clean(t)),'')
    return hit(PRICE_REACT,reply[:200])

def decide(r,chat=None):
    r.update(action='keep',action_P1='keep',confirmed=0)
    for kind in ('ScoreOnly','Owner','Link','Return','P1','Guard','P'):
        r[kind]=r['Recovery']
    if r['vertical']!=FOCUS or r['best']==NONE:return
    for kind,key in [('ScoreOnly','p_score'),('Owner','p_owner'),('Link','p_link'),('P1','p_full')]:
        prob=r[key]
        if r['Recovery']==NONE and prob>=PROMOTE:
            r[kind]=r['best']
        elif r['Recovery']==r['best'] and prob<REMOVE:
            r[kind]=NONE
    # Rank's decision to use a different literal is never vetoed by a model
    # trained on the first literal. Return isolates the additive intervention.
    if r['Recovery']==NONE and r['P1']!=NONE:
        r.update(action_P1='promote',Return=r['P1'])
    elif r['Recovery']!=NONE and r['P1']==NONE:
        r.update(action_P1='suppress')
    # Limit the second policy to the low-confidence refusal population.
    # No label, row number or manual tag is used here.
    if r['Recovery']!=NONE or r['score']>=.25:return
    r['confirmed']=int(confirmed_answer(r,chat))
    if r['P1']!=NONE and r['role'] in ('own','answer','agreement'):
        r.update(action='promote',Guard=r['best'],P=r['best'])
    elif r['confirmed']:
        r.update(action='dialogue',P=r['best'])

TRACE=('role','mention_turn','price_turn','other_turn','price_link','other_link','occurrences')
PROBS=('p_score','p_owner','p_link','p_full','p_prior','p_semantic')
def predict(view,train,labels,ev,held):
    ids={r['chat_id'] for r in train}
    assert len(train)==len(ids) and ids==set(labels)
    assert ids.isdisjoint(r['chat_id'] for r in held)
    tr=[r for r in train if r['best']!=NONE]
    results=[{**{key:r[key] for key in BASE},**dict.fromkeys(TRACE+PROBS,'')} for r in held]
    va=[r for r in results if r['vertical']==FOCUS and r['best']!=NONE]
    if va:
        y=np.array([labels[r['chat_id']]==r['best'] for r in tr],float)
        a,b=matrix(view,tr),matrix(ev,va)
        for r,trace in zip(va,b[-1],strict=True):r.update(trace)
        for key,kind in [('p_score','ScoreOnly'),('p_owner','Owner'),('p_link','Link'),('p_full','P')]:
            p,prior,semantic=infer(a,b,y,kind)
            for i,r in enumerate(va):
                r[key]=float(p[i])
                if kind=='P':
                    r.update(p_prior=float(prior[i]),p_semantic=float(semantic[i]))
    for r in results:decide(r,ev.index[r['chat_id']])
    return results

def check(rows,chats):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    for r,c in zip(rows,chats,strict=True):
        assert (r['chat_id'],r['vertical'])==(c.uid,c.v)
        if c.v!=FOCUS:assert r['P']==r['Recovery']==r['M']
        if r['best']==NONE:assert r['P']==NONE
        if r['P']!=r['Recovery']:
            assert r['score']<.25 and r['P']==r['best']!=NONE and r['Recovery']==NONE
        if r['Recovery'] not in (NONE,r['best']):assert r['P']==r['Recovery']
        if r['p_full']!='':
            assert all(0<=r[k]<=1 for k in PROBS)
            assert r['role'] in ROLES
            pos=r['mention_turn']-1
            assert not c.turns[pos][0] and r['best'] in c.turns[pos][1]
            for j in (r['price_turn'],r['other_turn']):
                if j!='':assert 0<j<=pos and c.turns[j-1][0]
        for k in METHODS:
            t=r[k]
            assert t in (NONE,r['best'],r['second']) and t and t==t.strip()
            assert t==NONE or any(not side and t in text for side,text in c.turns)

def label(rows,y):
    for r,t in zip(rows,y,strict=True):
        r['target']=t
        r['low_miss']=int(r['M']==NONE and r['best']==t!=NONE and r['score']<.25)
        for k in ('Recovery','O','P1','P'):
            r['error_'+k]=('ok' if r[k]==t else 'extra' if t==NONE else
                           'missed' if r[k]==NONE else 'wrong')

# Out-of-fold diagnostics and paired comparisons on identical examples.
def summarize(rows):
    info=[]
    for model,key,action in [('P1','action_P1','promote'),('P1','action_P1','suppress'),
                             ('P','action','promote'),('P','action','dialogue')]:
        part=[r for r in rows if r[key]==action]
        info.append(dict(model=model,action=action,n=len(part),
            fixed=sum(r['error_'+model]=='ok' for r in part),
            lost=sum(r['error_Recovery']=='ok' for r in part),
            still_wrong=sum(r['error_'+model]!='ok' and r['error_Recovery']!='ok' for r in part)))
    return info

def diagnose(service):
    part=[r for r in service if r['M']==NONE and r['best']!=NONE and r['score']<.25]
    stats=[]
    for role in ('all',*ROLES):
        rows=[r for r in part if role=='all' or r['role']==role]
        stats.append(dict(role=role,n=len(rows),missed=sum(r['low_miss'] for r in rows),
            none=sum(r['target']==NONE for r in rows),
            **{'restored_'+k:sum(r['low_miss'] and r[k]==r['target'] for r in rows)
               for k in ('O','Recovery','Owner','Link','P1','Guard','P')},
            extra_P=sum(r['error_P']=='extra' for r in rows)))
    return stats

def report(rows,chats,dest,name):
    service=[r for r in rows if r['vertical']==FOCUS]
    stats=L.performance(rows,METHODS)
    intervals=[]
    for key in ('O','Recovery'):
        paired=[dict(chat_id=r['chat_id'],vertical=r['vertical'],target=r['target'],
                     L=r[key],M=r['P']) for r in rows]
        for entry in M.paired(paired,chats):
            intervals.append(dict(baseline=key,**entry))
    tables={'predictions':rows,'services':service,'summary':stats,'intervals':intervals,
            'low_misses':[r for r in service if r['low_miss']],
            'changes':[r for r in service if r['P']!=r['Recovery']],
            'errors':[r for r in service if r['error_P']!='ok'],
            'actions':summarize(service),'roles':diagnose(service)}
    for k,part in tables.items():
        filename=k+'_'+name
        if part:L.save(dest,filename,part)
        else:
            with (dest/(filename+'.csv')).open('w',encoding='utf8',newline='') as f:
                csv.writer(f).writerow(service[0].keys())
    for v in (FOCUS,'Macro'):
        print(name,v,[(r['model'],round(r['F1'],6)) for r in stats if r['vertical']==v],flush=True)
    print('Low',tables['roles'][0],tables['actions'],flush=True)

def evaluate(view,chats,y,parts,inside,source,dest,name):
    saved=baseline(source,name)
    assert set(saved)=={chats[i].uid for block in parts for i in block}
    rows=[];order=[];folds=[]
    for k,held in enumerate(parts):
        labels={chats[i].uid:y[i] for j,part in enumerate(parts) if j!=k for i in part}
        valid=[chats[i] for i in held]
        outside=[saved[c.uid] for c in valid]
        if not all(r['fold']==k+1 for r in outside):
            raise ValueError('O archive and current folds disagree. Rebuild the archive.')
        train=O.train_records(chats,parts,inside,k)
        results=predict(view,train,labels,view,outside)
        check(results,valid)
        label(results,y[held])
        rows.extend(results);order.extend(valid)
        folds.extend(dict(fold=k+1,**s) for s in L.performance(results,METHODS))
        print(name,k+1,Counter(r['action'] for r in results if r['vertical']==FOCUS),flush=True)
    assert len(rows)==len(saved)==len({r['chat_id'] for r in rows})
    L.save(dest,'folds_'+name,folds)
    report(rows,order,dest,name)
    return [{k:r[k] for k in O.COLS} for r in rows]

def deploy(view,chats,y,templates,train,path,source,dest):
    labels={c.uid:y[i] for i,c in enumerate(chats) if c.template not in templates}
    for name in ('test','val'):
        held=[]
        for r in L.read_rows(path,name):
            r.pop('target',None)
            held.append(L.dialog(r))
        archive=baseline(source,name)
        assert {c.uid for c in held}==set(archive) and all(r['fold']==0 for r in archive.values())
        rows=predict(view,train,labels,Features(held),[archive[c.uid] for c in held])
        check(rows,held)
        if name=='test':
            L.save(dest,'predictions_test',rows)
            L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['P']) for r in rows],held,dest)
        else:
            truth={r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
            label(rows,[truth[c.uid] for c in held])
            report(rows,held,dest,name)

def package(dest,repeat):
    files=['answer','predictions_test']
    for split in ['strict','val']+(['repeat'] if repeat else []):
        files.extend(k+'_'+split for k in ('predictions','summary','services','intervals',
                                           'low_misses','changes','errors','actions','roles'))
        if split!='val':files.append('folds_'+split)
    with zipfile.ZipFile(dest/'avito_10_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for key in files:
            filename=dest/(key+'.csv')
            z.write(filename,filename.name)

def run(path,source=None,dest='outputs/experiment_10',repeat=True):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    if source is None:
        source=dest/'baselines'/'experiment_09'/'avito_09_results.zip'
        O.run(path,None,source.parent,repeat=repeat)
    with threadpool_limits(limits=1):
        chats,y,templates=L.train_data(path)
        view=Features(chats)
        blocks=[('strict',L.SEED)]+([('repeat',M.REPEAT)] if repeat else [])
        groups={name:O.partitions(chats,y,templates,seed) for name,seed in blocks}
        for name,parts in groups.items():
            saved=baseline(source,name)
            if not all(saved[chats[i].uid]['fold']==k+1 for k,b in enumerate(parts) for i in b):
                raise ValueError('Incompatible folds. Rebuild O here.')
        events=M.Events(L.Matrix(chats))
        for name,_ in blocks:
            parts=groups[name]
            inner=O.honest_pairs(events,y,parts)
            oof=evaluate(view,chats,y,parts,inner,source,dest,name)
            if name=='strict':train=oof
            del inner
        del events
        deploy(view,chats,y,templates,train,path,source,dest)
        package(dest,repeat)
