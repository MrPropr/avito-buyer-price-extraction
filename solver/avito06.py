"""Experiment 06. Grouped, cross-fitted ensemble for exact buyer price extraction."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy import sparse as sp
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

CATS = ('Goods','Transport','Realty','Services')
NONE = 'NONE'
SEED = 6127
CUTOFF = .42

@dataclass(frozen=True, slots=True)
class Dialog:
    uid: str
    v: str
    turns: tuple
    group: str
    template: str

def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def dialog(row):
    turns = tuple((m['side'],m['text']) for m in json.loads(row['payload']))
    assert all(type(side) is bool and isinstance(msg,str) for side,msg in turns)
    exact = digest(json.dumps(turns, ensure_ascii=False))
    # Preserve numbers in terse messages so we do not collapse all one-number offers.
    sequence = [(side,' '.join(re.findall(r'[а-яa-z]+|\d+',MASK.sub(' ',s.lower().replace('ё','е')))))
                for side,s in turns]
    sequence = [(side,s) for side,s in sequence if s]
    norm = json.dumps(sequence,ensure_ascii=False)
    if sum(len(s) for _,s in sequence) >= 48:
        norm = re.sub(r'\d+','#',norm)
    return Dialog(row['chat_id'],row['vertical'],turns,exact,digest(norm) if sequence else exact)

def read_rows(path,part):
    with zipfile.ZipFile(path) as z:
        member, = [name for name in z.namelist() if name.split('/')[-1]==part+'.csv']
        with io.TextIOWrapper(z.open(member),encoding='utf-8-sig',newline='') as stream:
            yield from csv.DictReader(stream)

def train_data(path):
    # Discard validation labels before processing the dialogue.
    forbidden = set()
    val_ids = set()
    val_templates = set()
    for row in read_rows(path,'val'):
        row.pop('target',None)
        x = dialog(row)
        forbidden.add(x.group)
        val_ids.add(x.uid)
        val_templates.add(x.template)
    rows=defaultdict(list)
    for row in read_rows(path,'train'):
        y=row.pop('target')
        x=dialog(row)
        assert x.uid not in val_ids
        rows[x.uid].append((x,y))
    keep=[]
    for block in rows.values():
        if len({(x.group,x.v,y) for x,y in block})>1 or block[0][0].group in forbidden:
            continue
        keep.append(block[0])
    chats,targets=zip(*keep)
    assert len(chats)==19861 and len(val_ids)==3621
    print('Unique train IDs',len(chats),'templates',len(set(x.template for x in chats)),
          'train rows sharing a template with val',sum(x.template in val_templates for x in chats),flush=True)
    return list(chats),np.asarray(targets,object),val_templates

def folds(chats, y, subset, n, seed, strict=True):
    groups=np.array([chats[i].template if strict else chats[i].group for i in subset])
    labels=np.array([chats[i].v+str(y[i]!=NONE) for i in subset])
    cv=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
    for a,b in cv.split(labels,labels,groups):
        assert set(groups[a]).isdisjoint(groups[b])
        yield subset[a],subset[b]

# Candidate parsing and lexical indicators retained from experiments 02 and 04.
# No learned dictionary of labelled price strings and no earlier model scores.


MASK = re.compile(r'<[^<>\n]{1,70}>|\\u[\da-fA-F]{4}')
SPACE = r'[ \u00a0\u202f]'
NUM = re.compile(r"\d{1,3}(?:[ \u00a0\u202f’']\d{3}(?!\d))+(?:[,.]\d+)?|\d+(?:[.,]\d+)*")
MULT = re.compile(SPACE + r'*(миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тыс(?:яч(?:и|у|а)?)?|тыщ[аиу]?|[ткk])'
                  r'(?=$|[^а-яёa-z]|р(?:уб(?:лей|ля|ль)?)?\b)', re.I)
CUR = re.compile(SPACE + r'*(руб(?:ля|лей|ль)?(?![а-яё])|р(?![а-яё])|₽|\$|€)', re.I)
RANGE = re.compile(r'\s*(?:[-–—]|до)\s*', re.I)

def magnitude(raw, mult):
    s = re.sub(r"[ \u00a0\u202f’']", '', raw).replace(',', '.')
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+', s) or s.count('.') > 1:
        s = s.replace('.', '')
    return float(s) * mult if len(s) <= 16 else 0.

def mentions(s, words):
    items = []
    for num in NUM.finditer(s):
        a, p = num.span()
        ends, factor = {p}, 1
        scale = MULT.match(s, p)
        if scale:
            factor = 10**6 if scale[1].lower().startswith(('м','л')) else 1000
            p = scale.end()
            ends.add(p)
            if s[p:p+1] == '.':
                p += 1
                ends.add(p)
        money = CUR.match(s, p)
        if money:
            p = money.end()
            ends.add(p)
            if money[1][-1].isalpha() and s[p:p+1] == '.':
                ends.add(p+1)
        curr = money[1] if money and money[1] in '$€' else 'rub'
        items.append(dict(a=a, end=max(ends), ends=sorted(ends), raw=num[0],
                          factor=factor, currency=curr, cash=bool(money),
                          word=False, upper=False, lower=False))
    if words:
        for m in words.finditer(s):
            a, b = m.span()
            if any(t['a'] < b and a < t['end'] for t in items):
                continue
            items.append(dict(a=a, end=b, ends=[b], raw='', factor=1, currency='',
                              cash=False, word=True, upper=False, lower=False))
    items.sort(key=lambda t:t['a'])
    for lo, hi in zip(items, items[1:]):
        if RANGE.fullmatch(s[lo['end']:hi['a']]):
            lo['lower'], hi['upper'] = True, True
            if lo['factor'] == 1 and not lo['cash']:
                lo['factor'], lo['currency'] = hi['factor'], hi['currency']
    for t in items:
        t['value'] = magnitude(t['raw'], t['factor']) if t['raw'] else 0.
        # Короткие числа могут означать тысячи или миллионы. Не дописываем разряды.
        t['unit'] = ('word' if t['word'] else
                     'short' if t['factor']==1 and not t['cash'] and t['value'] < 1000
                     else t['currency'])
    return items

# Словари описывают виды вопросов и отношений. Тексты и идентификаторы диалогов не зашиты.
ASK_MONEY = re.compile(r'бюдж|цен[аыеуой]|сумм|стоимост|ден[ье]г|за сколько|поч[её]м|сколько (?:хот|прос|дад|предл|готов)|на что рассчитыва|ваш[ае] предлож')
ASK_SIZE = re.compile(r'размер|метр|площад|объ[её]м|этаж|количеств|сколько (?:вас|чел|гост|лет|штук)|како[ей] (?:число|год|время)|дат[аеуы]\b|возраст|врем[яе]|часов|сколько мест|на когда|пробег')
PRICE_REQUEST = re.compile(r'сколько (?:будет |это )?(?:сто|вы[йх]|получ|возьм)|какая (?:у вас )?(?:цена|стоимость)|подскажите (?:цен|стоим)|рассчит(?:айте|ать)|посчитай|расч[её]т|по (?:цене|стоимости) сориент')
WILL = re.compile(r'бюдж|могу|готов|хотел|хотим|дам\b|даю\b|отдам|соглас|за[бв][еи]р|возьм|куплю|устро|предла[гж]|предложу|по рукам|давайте|край|предел|максимум|потолок|улож|рассчитыва|располага|не более|на руках|выкупите|договорим|сколько уступите за')
REJECT = re.compile(r'дорого|дороговато|не устро|не подходит|не (?:потяну|возьму|готов|укладыва)|многовато|перебор|не стоит|в прайсе|в объявлени|у вас написан')
MEASURE = re.compile(r'^\s*(?:[×хx*]\s*\d|м[²³23]|кв\.?\s*м|(?:кг|гр|см|мм|м|л|шт|штук\w*|км|тонн\w*|литр\w*|чел\w*|минут\w*|час\w*|дн\w*|суток|лет|год\w*|гост\w*|дет\w*|комнат\w*|этаж\w*|мест\w*|стран\w*|стол\w*|окн\w*|пассажир\w*)\b|%|:\d)')
UNIT_PRICE = re.compile(r'^\s*(?:за (?:од\w+|штук\w*|час|метр|кв|сут\w*|день|чел\w*)|[\\/]\s*(?:м|ч|км|шт)|в (?:час|сутки|день))\b')
FIELD = re.compile(r'бюджет(?: на [а-яё ]{1,25}?)?\s*(от|до)?\s*[:=]\s*$')
PHRASE = re.compile(r'[\n!?;]|(?<!\d)[.,]|[.,](?!\d)|\b(?:но|однако|зато)\b')
def context_features(msgs,i,t,left,right,base):
    prior = msgs[i-1][1].lower()[-240:] if i and msgs[i-1][0] else ''
    # После фото или короткой вставки покупателя предыдущий вопрос может быть дальше.
    seller = next((text.lower()[-240:] for role,text in reversed(msgs[max(0,i-3):i]) if role and text.strip()),'')
    amount_q = bool(ASK_MONEY.search(prior))
    size_q = bool(ASK_SIZE.search(prior))
    bare = base['solo'] and not t['word']
    a = PHRASE.split(left[-90:])[-1]
    b = PHRASE.split(right[:75],maxsplit=1)[0]
    phrase = a+' '+b
    offer = bool(WILL.search(phrase))
    direct = bool(re.search(r'\b(?:за|по|до|дам|могу|готов[аы]?|на|даю|хочу|хотим|предел|бюджет|предлагаю|максимум|цена)\s*[:=]?\s*$',a[-30:]))
    quote = bool(PRICE_REQUEST.search(left[-110:]+' '+right[:110]))
    money = t['cash'] or t['factor']>1
    size = bool(MEASURE.search(right) or re.search(r'\d\s*[xх×*]\s*$|(?:размер|площадь|количество|возраст|пробег|сколько комнат|сколько санузлов)\s*[:=]?\s*$', left))
    time_ref = base['date'] or base['clock'] or base['year'] or base['units']
    field = FIELD.search(left[-70:])
    reject = bool(REJECT.search(phrase))
    budget = bool(BUDGET.search(phrase) or re.search(r'улож|ориентир|хватит|в районе|в пределах|до суммы',phrase))
    unit_price = bool(UNIT_PRICE.search(right))
    sep = bool(re.search(r'(?:цен[ау]|сумм[ау]|стоимость|оплата|денег)\s*[:=]?\s*$',left))
    own = offer or budget or bool(field)
    return dict(
        q_money=bare and amount_q, q_size=bare and size_q and not amount_q,
        q_indirect=bare and not prior and bool(ASK_MONEY.search(seller)),
        q_offer=amount_q and (direct or money or offer),
        q_quantity=size_q and size, q_unitless=bare and not money and not amount_q,
        local_offer=offer, offer_link=direct and offer, offer_cash=offer and money,
        offer_measure=offer and size, bid_end=offer and base['at_end'],
        amount_label=sep, budget_near=budget, budget_number=budget and not size,
        price_unit=unit_price and (money or direct or own),
        budget_upper=budget and base['high'], budget_lower=budget and base['low'],
        budget_field=bool(field), field_to=bool(field and field[1]=='до'),
        field_from=bool(field and field[1]=='от'), volume=size,
        request=quote and not own, request_volume=quote and (size or time_ref),
        time_without_bid=time_ref and not (own or direct or money),
        repeat_question=base['repeat_seller'] and base['question'] and not own,
        refused=reject, refused_quote=reject and base['repeat_seller'],
        unit_or_count=size and not unit_price and not money,
        extra_payment=bool(EXTRA.search(phrase)) and not own,
        labelled_discount=bool(re.search(r'(?:скидк[ау]|скин\w*|уступ\w*|доставк[ауи]|доплат\w*)\s*(?:на|в)?\s*$',a)),
        competing=bool(re.search(r'наш[её]л|в другом|у друг|у сосед|мне предл|по прайсу|брал за',a)),
        bargain_question=direct and base['question'] and not quote,
        service_action=bool(re.search(r'сделаете|сможете|отвез[её]те|согласны|выкупите|возьм[её]те|уложимся|договоримся',phrase)) and (direct or money)
    )

BID = re.compile(r'заб[еи]р|возьм|куп[ил]|отда[йдте]|продад|предла[гж]|предлож|дам\b|готов|договор|устро|соглас|торг|реально')
BUDGET = re.compile(r'бюдж|макси?м|предел|располага|рассчит|не более|потолок|на руках')
EXTRA = re.compile(r'скид|скин|сброс|уступ|достав|доплат|обмен|пересыл|дешевле|дороже')
UNIT = re.compile(r'^\s*(?:лет|год\w*|час\w*|мин\w*|штук\w*|шт|кг|км|см|м[²2]?|л|мл|чел\w*|кв|дн\w*|день|руб/м|раз\w*|январ\w*|феврал\w*|март\w*|апрел\w*|мая|ию[нл]\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\b|^\s*[%:]')
LEAD = re.compile(r'\b(?:за|до|дам|даю|готов[аы]?|по|предлагаю|заберу|куплю|возьму|максимум|бюджет|есть|за наличку)\s*[:=]?\s*$')
LEX = re.compile(r'[a-zа-яё]+|\d+|[₽$€%?]')
INTER = ['solo','money','multi','units','limit','bid','lead','extra','high','date','left_extra','word']

def lexical(s, prefix):
    return ' '.join(prefix + ('NUM' if w.isdigit() else w) for w in LEX.findall(s.lower()))

def turn_context(msgs, i, step):
    j = i + step
    if not 0 <= j < len(msgs):
        return ''
    role, s = msgs[j]
    prefix = ('prev' if step < 0 else 'next') + ('S_' if role else 'B_')
    return lexical(s[-120:] if step<0 else s[:120], prefix)

def observations(c, words):
    msgs = [(r, MASK.sub(lambda m: ' '*len(m[0]), s)) for r,s in c.turns]
    mentions_all = [(i,t) for i,(role,s) in enumerate(msgs) if not role
                    for t in mentions(s, words)]
    seller = {m.group() for role,s in msgs if role for m in NUM.finditer(s)}
    result = []
    for i,t in mentions_all:
        a, end, value = t['a'], t['end'], t['value']
        s = msgs[i][1]
        left, right = s[max(0,a-160):a].lower(), s[end:end+160].lower()
        l, r = left[-38:], right[:38]
        ctx = l + ' ' + r
        rivals = [u for _,u in mentions_all if u['unit']==t['unit'] and u['value']>0]
        higher_offer = any(u['value'] > value and u['unit']==t['unit'] and
                           LEAD.search(msgs[j][1][:u['a']].lower()[-30:]) for j,u in mentions_all)
        lex = ' '.join((turn_context(msgs,i,-1), lexical(left,'l_'), 'PRICE',
                        lexical(right,'r_'), turn_context(msgs,i,1)))
        chars = re.sub(r'\d+', '0', l[-28:]+' <#> '+r[:28])
        digits = sum(ch.isdigit() for ch in t['raw'])
        solo = not (left+right).strip(' \n\r\t.,?!-+₽')
        common = dict(solo=solo, lead=bool(LEAD.search(l)), bid=bool(BID.search(ctx)),
                      limit=bool(BUDGET.search(ctx)), extra=bool(EXTRA.search(ctx)),
                      left_extra=bool(EXTRA.search(l[-17:])), units=bool(UNIT.search(right)),
                      date=bool(re.fullmatch(r'\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?', t['raw'])),
                      clock=bool(re.match(r'\s*:\d',r) or re.search(r'\d:\s*$',l)),
                      year=1900<=value<=2035, word=t['word'], short=t['unit']=='short',
                      high=t['upper'], low=t['lower'], decimal=bool(re.search('[.,]',t['raw'])),
                      at_end=not r.strip(' \r\n\t.,?!'), question='?' in r, first=i==0,
                      position=i/max(1,len(msgs)-1), previous=any(j<i for j,_ in mentions_all),
                      repeat_seller=t['raw'] in seller, price_rank=sum(u['value']<value for u in rivals)/max(1,len(rivals)-1),
                      higher=higher_offer, length=min(9,digits)/9, logval=math.log1p(value)/16,
                      is_big=digits>=4, is_tiny=digits<=2,
                      only_number=solo and not t['word'], many=len(mentions_all)>1)
        intent = context_features(msgs,i,t,left,right,common)
        common.update({'ctx_'+k:bool(v) for k,v in intent.items()})
        for b in t['ends']:
            raw = c.turns[i][1][a:b]
            f = dict(common, money=t['cash'] and b>=end-int(s[end-1]=='.'),
                     multi=t['factor']>1 and b>a+len(t['raw']), full=b==end,
                     skipped_unit=b<end and s[b:end]!='.', period=raw.endswith('.'),
                     spaced=any(ch.isspace() for ch in raw), explicit=bool(re.search(r'[а-яёa-z₽$€]',raw,re.I)))
            result.append((raw, i, a, b, value, t['unit'], lex, chars, f))
    return result

S = r'[ \u00a0\u202f]'
WORD_N = (r'(?:нол[ья]|один|одну|одна|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|'
          r'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|'
          r'восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|'
          r'восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|'
          r'восемьсот|девятьсот|двухсот|тр[её]хсот|четыр[её]хсот|пятисот|полтора|полторы)')
SCALE = r'(?:тыс(?:яч(?:[аиу])?)?|тыщ[аиу]?|миллион(?:а|ов)?|млн|лям(?:а|ов)?)'
CASH = r'(?:руб(?:л(?:ей|я|ь))?|р|₽)'
UNITS = r'(?:тыс(?:яч[аиу]?)?|тыщ[аиу]?|[ткk])'
# Упоминания, которые прежний генератор мог разрезать на несколько частей.
JOIN = [
 ('millions', re.compile(r'(?<![\d.,])(?:\d{1,2}'+S+r'*(?:миллион(?:а|ов)?|млн|мил|лям[а]?|м)|миллион|лям)'+S+
                           r'*\.?'+S+r'*\d{2,3}(?:[. ]\d{3})?(?:'+S+r'*'+UNITS+r'(?:\.?'+S+r'*'+CASH+r')?)?(?!\w)',re.I)),
 ('grouped', re.compile(r'(?<![\d.,])\d{4,6}'+S+r'+000(?:'+S+r'*'+CASH+r')?(?!\d)',re.I)),
 ('prefix', re.compile(r'\b(?:тысяч[иа]?|тыс\.?|тыщ[аи]?)'+S+r'+(?:за'+S+r'+)?\d{1,3}(?:[.,]\d+)?(?!\d)',re.I)),
 ('written', re.compile(r'(?<!\w)(?:(?:'+WORD_N+'|'+SCALE+r')'+S+r'+){1,5}(?:'+WORD_N+'|'+SCALE+r'|рублей|рубля|рубль)\b',re.I)),
 ('mixed', re.compile(r"(?<![\d.,])\d{1,2}['’]\d{1,2}(?![\d.,])",re.I)),
 ('mshort', re.compile(r'(?<![\d.,])\d{1,2}(?:[.,]\d{1,3})?'+S+r'*м(?:\.?'+S+r'*р)?(?![а-яёa-z\d²³])',re.I)),
]
BAREWORD=re.compile(r'(?<!\w)'+WORD_N+r'(?!\w)',re.I)
NUMERIC = re.compile(r'\d+(?:[.,]\d+)*')
PERIOD = re.compile(r'(?:т|млн|тыс)\.\s*р(?:уб)?$',re.I)
MONTH = re.compile(r'\s*(?:/\s*мес(?:яц)?\b|\+\s*к\.?\s*у\b)',re.I)
JOIN_BID = re.compile(r'бюдж|максим|предел|улож|готов|за\s*$|можем|предла[гж]|предлож|налич|договор|куп[лчи]|заб[еи]р|отда[мйдте]|рассмотр|соглас|возьм|устро|хотел|могу|дам\b|продад|уступ|на руках|рассчитыва|позволить|дадите|реально|хватит|край|потолок|денег|тысяч|млн')
def join_spans(s,v):
    spans=[]
    for kind,rx in JOIN:
        if kind in ('millions','mshort') and v not in ('Realty','Transport'):
            continue
        for m in rx.finditer(s):
            a,b=m.span()
            if kind=='mshort' and (re.search(r'(кв\.?|площадь|длин[аы]|высот[аы]|ширин[аы])\s*$',s[:a],re.I)
                                    or not (LEAD.search(s[max(0,a-30):a].lower()) or JOIN_BID.search(s[:a].lower()[-55:]+' '+s[b:].lower()[:55]) or
                                            not (s[:a]+s[b:]).strip(' .!?'))):
                continue
            if kind=='written' and not (re.search(SCALE+'|рубл',m[0],re.I) or
                                       re.search(r'сот|ста|сто|двести|триста|ста\b|дцать|сят|сорок',m[0],re.I)):
                continue
            spans.append((a,b,kind))
    return spans

def hit(pattern, text):
    return re.search(pattern,text) is not None

def clean(s):
    return re.sub(r'\s+',' ',re.sub(r'<[^>]*>|\\u[0-9a-f]{4}',' ',s.lower().replace('ё','е'))).strip()

EVENT_BREAK=re.compile(r'(?:[!?;\n]|(?<!\d)[.,]|[.,](?!\d)|\b(?:однако|зато|хотя|но)\b)')
EVENT_OFFER=r'\b(?:да[юм]|давайте|предлаг(?:аю|аем)|предлож(?:у|им)|могу (?:дать|предложить|отдать|заплатить|предоставить)|заплач[уим]|покупа[юем]|купл[юя]|купим|заб[еи]р[уеё]м?|бер[уеё]м?|возьм[уеё]м?|взял[аи]? бы|отдал[аи]? бы|соглас(?:ен|на|ны)|по рукам|приед[уеи]м?|оформл[юя]|договоримся|договориться|отда[сшд]\w*|отдадите|продадите|уступит\w*|готов[аы]?|сним[уе]м?|забрал[аи]? бы|забрать|приобрест[ьи]|купить|рассмотрит\w*|рассмотрите|возьмете|устроит)\b'
EVENT_BUDGET=r'бюджет|потолок|предел|рассчитыва|рассчит[аы]|потян[уе]|максимум|максимально|край(?:няя|ний|нее)?\b|в наличии|на руках|налич(?:н|к)|не (?:больше|выше|дороже|более)|накопил|деньги есть|есть (?:только|всего)|позволить|впиш[уе]|уложи|ориентиру|наб[еи]р[уе]|больше нет|наскр[еа]б|собра[лт]|реальн\w* цен|цену вижу|окончательн'
EVENT_REJECT=r'\bне (?:могу|выходит|готов|смогу|заб[ие]|хочу|буду|дам\b|дорос|устраива|подход|стоит|соглас|потян|интерес|пойд|получится|по карману)|за рамк|вы[хш]\w+ за|неадекват|слишком|дорог(?:овато|о|ая)\b|дороговат|многовато|перебор|переплат|не хват'
CITE=r'предложили|предлагали|предлагают|предложено|наш[ео]л[аи]?|нашли|нашла|покупал|купил[аи]?\b|взял[аи]?(?! бы)\b|видел[аи]?|отдали|продают|отдают|друг(?:ие|ая|ом|их)|дешевле есть|у сосед|на рынке|по рынку|просят|уехал[оаи]? за|уже (?:прода|куп)|платил|брали|обошл|говорил|конкурент|можно найти|нов\w* сто|на озон|в магазин|предлагаете|вы просите|по объявлен|в объявлен|написано|указан|сказал[аи]?|ваша цена|вашу цену'
QUERY=r'сколько (?:вы |б[ыи] |вам |денег )?(?:готов|хот|жел|дад|мож|дае|предл|край|рассчит|прос|нужн|будет)|ваш\w* (?:цен|предлож|бюджет|ставк)|предложите|бюджет|на какую (?:цену|сумму)|какая (?:ваша )?(?:цена|сумма)|по какой цен|цен[уа].{0,10}(?:видите|желаете|хотите)|желаем\w+ цен|сколько за'
DECLINE=r'^(?:нет\b|мал[ао]|не[,. ]|откажусь|дорого|извините|низк|ну нет|забирайте|без торга|[а-я]*\s*минимум|к сожалению|не интерес|дешево|вы шутите|цена оконч|торг|сам бы|край\b|давайте|соглас[ен]|хорошо\b|ок\b)'
EVENT_MEASURE=r'градус|температур|размер|марка|модель|диагональ|памят|мощност|длина|высота|ширина|пробег|метраж|площадь|какой (?:год|срок|вес|этаж)|сколько (?:лет|штук|человек|комнат|метр|дней|кв|суток|часов)|количеств|километр|какого (?:года|числа)|по времени|во сколько|какая дата|какое число'
EVENT_TRADE=r'выкуп|скуп[кали]|хочу продать|сколько дадите|прода[мют]|покупаете|желаемая цена|готовы (?:забрать|взять)|принимаете|за сколько возьмете'
EVENT_FEE=r'(?:скидк\w*|скин\w*|доплат\w*|за доставк\w*|доставка|комисси\w*|залог\w*|остаток|предоплат\w*|взнос\w*|сброс\w*|сниз\w*|на ремонт)\s*(?:на|в|по|в размере|стоит|будет|еще|около)?\s*[+=:\-]?\s*$'
EVENT_RATE=r'(?:/|за |в |на |одно? |одн[ау] |кажд\w* )(?:сут\w*|час|день|минут\w*|месяц|мес\b|гостя|человека|слайд|карточк\w*|штук\w*|фото\w*|смен\w*|квадрат\w*|погон\w*|метр\w*)'
FIX=r'опечат|перепута|то есть|имел[аи]? в ?вид|поправка|ошиб(?:ка|ся|лась)|точнее|неправильно|т[. ]е[. ]|ой[ ,!]'

def cue(talk, clean_msgs, iab, v, flags):
    i,a,b=iab
    orig=talk[i][1]
    name=orig[a:b].lower()
    L=clean(orig[:a][-120:])
    R=clean(orig[b:][:120])
    left=EVENT_BREAK.split(L)[-1].strip()
    right=EVENT_BREAK.split(R)[0].strip()
    scope=left+' @ '+right
    local=L[-48:]+' @ '+R[:48]
    def near(side,step):
        return next((clean_msgs[j] for j in range(i+step,len(talk) if step>0 else -1,step)
                     if talk[j][0]==side and clean_msgs[j]),'')
    prev=near(True,-1)[-165:]
    reply=near(True,1)[:165]
    last=near(False,-1)[-100:]
    later=near(False,1)[:100]
    money=hit(r'руб|[₽€$]|мил|мл|тыс|тыщ|\d\s*[ктрk]\.?\s*$|лям',name)
    bare=len((L+R).strip(' ,.?!-:'))<4
    short=len(L+R)<27
    directed=hit(r'(?:\bза|\bпо|\bдо|\bна|ближе к|около|в районе|отдам|дам|давай(?:те)?|хотя бы|цена|наличными|максимум|готов\w*|предлож\w*|бюджет|есть|могу|сумм[ауе])\s*[:=-]?$',L)
    bid=hit(EVENT_OFFER,scope)
    budget=hit(EVENT_BUDGET,scope)
    cash=hit(r'(?:у (?:меня|нас)|есть|имею|располага\w*|в наличии|с собой|собрали|налик|наличка|насобир\w*|найду|позволить себе|могу дать)\s*(?:всего|ровно|только|пока|на руках|сейчас|где то|примерно|в районе)?\s*[:\-]?\s*@|@\s*(?:есть|на руках|наличными|сразу|наличкой|могу дать|найду|соберу|потяну|мой бюджет)',local)
    anchor=hit(r'(?:до|за|по|от|ближе к|край|цена|предлож\w*|на|есть|бюджет)\s*[:=\-]?\s*@',local)
    other=hit(CITE,scope)
    reject=hit(EVENT_REJECT,scope) and not hit('не дороже|не дорог|не больше|не против|не выше',scope)
    ask=hit(QUERY,prev)
    response=hit(DECLINE,reply)
    echo=bool(name.strip()) and name in prev
    sale=hit(r'отда[мю]|продам|продаю|за сколько купите|хочу получить|отдать|заберете|возьмете|дадите',scope)
    bought=hit(r'мне (?:уже |тут )?.{0,30}(?:предложили|предлагали)|уже наш|наш[ел]\w* уже|они |фирм[аы] |там за|в друг|нашел за|купил за|стоит новый|брал за',local)
    peer=bare and hit(CITE+'|фирма|они |им |там ',last)
    correction=hit(FIX,L[-42:])
    withdrawn=hit(FIX,later[:38]+' '+R[:40]) and hit(r'\d',later+' '+R)
    trade=flags[0]
    seller=flags[1]
    rate=hit(EVENT_RATE,scope) or hit(r'\b[а-я]а сут(?:ки|ок)',R[:15])
    confirm=hit(r'верно|правильно|все так|если да|записаться|запишите|заброниру|это окончательн|так же|это цена',local)
    formal=hit(r'не (?:стоит|могу|смогу|готов|буду)|выходит за|слишком|дорого\b|дороговат|не подходит|перебор|завышен',local)
    compare=hit(r'реально ли|действительно|так и есть|это за |это (?:цена|сумма)|что (?:значит|входит)|указан|написано|просят|фейк|продают|уточнить|за что|это (?:с |за )|по факту',local+' '+later[:45])
    prior=hit(r'цена|бюджет|предлож|сколько|стоим|денег|дорого|торг|рубл|дешев|уступ|ден[ье]|заберу',prev+' '+reply)
    fee=hit(EVENT_FEE,L) or hit(r'^(?:доплат|скидк|скин|залог|за доставк|сверху|предоплат|комисси)',R)
    unit=hit(r'^(?:[°%×*]|[хx:]\s*\d|(?:лет|см|м[²³23]?|кв|квадрат\w*|метр\w*|градус\w*|км|л|кг|гб|gb|шт\w*|чел\w*|этаж\w*|дней|час\w*|года?|минут\w*|числа|комнат\w*|человек|сот\w*|сут\w*|фото\w*)\b)',R) or hit(r'(?:номер|код|артикул|год|размер|градус\w*|телефон|пробег|ширина|мощность|память|температура|дом|корпус|количество|фото|версия|[×хx*])\s*[:\-]?$',L)
    spec=short and hit(EVENT_MEASURE,prev+' '+last) and not ask
    model=hit(r'(?:[a-z]{2,}|айфон|самсунг|тойота|ваз|телевизор|марка|марку|модель|телефон|редми|ноутбук|машина|пежо|айпад|процессор|бмв|видеокарт\w*)\s*[\w\-]{0,8}$',L) or hit(r'[a-zа-я]{2,}\d+$',orig[:b].lower()) and not anchor
    date=hit(r'^(?:19|20)\d\d$|^\d{1,2}[.:/]\d{1,2}$',name)
    almost=hit(r'\b(?:ближе к|в районе|до|примерно|желательно|плюс минус|порядка) @',scope)
    range_end=hit(r'\d[\d .,а-я]{0,10}[-–—]\s*$',L)
    range_start=hit(r'^[-–—]\s*\d',R)
    firm=hit(r'(?:край|максимум|потолок|цена|по деньгам|на руках|предел|в наличии|могу предложить|бюджет|могу дать|цена устроит|цена будет|цену вижу|по сумме|окончательно|наличными|наличкой|нал)\b',local)
    active=hit(r'заб[ие]р[уе]|куплю|готов[ыа]? (?:купить|взять|приобрести|забрать|заплатить|на )|отдадите|дам\b|заплачу|уступите|купим|продадите|приеду|беру|предлагаю|хочу за|хочу по',local)
    request=hit(r'^(?:можно|а можно|подскажите|это|а это|сколько|за что|у вас|как|что|цена|почему|получается)\b',L)
    return dict(bare=bare,short=short,money=money,directed=directed,bid=bid,budget=budget,cash=cash,anchor=anchor,
                other=other,reject=reject,ask=ask,response=response,echo=echo,sale=sale,bought=bought,peer=peer,
                correction=correction,withdrawn=withdrawn,trade=trade,seller=seller,rate=rate,confirm=confirm,
                formal=formal,compare=compare,prior=prior,fee=fee,unit=unit,spec=spec,model=model,date=date,
                almost=almost,range_end=range_end,range_start=range_start,firm=firm,active=active,request=request,
                near_ask=short and ask,
                price_unit=money and rate,question='?' in orig[b:b+22],neg_reply=bare and response,
                first=i==0,position=i/max(len(talk)-1,1),reply_empty=not reply,clarify=hit(r'что|уточн|в смысле|не понял',reply[:24]),
                very_short=len(talk)<4,numbers=min(len(re.findall(r'\d+',orig)),7)/7,
                alts=hit(r'\d',later),prevnum=hit(r'\d',last),selnum=hit(r'\d',prev),nextnum=hit(r'\d',reply),
                long_msg=len(orig)>135,has_money=hit(r'руб|тыс|₽|мил|млн',local),count_text=min(len(talk),50)/50,
                in_reply=hit(r'(?:откажусь|дорого|мало|дешево|минимум|маловато|за столько|предлагаете|предложение|вашу цену|меньше|торг)',reply))

# Multiword numbers and unit variants. No sample labels are used here.
WRITTEN = re.compile(r'(?<!\w)(?:'+WORD_N+r'|'+SCALE+r'|сотк[ау]|полмиллиона)'
                     r'(?:[ \u00a0]+(?:'+WORD_N+r'|'+SCALE+r'|'+CASH+r')){0,4}(?!\w)',re.I)
FORM = re.compile(r'(?:миллион\w*|млн|тыс\w*|тыщ\w*|тр|руб\w*|₽|[ктрk])\.?$',re.I)
EDGE = re.compile(r'(?:\d|[а-яёa-z])',re.I)

def mentions6(chat):
    talk=[(role,MASK.sub(lambda m:' '*len(m[0]),s)) for role,s in chat.turns]
    msgs=[clean(t) for _,t in talk]
    obs=observations(chat,WRITTEN)
    if not obs:
        return []
    roles=tuple(hit(EVENT_TRADE,' '.join(m for m,t in zip(msgs,talk) if t[0]==side))
                for side in (False,True))
    by_text=defaultdict(list)
    joined={}
    seen=set()
    for text,i,a,b,x,unit,lex,chars,raw in obs:
        s=talk[i][1]
        if i not in joined: joined[i]=join_spans(s,chat.v)
        spans=[(a,b,'base')]
        for u,w,kind in joined[i]:
            if u<=a and w>=b and w-u>b-a:
                spans.append((u,w,kind))
        rent=MONTH.match(s,b) if chat.v=='Realty' else None
        if rent:spans.append((a,rent.end(),'rent'))
        for lo,hi,tag in spans:
            if (i,lo,hi) in seen:continue
            seen.add((i,lo,hi))
            text=chat.turns[i][1][lo:hi]
            if not text.strip() or text.strip()!=text:continue
            prev=next((msgs[k] for k in range(i-1,-1,-1) if talk[k][0] and msgs[k]),'')
            after=next((msgs[k] for k in range(i+1,len(msgs)) if talk[k][0] and msgs[k]),'')
            left,right=s[:lo].lower(),s[hi:].lower()
            clues=cue(talk,msgs,(i,lo,hi),chat.v,roles)
            nums=re.findall(r'\d+',text)
            d={**raw,**{'event_'+k:v for k,v in clues.items()}}
            d.update({key:tag==key for key in ('base','rent','written','millions','grouped','mshort','prefix','mixed')})
            d.update({v:chat.v==v for v in CATS})
            d.update(amount_form=bool(FORM.search(text)),dot=text.endswith('.'),
                     shortdot=bool(PERIOD.search(text.rstrip('.'))),len_text=min(25,len(text))/10,
                     zero_end=text.rstrip(' .₽ртк').endswith('0'),two_zeros=bool(nums and nums[-1].endswith('00')),
                     long_number=any(len(m)>=7 for m in nums),
                     decimal_sep=',' in text,dotted='.' in text,starts=lo==0,ends=hi==len(s),
                     before_letter=bool(EDGE.match(left[-1:])),after_letter=bool(EDGE.match(right)),
                     buyer_question='?' in s,seller_question='?' in prev,reply_question='?' in after,
                     before_price=bool(ASK_MONEY.search(prev)),reply_price=bool(ASK_MONEY.search(after)),
                     ask_quantity=bool(ASK_SIZE.search(prev)),reply_quantity=bool(ASK_SIZE.search(after)),
                     quoted_num=bool(nums and nums[0] in NUM.findall(prev)),
                     mentions_again=bool(nums and nums[0] in NUM.findall(after)),
                     buyer_only=not prev and not after,logsize=math.log1p(len(s))/6,
                     logleft=math.log1p(lo)/6,logright=math.log1p(len(s)-hi)/6,
                     other_nums=min(6,len(NUM.findall(left+' '+right)))/6)
            # Normalize numbers in the text branch. Do not memorize literal offers or chat IDs.
            norm=lambda u:re.sub(r'\d+','0',u.lower().replace('ё','е'))
            context=norm(left[-39:])+' <#> '+norm(right[:39])
            context+=' ^ '+norm(prev[-26:])+' $ '+norm(after[:26])
            tokens=lex+' '+lexical(prev[-125:],'ask_')+' '+lexical(after[:125],'reply_')
            tokens+=' '+lexical(left[-17:],'nearL_')+' '+lexical(right[:17],'nearR_')
            by_text[text].append((i,lo,hi,d,tokens,context))
    result=[]
    for name,observed in by_text.items():
        i,a,b,d,_,_=observed[0]
        if len(observed)>1:
            d={k:max(r[3][k] for r in observed) for k in d}
        d.update(repeats=math.log(len(observed)),n_options=math.log(len(by_text)),
                 has_sibling=any(other!=name and (name.startswith(other) or other.startswith(name)) for other in by_text))
        result.append((name,(i,a,b),d,' '.join(r[4] for r in observed[:4]),' | '.join(r[5] for r in observed[:4])))
    return result

def hashed(texts,kind):
    settings=dict(analyzer='char',ngram_range=(3,4)) if kind=='chars' else dict(
        analyzer='word',ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
    vec=HashingVectorizer(n_features=2**17,norm=None,alternate_sign=False,dtype=np.float32,**settings)
    return vec.transform(texts).tocsr()

class Matrix:
    def __init__(self,chats):
        self.chats=chats
        self.v=np.array([x.v for x in chats],object)
        self.names=[];self.spans=[]
        keys=None
        words=[];chars=[];dense=[];ids=[]
        for j,chat in enumerate(chats):
            for name,span,d,w,t in mentions6(chat):
                if keys is None:keys=list(d)
                assert list(d)==keys
                self.names.append(name)
                self.spans.append(span)
                words.append(w);chars.append(t)
                dense.append(tuple(d.values()))
                ids.append(j)
        self.X=np.array(dense,np.float32)
        self.keys=keys
        self.groups=np.array(ids,dtype=int)
        self.count=np.bincount(self.groups,minlength=len(chats))
        self.names=np.array(self.names,object)
        self.words=hashed(words,'words')
        self.chars=hashed(chars,'chars')
        self.and_flags=self.X[:,[keys.index(k) for k in INTER+[
            'event_ask','event_response','event_bid','event_cash','event_trade','event_sale',
            'event_reject','event_other','event_firm','event_rate','ctx_offer' if 'ctx_offer' in keys else 'event_confirm']]]
        self.cat=self.X[:,[keys.index(k) for k in CATS]]
        print('Feature matrix',len(chats),self.X.shape,'dialogs with candidates',int((self.count>0).sum()),flush=True)

    def positions(self,subset):
        use=np.zeros(len(self.chats),bool)
        use[subset]=True
        return np.flatnonzero(use[self.groups])

    def dense(self,idx):
        cross=(self.and_flags[idx,:,None]*self.cat[idx,None,:]).reshape(len(idx),-1)
        return np.column_stack([self.X[idx],.55*cross])

def tfidf(train,valid):
    # A fixed hash is safe to precompute. IDF and frequency filtering are fit on this fold.
    keep=np.flatnonzero(np.bincount(train.indices,minlength=train.shape[1])>=3)
    a=train[:,keep];b=valid[:,keep]
    t=TfidfTransformer(sublinear_tf=True)
    return t.fit_transform(a),t.transform(b)

HEADS=('Words','Context','Structure')
def adjust_group(z,g):
    starts=np.r_[0,np.flatnonzero(np.diff(g))+1]
    sizes=np.diff(np.r_[starts,len(g)])
    peak=np.maximum(0.,np.maximum.reduceat(z,starts))
    e=np.exp(z-np.repeat(peak,sizes))
    denom=np.exp(-peak)+np.add.reduceat(e,starts)
    return e/np.repeat(denom,sizes),peak+np.log(denom)

def conditional(A,y,g,B,h):
    """Multinomial price ranking. Each dialogue includes a NONE option of logit zero."""
    def bias(ids):
        cnt=np.bincount(ids)
        return -np.log(cnt[ids])
    base=bias(g)
    A=sp.hstack([A,np.ones((A.shape[0],1))],format='csr',dtype=np.float64)
    def loss(w):
        z=A@w+base
        p,Z=adjust_group(z,g)
        penalty=1.7
        grad=A.T@(p-y)
        grad[:-1]+=penalty*w[:-1]
        return Z.sum()-z@y+.5*penalty*(w[:-1]@w[:-1]),grad
    est=minimize(loss,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=145,maxcor=7,ftol=2e-7,gtol=1e-4))
    if not est.success and est.status!=1: raise RuntimeError(est.message)
    score=B@est.x[:-1]+est.x[-1]+bias(h)
    return adjust_group(score,h)[0]

def numeric_boost(seed=SEED,iterations=138):
    return HistGradientBoostingClassifier(max_iter=iterations,learning_rate=.078,
            max_leaf_nodes=13,l2_regularization=3.0,min_samples_leaf=28,
            early_stopping=False,random_state=seed)

def linear(C):
    return LogisticRegression(C=C,solver='liblinear',max_iter=170,tol=3e-4,random_state=SEED)

def base_predict(train,y,tr,val,va):
    """The held-out labels are deliberately absent from this interface."""
    assert {train.chats[i].uid for i in tr}.isdisjoint(val.chats[i].uid for i in va)
    assert train.keys==val.keys
    a=train.positions(tr)
    b=val.positions(va)
    g=train.groups[a]
    h=val.groups[b]
    target=(train.names[a]==y[g]).astype(float)
    # Missing targets do train the candidate classifier. Exclude such dialogues
    # from the listwise objective to avoid teaching it a false NONE.
    keep=(y[g]==NONE)|(np.bincount(g,weights=target,minlength=len(y))[g]>0)
    dense_a=train.dense(a)
    dense_b=val.dense(b)
    words_a,words_b=tfidf(train.words[a],val.words[b])
    x=sp.hstack([words_a*4.5,sp.csr_matrix(dense_a*.52)],format='csr')
    z=sp.hstack([words_b*4.5,sp.csr_matrix(dense_b*.52)],format='csr')
    prob_word=linear(.53).fit(x,target).predict_proba(z)[:,1]
    del x,z
    char_a,char_b=tfidf(train.chars[a],val.chars[b])
    x=sp.hstack([words_a*2.8,char_a*4.1,sp.csr_matrix(dense_a*.65)],format='csr')
    z=sp.hstack([words_b*2.8,char_b*4.1,sp.csr_matrix(dense_b*.65)],format='csr')
    del words_a,words_b,char_a,char_b
    prob_ctx=conditional(x[keep],target[keep],g[keep],z,h)
    del x,z
    tree=numeric_boost().fit(train.X[a],target)
    prob_tree=tree.predict_proba(val.X[b])[:,1]
    return b,np.column_stack([prob_word,prob_ctx,prob_tree])

def first_stage(f,y,tr,ev,va,n,seed,strict):
    inner=np.full((len(f.groups),len(HEADS)),np.nan)
    for sub,held in folds(f.chats,y,tr,n,seed,strict):
        ix,values=base_predict(f,y,sub,f,held)
        assert np.isnan(inner[ix]).all()
        inner[ix]=values
    a=f.positions(tr)
    assert np.isfinite(inner[a]).all()
    b,external=base_predict(f,y,tr,ev,va)
    return a,inner[a],b,external

def group_views(groups):
    ids,loc,cnt=np.unique(groups,return_index=True,return_counts=True)
    assert np.all(np.diff(groups)>=0)
    def top(p):
        mx=np.maximum.reduceat(p,loc)
        return np.minimum.reduceat(np.where(p==np.repeat(mx,cnt),np.arange(len(p)),len(p)),loc)
    return ids,loc,cnt,top

def clipped(p):
    return logit(np.clip(p,.001,.999))

def level_two(f,idx,scores):
    """Each example refers to a candidate. Competitors must be in the same chat."""
    ids,loc,cnt,top=group_views(f.groups[idx])
    mean=scores.mean(1)
    features=[mean,clipped(mean),scores.std(1),scores.max(1),scores.min(1)]
    for p in [*scores.T,mean]:
        best=top(p)
        peak=np.repeat(p[best],cnt)
        rival=p.copy()
        rival[best]=0.
        runner=np.maximum.reduceat(rival,loc)
        rival=peak.copy()
        rival[best]=runner
        features.extend([p,clipped(p),p-rival,peak,rival,p==peak,clipped(p)-clipped(rival),
                         np.repeat(np.add.reduceat(p,loc),cnt)-p])
    s=np.column_stack(features)
    x=f.X[idx]
    champion=top(mean)
    other=x[np.repeat(champion,cnt)]
    cols=[f.keys.index(k) for k in ['length','price_rank','position','money','event_bid','event_cash',
          'event_trade','event_ask','event_reject','event_other','event_fee','ctx_competing',
          'event_response','event_spec','event_range_end','solo','full','period','event_active']]
    diff=x[:,cols]-other[:,cols]
    # One shared calibration curve with shrinkage on category interactions.
    small=np.column_stack([s*.32,x*.55,diff*.65,f.cat[idx]*clipped(mean)[:,None]*.3])
    return small

VARIANTS=HEADS+('Average','Direct','Pair','Group','Fixed','Ensemble')

def predictions(f,rows,positions,scores,fold,cuts):
    groups=f.groups[positions]
    ids,loc,count,top=group_views(groups)
    lines={int(i):dict(chat_id=f.chats[i].uid,vertical=f.chats[i].v,fold=fold,threshold=cuts[f.chats[i].v]) for i in rows}
    for col,values in enumerate(scores.T):
        method=VARIANTS[col]
        leader=top(values)
        alternatives=values.copy()
        alternatives[leader]=-1.
        second=top(alternatives)
        for row in lines.values():row[method]=NONE
        for i,best in zip(ids,leader):
            threshold=lines[i]['threshold'] if method in ('Direct','Pair','Group','Ensemble') else CUTOFF
            if values[best]>=threshold:
                lines[i][method]=f.names[positions[best]]
        if method=='Ensemble':
            for row in lines.values():row.update(best=NONE,second=NONE,score=0.,second_score=0.,span='',n_candidates=0)
            for i,w,u,k in zip(ids,leader,second,count):
                j=positions[w]
                lines[i].update(best=f.names[j],second=f.names[positions[u]] if k>1 else NONE,
                    score=float(values[w]),second_score=float(values[u]) if k>1 else 0.,
                    span=':'.join(map(str,f.spans[j])),n_candidates=int(k))
    return [lines[i] for i in rows]

def performance(rows,methods=VARIANTS):
    out=[]
    for name in methods:
        part=[]
        for v in CATS:
            subset=[(r['target'],r[name]) for r in rows if r['vertical']==v]
            t=sum(a!=NONE for a,b in subset)
            p=sum(b!=NONE for a,b in subset)
            c=sum(a==b!=NONE for a,b in subset)
            extra=sum(a==NONE and b!=NONE for a,b in subset)
            miss=sum(a!=NONE and b==NONE for a,b in subset)
            wrong=t-c-miss
            part.append(dict(model=name,vertical=v,T=t,P=p,C=c,extra=extra,missed=miss,
                             wrong=wrong,errors=wrong+extra+miss,F1=2*c/(t+p) if t+p else 0.))
        out.extend(part)
        out.append(dict(model=name,vertical='Macro',
                  **{k:sum(r[k] for r in part) for k in ['T','P','C','extra','missed','wrong','errors']},
                  F1=float(np.mean([r['F1'] for r in part]))))
    return out

def attach(rows,y):
    for row,truth in zip(rows,y,strict=True):
        row['target']=truth
        v=row['Ensemble']
        row['error']='ok' if truth==v else 'extra' if truth==NONE else 'missed' if v==NONE else 'wrong'

def save(dest,name,rows):
    if not rows:return
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/(name+'.csv')).open('w',encoding='utf-8',newline='') as fw:
        writer=csv.DictWriter(fw,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def assemble_features(f,a,values):
    small=level_two(f,a,values)
    ids,loc,cnt,top=group_views(f.groups[a])
    lead=top(values.mean(1))
    table=np.column_stack([small[lead],np.maximum.reduceat(values,loc,axis=0),
                np.add.reduceat(values,loc,axis=0),np.maximum.reduceat(f.X[a],loc,axis=0)*.35])
    return small,table,ids,loc,cnt

def regular(C):
    return LogisticRegression(C=C,solver='lbfgs',max_iter=240,tol=5e-5)

def heads2(f,y,a,inside,ev,b,external):
    train,features,groups,loc,cnt=assemble_features(f,a,inside)
    test,target_features,held,start,size=assemble_features(ev,b,external)
    exact=f.names[a]==y[f.groups[a]]
    present=np.maximum.reduceat(exact,loc)
    # Model (1) estimates P(exact string). Model (2) separates coverage and
    # within-chat discrimination. Absent spans do not enter the pairwise fit.
    point=regular(.055).fit(train,exact)
    direct=point.predict_proba(test)[:,1]
    gate=regular(.07).fit(features,present).predict_proba(target_features)[:,1]
    winner=np.maximum.reduceat(np.where(exact,np.arange(len(a)),-1),loc)
    correct=np.repeat(winner,cnt)
    rival=np.flatnonzero((correct>=0)&(~exact))
    delta=train[correct[rival]]-train[rival]
    pairs=LogisticRegression(C=.035,solver='lbfgs',max_iter=200,tol=5e-5,fit_intercept=False)
    pairs.fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta)))
    u=pairs.decision_function(test)
    weights=np.exp(u-np.repeat(np.maximum.reduceat(u,start),size))
    conditional_price=weights/np.repeat(np.add.reduceat(weights,start),size)
    hierarchical=np.repeat(gate,size)*conditional_price
    # Sum of targets across the training candidates is one or zero per dialogue.
    grouped=conditional(sp.csr_matrix(train),exact.astype(float),f.groups[a],
                        sp.csr_matrix(test),ev.groups[b])
    return direct,hierarchical,grouped

def cutoffs(f,y,tr,a,inner):
    # Estimate half the achievable F1 from OOF base probabilities on the inner
    # train partition. This estimate requires no meta-model training labels at inference.
    ids,loc,cnt,top=group_views(f.groups[a])
    p=inner.mean(1)
    best=top(p)
    v=f.v[ids]
    cuts={}
    for category in CATS:
        mask=v==category
        order=np.argsort(-p[best[mask]],kind='stable')
        hits=(f.names[a[best[mask]]]==y[ids[mask]])[order]
        positives=np.sum((f.v[tr]==category)&(y[tr]!=NONE))
        ratio=np.cumsum(hits)/(positives+np.arange(1,len(hits)+1))
        cuts[category]=float(np.clip(ratio.max(),.27,.49))
    return cuts

def decide(f,y,tr,a,inside,ev,va,b,external,fold):
    assert {f.chats[i].uid for i in tr}.isdisjoint(ev.chats[i].uid for i in va)
    direct,pair,group=heads2(f,y,a,inside,ev,b,external)
    mean=(direct+pair+group)/3
    cuts=cutoffs(f,y,tr,a,inside)
    scores=np.column_stack([external,external.mean(1),direct,pair,group,mean,mean])
    return predictions(ev,va,b,scores,fold,cuts),cuts

def package(dest,historical):
    files=['answer','predictions_test','thresholds_final']
    for mode in (['historic'] if historical else [])+['strict','val']:
        files.extend(k+'_'+mode for k in ('summary','predictions','errors','intervals'))
        if mode!='val':
            files.extend(k+'_'+mode for k in ('folds','thresholds'))
    with zipfile.ZipFile(dest/'avito_06_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(dest/(name+'.csv'),name+'.csv')
    print('Results',dest/'avito_06_results.zip')

def paired(rows,left,right,reps=5000):
    """Paired bootstrap on fixed predictions within categories."""
    rng=np.random.default_rng(SEED)
    dist=[]
    for cat in CATS:
        v=[r for r in rows if r['vertical']==cat]
        def stats(r):
            truth=r['target']
            return tuple(q for name in (left,right) for q in (
                int(r[name]==truth!=NONE),int(truth!=NONE)+int(r[name]!=NONE)))
        values,counts=np.unique([stats(r) for r in v],axis=0,return_counts=True)
        a,b,c,d=(rng.multinomial(len(v),counts/len(v),size=reps)@values).T
        dist.append(2*c/np.maximum(1,d)-2*a/np.maximum(1,b))
    result=[]
    for cat,z in zip(CATS+('Macro',),dist+[np.mean(dist,axis=0)]):
        low,high=np.quantile(z,[.025,.975])
        result.append(dict(reference=left,model=right,vertical=cat,low=low,high=high,repeats=reps))
    return result

def validate_sources(rows,chats):
    by_id={t.uid:t for t in chats}
    assert len(set(r['chat_id'] for r in rows))==len(rows)
    for row in rows:
        source=by_id[row['chat_id']]
        assert source.v==row['vertical']
        if row['best']!=NONE:
            i,a,b=map(int,row['span'].split(':'))
            side,text=source.turns[i]
            assert not side and text[a:b]==row['best']
        assert row['Ensemble']==(row['best'] if row['score']>=row['threshold'] else NONE)
        for key in VARIANTS:
            v=row[key]
            assert v and v==v.strip() and (v==NONE or any(not side and v in s for side,s in source.turns))

def report(rows,dest,name):
    metrics=performance(rows)
    intervals=paired(rows,'Context','Ensemble')+paired(rows,'Average','Ensemble')
    save(dest,'summary_'+name,metrics)
    save(dest,'intervals_'+name,intervals)
    save(dest,'errors_'+name,[r for r in rows if r['error']!='ok'])
    save(dest,'predictions_'+name,rows)
    for row in metrics:
        if row['vertical']=='Macro':
            print(name,row['model'],round(row['F1'],6),'errors',row['errors'],flush=True)
    for r in intervals:
        if r['vertical']=='Macro':
            print('Paired delta vs',r['reference'],round(r['low'],5),round(r['high'],5))
    return metrics

def write_answer(rows,chats,dest):
    expected=[dict(chat_id=r['chat_id'],target_price=r['Ensemble']) for r in rows]
    save(dest,'answer',expected)
    with (dest/'answer.csv').open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream)
        assert reader.fieldnames==['chat_id','target_price']
        actual=list(reader)
    assert len(actual)==len(chats)==3349
    assert actual==expected and [r['chat_id'] for r in actual]==[c.uid for c in chats]
    print('Checked CSV rows',len(actual),'prices',sum(r['target_price']!=NONE for r in actual))

def cross_validate(f,y,templates,dest,mode,load_scores=None):
    # The two protocols use distinct partitions. Strict groups near duplicates
    # and excludes templates seen in the validation inputs. Only train labels are used.
    strict=mode=='strict'
    seed=SEED if strict else 137
    subset=np.array([i for i,x in enumerate(f.chats) if not strict or x.template not in templates])
    oof=np.full((len(f.groups),len(HEADS)),np.nan)
    rows=[];stats=[];thresholds=[]
    for k,(tr,va) in enumerate(folds(f.chats,y,subset,5,seed,strict),1):
        if load_scores is None:
            a,inner,b,external=first_stage(f,y,tr,f,va,3,seed+k,strict)
        else:
            a,inner,b,external=load_scores(mode,k,tr,va)
        assert np.array_equal(a,f.positions(tr)) and np.array_equal(b,f.positions(va))
        assert np.isnan(oof[b]).all()
        oof[b]=external
        predicted,cuts=decide(f,y,tr,a,inner,f,va,b,external,k)
        attach(predicted,y[va])
        fold_report=performance(predicted)
        stats.extend(dict(fold=k,**row) for row in fold_report)
        thresholds.append(dict(fold=k,**cuts))
        rows.extend(predicted)
        print(mode,'fold',k,len(predicted),'macro',round(fold_report[-1]['F1'],6),flush=True)
    assert len(rows)==len(subset) and len({r['chat_id'] for r in rows})==len(rows)
    assert np.isfinite(oof[f.positions(subset)]).all()
    validate_sources(rows,f.chats)
    save(dest,'folds_'+mode,stats)
    save(dest,'thresholds_'+mode,thresholds)
    report(rows,dest,mode)
    return subset,oof

def deploy(f,y,tr,oof,path,dest):
    # Freeze all predictions for both sets before opening validation targets.
    held=[]
    for part in ('val','test'):
        for raw in read_rows(path,part):
            raw.pop('target',None)
            held.append(dialog(raw))
        if part=='val':nval=len(held)
    assert nval==3621 and len(held)==nval+3349
    assert not {t.template for t in held[:nval]} & {f.chats[i].template for i in tr}
    ev=Matrix(held)
    va=np.arange(len(held))
    b,external=base_predict(f,y,tr,ev,va)
    a=f.positions(tr)
    rows,cuts=decide(f,y,tr,a,oof[a],ev,va,b,external,0)
    valid,test=rows[:nval],rows[nval:]
    validate_sources(valid,held[:nval])
    validate_sources(test,held[nval:])
    save(dest,'thresholds_final',[cuts])
    save(dest,'predictions_test',test)
    write_answer(test,held[nval:],dest)
    truth={r['chat_id']:r['target'] for r in read_rows(path,'val')}
    attach(valid,[truth[r['chat_id']] for r in valid])
    report(valid,dest,'val')

def run(path,dest='outputs/experiment_06',historical=True):
    dest=Path(dest)
    with threadpool_limits(limits=1):
        chats,y,templates=train_data(path)
        matrix=Matrix(chats)
        if historical:
            cross_validate(matrix,y,templates,dest,'historic')
        tr,oof=cross_validate(matrix,y,templates,dest,'strict')
        deploy(matrix,y,tr,oof,path,dest)
    package(dest,historical)
