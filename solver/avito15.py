"""Experiment 15. Local actions on R, nested in grouped validation (CPU only)."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito09 as O
import avito10 as P
import avito11 as Q
import avito12 as R
import avito13 as S
import avito14 as T

NONE, FOCUS, CATS = L.NONE, 'Services', L.CATS
ACTIONS = ('recovery','rejection','ranking','boundary')
ONLY = ('Only1','Only2','Only3','Only4')
WITHOUT = ('No1','No2','No3','No4','No5')
METHODS = ('R','Switch',*ONLY,*WITHOUT,'MeanOnly','R+')
# Freeze all settings before evaluating either outer partition.
CHECKPOINT = 8
PENALTIES = (24.,24.,16.,9.)
RISK = .75
RESERVE = (.045,.045,.055,.035)
VERSION = 1


def input_view(t,chats):
    # Real rows precede the synthetic rows. T0 and T-state use no synthetic loss.
    n = len(chats)
    assert n==t.n
    a = np.flatnonzero(t.doc<n)
    j = np.flatnonzero(t.owner<n)
    s = np.flatnonzero(t.doc[t.sa]<n)
    for idx in (a,j,s):
        assert np.array_equal(idx,np.arange(len(idx)))
    d = SimpleNamespace(chats=chats,v=np.array([c.v for c in chats],object),
         names=t.names[j].astype(object),dc=t.owner[j],ac=t.doc[a],anchor=t.sa[s],
         literal=t.lit[s],offsets=t.spans[s,2:],form=t.form[s],
         cues=t.dense[a,5:115],extra=t.dense[a,115:157],
         cat=np.eye(4)[t.category[:n]],support=t.support[:n],link=t.link[a])
    assert np.array_equal(d.dc[d.literal],d.ac[d.anchor])
    d.mult = np.bincount(d.literal)
    d.occ = np.bincount(d.ac,minlength=n)
    return d


def load_data(path,work,archive):
    work = Path(work)
    work.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read('manifest.json'))
        if any(meta.get(k)!=v for k,v in T.identity(path).items()):
            raise ValueError('Incompatible T signals')
        with np.load(io.BytesIO(z.read('t_inputs.npz')),allow_pickle=False) as f:
            t = SimpleNamespace(**{k:f[k] for k in f.files})
    if str(t.raw)!=Q.data_key(path) or int(t.version)!=T.VERSION:
        raise ValueError('Input mismatch')
    chats,y,parts,idx = Q.dataset(path)
    t = T.hydrate(t,chats,T.grammar())
    d = input_view(t,chats)
    # stateless features only. Do not keep the large T text matrices in RAM.
    del t.phrases,t.chars,t.words
    print('Chats, real anchors, strings, spans',len(chats),len(d.ac),len(d.dc),len(d.literal),flush=True)
    return d,t,y,parts,idx


def read_blocks(data,path,name,ranks,archive):
    d,t,_,parts,indices = data
    blocks = {}
    with zipfile.ZipFile(ranks) as rz,zipfile.ZipFile(archive) as tz:
        if json.loads(rz.read('manifest.json'))!=dict(version=1,raw=Q.data_key(path)):
            raise ValueError('Incompatible rank cache')
        stamp = json.dumps(T.identity(path),sort_keys=True)
        for omit,tr,rows in T.job_list(parts[name],indices,name):
            Q.validate_split(d.chats,tr,rows,bool(omit))
            b = S.read_arrays(rz,Q.member(name,omit))
            ids = b['ids']
            assert np.array_equal(rows,b['rows'])
            assert np.array_equal(ids,np.flatnonzero(np.isin(d.dc,rows)))
            assert np.array_equal(ids,d.literal[b['span']])
            for col in b['fixed'].T:
                good = col>=0
                assert np.array_equal(d.dc[col[good]],rows[good])
            # Read raw fixed-epoch probabilities. No thresholds from either outer fold.
            cache = S.read_arrays(tz,'folds/'+T.filename(name,omit))
            assert str(cache['signature'])==stamp and np.array_equal(cache['train'],tr)
            assert np.array_equal(cache['rows'],np.r_[rows[t.serv[rows]],t.probe])
            source = T.Sample(t,cache['rows'])
            epoch = T.EPOCHS.index(CHECKPOINT)
            proba = cache['prob'][epoch,:,:2]
            p,miss,null = np.split(proba,[len(source.ids),len(source.ids)+source.n])
            assert np.allclose(T.scatter(source.doc,p,source.n)+miss+null,1.,atol=2.e-5)
            mask = t.serv[d.dc[ids]]
            assert np.array_equal(source.ids[source.ids<len(d.dc)],ids[mask])
            b['teacher'] = np.zeros((len(ids),2))
            b['teacher'][mask] = p[:mask.sum()]
            b['features'] = b['q'][:,None]
            b['frame'] = R.framing(d,b,b,b['fixed'],'full')
            blocks[omit] = b
    return blocks


def inner(d,folds,blocks,omit,y):
    """Outer R is identical to experiment 12. Inner experts see only raw P/Guard and ranks."""
    tr = R.training_rows(folds,omit)
    labels = O.masked(y,tr)
    b = blocks[omit]
    Q.validate_split(d.chats,tr,b['rows'],bool(omit))
    train,items = [],[]
    for child,rows in R.child_indices(folds,omit):
        assert set(child)>set(omit)
        assert not np.intersect1d(R.training_rows(folds,child),np.r_[rows,b['rows']]).size
        z = blocks[child]
        pos = np.isin(z['rows'],rows)
        assert np.array_equal(rows,z['rows'][pos])
        f = R.subset(z['frame'],pos)
        f['block'] = np.full(len(rows),next(k for k in child if k not in omit))
        train.append(f)
        items.append((z,rows,f['block'][0]))
    fold = omit[0]+1 if omit else 0
    predictions,logs = R.apply_policy(d,labels,train,b['frame'],fold,'full')
    assert np.array_equal(np.sort(np.concatenate([v['rows'] for v in train])),tr)
    base = predictions[-1]
    f0 = {r['vertical']:r['inner_P'] for r in logs}
    return items,labels,base,predictions[-2],f0,logs


# Candidate evidence shared by the four experts. No targets or chat IDs are features.
CLAUSE = re.compile(r'(?:[\n!?;]|(?<!\d)[.,]|[.,](?!\d)|\b(?:но|зато|вместо|хотя|или|однако)\b)')
HISTORY = re.compile(r'обошл|брал|платил|делал|раньше|отдал|уже куп|покупал|заказывал|было|год назад')
COMPETING = re.compile(r'предлагали|предложили|у других|в другом|другие|другой|наш[её]л|насчитал|просили|по рынку')
PAY = re.compile(r'бюджет|рассчитыв|готов\w* (?:дать|заплатить|купить)|могу дать|дам\b|заплачу|уложи|куплю|в пределах|потяну|у меня|на руках')
CAP = re.compile(r'максим|предел|больше нет|дороже не|не (?:больше|выше)|край|потолок|до\s*$')
NEG = re.compile(r'дорог|дороже|перебор|многовато|не (?:готов|устраива|подход|могу|потяну|хочу|соглас|буду|интерес)|слишком|не за\b')
SELL = re.compile(r'на руки|на выходе|выкуп|продам|продать|отдам|заберете|за сколько возьмете|хочу получить|минимум')
MISC = re.compile(r'доход|расход|скидк|доплат|взнос|сдач|залог|задат|доставк|аванс|комисси|процент|налог|страхов|материал')
SPEC = re.compile(r'^\s*[-хx]?\s*(?:км|кг|см|мм|м[²2³3]?|л|гб|gb|шт|чел\w*|год\w*|лет|кв\w*|час\w*|мин\w*|дн\w*|тонн\w*)\b|^\s*%')
RATE = re.compile(r'(?:/|\bза |\bв |\bпо )\s*(?:1\s*)?(?:шт|кв|м2|м²|ч\b|час|чел|месяц|день|недел|сут|км|смен|рейс|куб|метр|ночь)')
PUNCT = re.compile(r'^\s*[?!.;,]|^\s*$')
AMOUNT = re.compile(r'\d+(?:[.,]\d+)?')


def edge_text(text,i,j):
    a = Q.strip_numbers(text[max(0,i-18):i])
    b = Q.strip_numbers(text[i:j])
    c = Q.strip_numbers(text[j:j+18])
    return a+'<'+b+'>'+c


def describe(d):
    """Separate payment direction, quotation, negation scope and literal spelling."""
    cues,forms,edges,contexts,value = [],[],[],[],[]
    for h,(s,k) in enumerate(zip(d.offsets,d.literal)):
        row = d.dc[k]
        chat = d.chats[row]
        i,u,w = s
        speaker,text = chat.turns[i]
        assert not speaker and text[u:w]==d.names[k]
        text = text.lower().replace('ё','е')
        raw = text[u:w]
        a = CLAUSE.split(text[max(0,u-115):u])[-1]
        b = CLAUSE.split(text[w:w+115])[0]
        l,r = AMOUNT.split(a)[-1][-52:],AMOUNT.split(b)[0][:52]
        phrase = l+' @ '+r
        q,reply,corr = d.link[d.anchor[h]]
        ask = chat.turns[q-1][1].lower()[-165:] if q else ''
        after = chat.turns[reply-1][1].lower()[:160] if reply else ''
        near = text[max(0,u-44):u]+' @ '+text[w:w+44]
        def hit(pattern,t=phrase):
            return bool(pattern.search(t))
        own,limit,foreign,prev = hit(PAY),hit(CAP,l),hit(COMPETING),hit(HISTORY)
        neg,quoted,fee,unit = hit(NEG),hit(R.QUOTE),hit(MISC),hit(SPEC,r)
        agree,offer = hit(R.ACCEPT),hit(R.WILL) or hit(R.BID,l.strip()+' @')
        sale,field = hit(SELL),hit(R.PRICE_FIELD,ask)
        back = hit(R.NEGATIVE,after) or hit(P.PRICE_REACT,after)
        question = '?' in text[w:w+36] or hit(R.ASK)
        short = len((l+r).strip())<7
        rate = hit(RATE,raw+' '+r)
        direct = own or limit or offer
        cash = hit(P.CASH,raw) or hit(Q.DENOM,raw)
        earlier = Q.DIG.findall(a)
        later = Q.DIG.findall(b)
        cues.append([own,limit,foreign,prev,neg,quoted,fee,unit,agree,offer,sale,field,
            back,question,short,rate,direct,cash,hit(NEG,l),hit(NEG,r),hit(NEG,near) and not neg,
            quoted and neg,foreign and not direct,(prev or fee) and not direct,
            field and short,field and unit,question and not unit,short and back,
            direct and not (foreign or unit or neg),neg and not limit,unit and not rate,
            agree and not neg,offer and question,hit(R.COST) and question,hit(SELL,ask),
            bool(earlier),bool(later),bool(corr),bool(q and i==q),bool(reply==i+2),
            bool(q and raw in ask),bool(reply and raw in after),hit(Q.TOTAL),hit(Q.FINAL),
            hit(Q.Q_SPEC,ask),hit(P.MONEY_Q,ask),hit(Q.PRICE_REPLY,after),
            hit(P.YES_NO,after),hit(Q.RETRACT,phrase),hit(S.REVISE,l)])
        tail = text[w:w+30]
        forms.append([hit(RATE,raw),hit(RATE,tail),hit(PUNCT,tail),hit(SPEC,tail),
           raw.endswith('.'),tail.startswith('.'),tail.startswith(' '),not tail,
           bool(re.search(r'(?:млн|тыс|тр|руб|т\.р)\.?$',raw)),
           bool(re.match(r'^\s*(?:руб|р\b|₽|т\b|тыс|млн|к\b)',tail)),
           len(raw)/20,len(raw.strip('.'))/20,raw.isdecimal(),cash,raw.count('.')/3])
        edges.append(edge_text(text,u,w))
        contexts.append(' '.join(O.stems('l',l)+O.stems('r',r)+O.stems('q',ask[-70:])+
                                 O.stems('a',after[:65])))
        value.append(O.amount(raw))
    d.cue = np.array(cues,float)
    d.shape = np.column_stack([forms,d.form])
    d.value = np.asarray(value)
    d.edge = HashingVectorizer(n_features=16384,analyzer='char',ngram_range=(2,5),
                alternate_sign=False,dtype=np.float64).transform(edges)
    d.lex = HashingVectorizer(n_features=16384,ngram_range=(1,2),
                alternate_sign=False,dtype=np.float64).transform(contexts)
    print('Local role and boundary features',d.cue.shape,d.shape.shape,flush=True)
    return d


def odds(p):
    return logit(np.clip(p,.002,.998))


def ratio(x,y):
    return np.clip(np.log(np.maximum(x,1.e-6))-np.log(np.maximum(y,1.e-6)),-7.,7.)


def join(items,d):
    """Concatenate only held forecasts. A paired exclusion serves two different parents."""
    columns = []
    for b,rows,block in items:
        mask = np.isin(b['rows'],rows)
        assert np.array_equal(b['rows'][mask],rows)
        j = np.isin(d.dc[b['ids']],rows)
        columns.append(dict(rows=rows,block=np.full(len(rows),block),p=b['fixed'][mask,0],
                     guard=b['fixed'][mask,1],ids=b['ids'][j],s=b['span'][j],
                     prob=b['full'][j],zero=b['zero'][j],q=b['q'][j],teacher=b['teacher'][j],
                     none=b['full_none'][mask],miss=b['full_missing'][mask]))
    v = SimpleNamespace(**R.concat(columns))
    assert len(np.unique(v.rows))==len(v.rows)
    byrow = np.argsort(v.rows)
    byid = np.argsort(v.ids)
    for k in ('rows','block','p','guard','none','miss'):
        setattr(v,k,getattr(v,k)[byrow])
    for k in ('ids','s','prob','zero','q','teacher'):
        setattr(v,k,getattr(v,k)[byid])
    v.n = len(v.rows)
    v.doc = np.searchsorted(v.rows,d.dc[v.ids])
    assert np.array_equal(v.rows[v.doc],d.dc[v.ids])
    assert np.array_equal(v.ids,d.literal[v.s])
    v.ac = d.anchor[v.s]
    v.cat = d.cat[v.rows[v.doc]]
    v.svc = v.cat[:,3]
    v.group = M.Segments(v.doc)
    g = v.group
    peak = g.top(v.prob)
    v.lead = np.full(v.n,-1,int)
    v.lead[g.ids] = peak
    v.first = peak[g.group]
    v.top = np.arange(len(v.ids))==v.first
    v.prev = v.ids==v.p[v.doc]
    v.keep = v.ids==v.guard[v.doc]
    v.abstain = v.p[v.doc]<0
    v.fold = v.block[v.doc]
    v.atom = d.cue[v.s]
    v.role = np.column_stack([v.atom,d.cues[v.ac,:46],d.extra[v.ac,:26]])
    v.classes = np.column_stack([v.cat,v.svc[:,None]*v.atom[:,:18]])
    v.span = d.offsets[v.s]
    v.shape = d.shape[v.s]
    v.value = d.value[v.s]
    v.graph = d.cues[v.ac,46:]
    v.signal = np.column_stack([v.prob,v.zero,v.q,v.teacher])
    v.maximum = g.maximum(v.signal)[g.group]
    v.tops = v.signal==v.maximum
    v.tops[:,3:] &= v.svc[:,None]>0
    v.rank = g.count[g.group]
    # Highest competitor at a different mention, excluding alternative spellings.
    alt = v.prob.copy()
    alt[v.ac==v.ac[v.first]] = -1.
    second = g.top(alt)[g.group]
    v.other = np.where(v.top | (v.ac==v.ac[v.first]),second,v.first)
    v.other[v.ac==v.ac[v.other]] = -1
    v.terms = d.lex[v.s]
    v.chars = d.edge[v.s]
    return v


# R+1 and R+2. Fit two different residual logit models on out-of-fold candidates.
def sources(v):
    s = v.signal
    t = odds(s)
    t[:,3:] *= v.svc[:,None]
    high = v.maximum
    rel = np.divide(s,high+.005)
    any_t = v.tops[:,3] & v.tops[:,4]
    return np.column_stack([.33*t,.7*s,.36*rel,.4*v.tops,.45*(high-s),
        v.prev,v.keep,v.abstain,v.top,v.prev & any_t,v.abstain & any_t,
        v.svc*(s[:,3]-s[:,0]),v.svc*(s[:,4]-s[:,0]),v.svc*(s[:,3]-s[:,4]),
        t[:,0,None]*v.cat*.18,v.cat*(s[:,0,None]-.5),
        .5*v.svc[:,None]*v.tops[:,1:3]])


def point(d,v,j):
    # P is available at every inner level. Coverage extends to P's fallback
    # candidate so that a different final policy R can be evaluated honestly.
    i = np.flatnonzero(v.top if j==0 else (v.prev | v.top))
    doc = v.doc[i]
    z = v.role[i]
    other = v.other[i]
    valid = other>=0
    max_other = np.where(valid,v.prob[other],0.)
    count = v.rank[i]
    core_mass = np.bincount(v.ac,weights=v.prob)[v.ac[i]]
    common = np.column_stack([np.ones(len(i)),v.cat[i],sources(v)[i],
        v.none[doc],.25*odds(v.none[doc]),v.miss[doc],core_mass,core_mass-v.prob[i],
        np.log1p(count)*.35,np.log1p(d.mult[v.ids[i]])*.5,valid,max_other,v.prob[i]-max_other,
        np.log1p(d.support[v.rows[doc]])*.4,d.support[v.rows[doc]]>1,
        .26*z,.17*v.graph[i],.23*v.svc[i,None]*z[:,:35],
        .23*v.shape[i],.23*v.abstain[i,None]*z[:,:16]])
    if j==0:
        # Monetary question, terse answer, negotiation response, genuine cap.
        trigger = z[:,[0,1,8,9,11,12,13,14,25,27,28,32,38,39,41,42,45,46,47]]
        support = np.column_stack([v.svc[i],v.abstain[i],v.tops[i,4],v.tops[i,2]])
        weight = np.where(v.abstain[i],1.,.32)
    else:
        # Competing quote, past price, rejection, physical measurement, fee, payee.
        trigger = z[:,[2,3,4,5,6,7,10,18,19,20,21,22,23,25,29,30,33,34,40,44]]
        support = np.column_stack([v.svc[i],v.keep[i],v.prev[i],v.tops[i,4]])
        weight = np.where(v.prev[i],1.,.25)
    weight *= np.where(v.svc[i],1.,.72)
    cross = (trigger[:,:,None]*support[:,None,:]).reshape(len(i),-1)
    x = sp.hstack([sp.csr_matrix(np.column_stack([common,.36*trigger,.29*cross])),
                   1.65*v.terms[i]],format='csr')
    return SimpleNamespace(i=i,doc=doc,x=x,offset=odds(v.prob[i]),wt=weight,fold=v.fold[i])


# R+3 and R+4. Separate comparisons of different amounts and different boundaries.
def alternatives(v,boundary):
    i = np.flatnonzero(v.prev | v.top)
    if not boundary:
        i = i[v.other[i]>=0]
        return i,v.other[i]
    # Enumerate all distinct spellings of the same anchored mention.
    order = np.argsort(v.ac,kind='stable')
    left,right = [np.searchsorted(v.ac[order],v.ac[i],side=k) for k in ('left','right')]
    count = right-left
    pos = np.repeat(left-np.cumsum(count)+count,count)+np.arange(count.sum())
    a,b = np.repeat(i,count),order[pos]
    assert np.array_equal(v.ac[a],v.ac[b])
    return a[a!=b],b[a!=b]


def compare(v,boundary):
    i,k = alternatives(v,boundary)
    assert np.array_equal(v.doc[i],v.doc[k])
    # Antisymmetric features and no intercept. The response is "k beats i".
    a,b = v.signal[i],v.signal[k]
    r = ratio(b,a)
    r[:,3:] *= v.svc[i,None]
    def diff(x):
        return x[k].astype(float)-x[i].astype(float)
    base = np.column_stack([.38*r,.75*(b-a),.5*diff(v.tops),
              diff(v.prev),diff(v.keep),.24*r[:,0,None]*v.cat[i],
              .2*r[:,0,None]*v.abstain[i,None]])
    if boundary:
        # Exact original boundaries. Only select already observed buyer substrings.
        forms = diff(v.shape)
        delta = v.span[k]-v.span[i]
        assert not delta[:,0].any()
        shape = np.column_stack([.73*forms,np.sign(delta[:,1:]),
                (forms[:,:,None]*v.cat[i,None,:]).reshape(len(i),-1)*.4])
        matrix = [sp.csr_matrix(np.column_stack([base,shape])),2.85*diff(v.chars)]
    else:
        values = np.column_stack([v.value[i],v.value[k]])
        known = np.all(values>0,axis=1)
        raw = ratio(values[:,1],values[:,0])*known
        normalized = np.where(np.abs(raw)>np.log(100.),raw-np.sign(raw)*np.log(1000.),raw)
        direction = np.sign(v.span[k,0]-v.span[i,0])
        rawdir = np.sign(normalized)
        proposal = v.atom[:,[0,1,4,9,10,11,12,16,21,22,27,28,30,41,42,43]]
        pair = np.column_stack([np.sign(raw),normalized*.35,rawdir,direction,
                    rawdir*(v.span[k,0]==v.span[i,0]),.34*diff(v.role),.2*diff(v.graph),
                    .32*diff(v.shape),.26*diff(v.role)[:,:32]*v.svc[i,None],
                    (proposal[k]+proposal[i])*rawdir[:,None]*.25,
                    (proposal[k]+proposal[i])*direction[:,None]*.23])
        matrix = [sp.csr_matrix(np.column_stack([base,pair])),1.55*diff(v.terms)]
    wt = np.where(v.svc[i],1.,.83)
    x = sp.hstack(matrix,format='csr')
    return SimpleNamespace(i=i,k=k,doc=v.doc[i],x=x,offset=r[:,0],wt=wt,fold=v.fold[i])


def labels_for(d,v,data,labels):
    assert np.array_equal(v.rows,np.flatnonzero(labels!=None))
    matched = (d.names[v.ids]==labels[v.rows][v.doc])
    if hasattr(data,'k'):
        use = matched[data.k] | matched[data.i]
        target = matched[data.k]
        # One dialogue has at most unit weight even with many spelling alternatives.
        counts = np.bincount(data.doc[use],minlength=v.n)
        weight = data.wt/np.maximum(1,counts[data.doc])
    else:
        use = np.ones(len(data.doc),bool)
        target,weight = matched[data.i],data.wt
    return use,target.astype(float),weight


def estimate(x,y,off,weight,penalty):
    """Fixed log-odds offset plus an L2-regularized correction, no external weights."""
    def loss(w):
        z = off+x@w
        p = expit(z)
        return (weight@(np.logaddexp(0.,z)-y*z)+.5*penalty*(w@w),
                x.T@(weight*(p-y))+penalty*w)
    res = minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
            options=dict(maxiter=70,ftol=1.e-8,maxcor=7))
    if not res.success and res.status!=1:
        raise RuntimeError(res.message)
    if not np.isfinite(res.x).all():
        raise ArithmeticError('Nonfinite weights')
    return res.x


def expert(d,train,test,labels,j):
    def build(v):
        return point(d,v,j) if j<2 else compare(v,j==3)
    a,b = build(train),build(test)
    use,y,w = labels_for(d,train,a,labels)
    # Block deletion estimates sensitivity of the final fit. The upstream
    # predictions stay fixed. This is not another validation score.
    pred = []
    for omit in [None,*np.unique(train.block)]:
        take = use if omit is None else use & (a.fold!=omit)
        x = a.x[take]
        nonzero = np.unique(x.indices)
        coef = estimate(x[:,nonzero],y[take],a.offset[take],w[take],PENALTIES[j])
        pred.append(expit(b.offset+b.x[:,nonzero]@coef))
    model = np.stack(pred,axis=1)
    return b,model,dict(module=j+1,train_examples=int(sum(use)),
             train_chats=len(np.unique(a.doc[use])),positive=int(y[use].sum()),
             held_comparisons=len(b.doc),fits=len(pred))


# R+5. Expected F1 change and stability of each proposed action.
def proposal(test,base,scores,thresholds):
    n = test.n
    count = scores[0][1].shape[1]
    ids = np.full((n,4),-1,int)
    allowed = np.zeros((n,4),bool)
    chance = np.zeros((n,4,count))
    mass = np.ones((n,4))
    for j,(data,values) in enumerate(scores):
        row = data.doc
        here = test.ids[data.i]
        eligible = base[row]<0 if j==0 else here==base[row]
        if j==0:
            target = here
        elif j==1:
            target = np.full(len(row),-1,int)
        else:
            target = test.ids[data.k]
        selected = np.flatnonzero(eligible)
        if j==3:
            # Competing forms are compared on the same underlying amount.
            peak = np.full(n,-np.inf)
            np.maximum.at(peak,row[selected],values[selected,0])
            ix = selected[values[selected,0]==peak[row[selected]]]
            selected = ix[np.unique(row[ix],return_index=True)[1]]
        h = row[selected]
        assert len(h)==len(np.unique(h))
        assert (target[selected]!=base[h]).all()
        ids[h,j] = target[selected]
        allowed[h,j] = True
        chance[h,j] = values[selected]
        if j>=2:
            mass[h,j] = test.prob[data.i[selected]]+test.prob[data.k[selected]]
    assert (allowed[:,0]==((base<0)&(test.lead>=0))).all()
    assert (allowed[:,1]==(base>=0)).all()
    # Point estimates refer to the exact target. Comparisons are conditional
    # on one of the two strings being correct, so multiply by their joint mass.
    gains = np.empty_like(chance)
    gains[:,0] = 2*chance[:,0]-thresholds[:,None]
    gains[:,1] = thresholds[:,None]-2*chance[:,1]
    gains[:,2:] = 2*mass[:,2:,None]*(2*chance[:,2:]-1.)
    mu = gains[:,:,0]
    spread = np.std(gains[:,:,1:],axis=2,ddof=0)
    net = mu-RISK*spread-np.asarray(RESERVE)
    return dict(ids=ids,allowed=allowed,chance=chance[:,:,0],mass=mass,
                gain=mu,spread=spread,net=net)


def decide(base,views,active=(True,True,True,True),guard=True):
    ok = views['allowed'] & np.asarray(active,bool)[None,:]
    utility = np.where(ok,views['net' if guard else 'gain'],-np.inf)
    row = np.arange(len(base))
    selected = np.argmax(utility,axis=1)
    accept = utility[row,selected]>1.e-10
    return (np.where(accept,views['ids'][row,selected],base),
            np.where(accept,selected,-1))


def ablate(base,views):
    out = {'R':base}
    for j in range(4):
        out[ONLY[j]] = decide(base,views,np.arange(4)==j)[0]
        out[WITHOUT[j]] = decide(base,views,np.arange(4)!=j)[0]
    # Control without R+5: all independent binary heads use 0.5. A conflict
    # is resolved by the largest excess above 0.5, then by fixed module order.
    local = views['chance'].copy()
    local[:,1] = 1.-local[:,1]
    out['No5'] = decide(base,dict(views,gain=local-.5),guard=False)[0]
    out['MeanOnly'] = decide(base,views,guard=False)[0]
    out['R+'],selected = decide(base,views)
    return out,selected


def experiment(d,y,folds,blocks,omit):
    items,labels,base,switch,f0,logs = inner(d,folds,blocks,omit,y)
    b = blocks[omit]
    train = join(items,d)
    test = join([(b,b['rows'],-1)],d)
    assert np.array_equal(train.rows,R.training_rows(folds,omit))
    assert not np.intersect1d(train.rows,test.rows).size
    assert not np.intersect1d(train.ids,test.ids).size
    assert np.array_equal(test.rows,b['rows'])
    assert np.array_equal(test.ids,b['ids'])
    assert np.array_equal(np.flatnonzero(labels!=None),train.rows)
    gain_ref = np.array([f0[v] for v in d.v[test.rows]])
    scores,audit = [],[]
    for j in range(4):
        obj,p,log = expert(d,train,test,labels,j)
        scores.append((obj,p))
        audit.append(dict(**log,train=len(train.rows),held=len(test.rows),
            train_templates=len({d.chats[i].template for i in train.rows}),
            penalty=PENALTIES[j],reserve=RESERVE[j],risk=RISK,checkpoint=CHECKPOINT))
    views = proposal(test,base,scores,gain_ref)
    views.update(rows=test.rows,ids_in=test.ids,spans=test.s,prior=test.prob,
                 ta=test.teacher,lead=test.lead,f0=gain_ref,base=base,switch=switch)
    return views,audit,logs


def manifest(path,repeat):
    return dict(version=VERSION,raw=Q.data_key(path),repeat=bool(repeat),
               penalties=list(PENALTIES),epoch=CHECKPOINT,risk=RISK,reserve=list(RESERVE))


def checkpoint(path,dest,ranks,archive,repeat=True):
    """Compact replay bundle. Only held inference, coordinates and fit diagnostics."""
    path,dest = Path(path),Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    data = load_data(path,dest,archive)
    d,t,y,parts,idx = data
    describe(d)
    file = dest/'avito_15_replay.zip'
    with threadpool_limits(limits=1),zipfile.ZipFile(file.with_suffix('.partial'),'w',
                                      zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        z.writestr('manifest.json',json.dumps(manifest(path,repeat)))
        for name in R.SPLITS[:2 if repeat else 1]:
            blocks = read_blocks(data,path,name,ranks,archive)
            stats,rules = [],[]
            for omit in [(k,) for k in R.BLOCKS]+([()] if name=='strict' else []):
                fold = omit[0]+1 if omit else 0
                views,audit,logs = experiment(d,y,parts[name],blocks,omit)
                # Local numeric coordinates, never raw conversations or training targets.
                S.save_arrays(z,Q.member(name,omit),**views,
                            surfaces=np.array(d.names[views['ids_in']],str),
                            offsets=d.offsets[views['spans']])
                stats.extend(dict(fold=fold,**v) for v in audit)
                rules.extend(logs)
                print('R+1–5',name,fold,[a['train_examples'] for a in audit],flush=True)
            z.writestr('audit_'+name+'.json',json.dumps(stats))
            z.writestr('rules_'+name+'.json',json.dumps(rules,default=lambda x:x.item()))
            del blocks
    return S.seal(file)


# Evaluation. Join answers by row and assert exact buyer coordinates before labelling.
def records(chats,v,fold):
    rows = v['rows']
    ids = v['ids_in']
    names = v['surfaces']
    assert np.all(np.diff(ids)>0)
    options = v['ids']
    allowed = v['allowed']
    base = v['base']
    assert np.isfinite(v['net']).all() and np.allclose(
        v['net'],v['gain']-RISK*v['spread']-np.asarray(RESERVE))
    pred,selected = ablate(base,v)
    pred['Switch'] = v['switch']
    def locate(item):
        j = np.searchsorted(ids,item)
        assert item>=0 and ids[j]==item
        return j
    def literal(item):
        return NONE if item<0 else names[locate(item)]
    output,actions = [],[]
    for h,i in enumerate(rows):
        c = chats[i]
        key = selected[h]
        ref = dict(chat_id=c.uid,vertical=c.v,fold=fold)
        rec = {**ref,**{k:literal(pred[k][h]) for k in METHODS}}
        lead = v['lead'][h]
        rec.update(action=ACTIONS[key] if key>=0 else 'keep',
                   leader=names[lead] if lead>=0 else NONE,
                   r3=v['prior'][lead] if lead>=0 else 0.,
                   gain=v['gain'][h,key] if key>=0 else 0.,
                   net=v['net'][h,key] if key>=0 else 0.,
                   turn='',begin='',end='')
        for item in {p[h] for p in pred.values()}:
            if item>=0:
                turn,u,w = v['offsets'][locate(item)]
                side,text = c.turns[turn]
                assert not side and text[u:w]==literal(item)
                if item==pred['R+'][h]:
                    rec.update(turn=turn+1,begin=u,end=w)
        assert (key>=0)==(rec['R']!=rec['R+'])
        output.append(rec)
        for j in np.flatnonzero(allowed[h]):
            item = options[h,j]
            inspect = item if item>=0 else base[h]
            ix = locate(inspect)
            turn,u,w = v['offsets'][ix]
            side,text = c.turns[turn]
            assert not side and text[u:w]==literal(inspect)
            actions.append(dict(**ref,module=j+1,action=ACTIONS[j],
                original=rec['R'],proposed=literal(item),evaluated=literal(inspect),
                turn=turn+1,begin=u,end=w,probability=v['chance'][h,j],
                pair_mass=v['mass'][h,j],f_reference=v['f0'][h],
                r3=v['prior'][ix],T0=v['ta'][ix,0] if c.v==FOCUS else '',
                T_state=v['ta'][ix,1] if c.v==FOCUS else '',
                gain=v['gain'][h,j],dispersion=v['spread'][h,j],net=v['net'][h,j],
                selected=int(j==key)))
    return output,actions


def paired_scores(rows,chats):
    comparisons = [('R',m) for m in ('R+',*ONLY)]+[(m,'R+') for m in (*WITHOUT,'MeanOnly','Switch')]
    result = []
    for old,new in comparisons:
        pair = [dict(chat_id=r['chat_id'],target=r['target'],L=r[old],M=r[new]) for r in rows]
        result.extend(dict(old=old,new=new,**x) for x in M.paired(pair,chats))
    return result


def coverage(rows,actions):
    """Retrospective decomposition. The truth is available only in the report."""
    svc = {r['chat_id']:r for r in rows if r['vertical']==FOCUS}
    result = []
    for j,kind in enumerate(ACTIONS,1):
        options = [x for x in actions if x['vertical']==FOCUS and x['module']==j]
        active = [x for x in options if x['selected']]
        def score_set(chosen):
            pairs = [(x['original'],x['proposed'],svc[x['chat_id']]['target']) for x in chosen]
            return (sum(b==t!=NONE for a,b,t in pairs),sum(a==t!=NONE for a,b,t in pairs),
                    sum(b==t==NONE for a,b,t in pairs),sum(a==t==NONE for a,b,t in pairs))
        gain,loss,cancel,extra = score_set(options)
        new,old,removed,added = score_set(active)
        result.append(dict(module=j,action=kind,considered=len(options),
            possible_prices=gain,at_risk=loss,possible_cancellations=cancel,possible_extras=extra,
            changed=len(active),new_exact=new,lost_exact=old,removed_extra=removed,added_extra=added))
    return result


def report(dest,name,rows,actions,chats,gold):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    assert all(c.uid==r['chat_id'] and c.v==r['vertical'] for c,r in zip(chats,rows,strict=True))
    if name=='test':
        assert gold is None
        L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['R+']) for r in rows],chats,dest)
    else:
        for r,t in zip(rows,gold,strict=True):
            assert t is not None and t.strip()
            r['target'] = t
            for method in METHODS:
                r['error_'+method] = Q.classify(t,r[method])
        metrics = L.performance(rows,METHODS)
        lookup = {(v['model'],v['vertical']):v['F1'] for v in metrics}
        for v in metrics:
            v['delta_R'] = v['F1']-lookup['R',v['vertical']]
            v['full_minus_model'] = lookup['R+',v['vertical']]-v['F1']
        L.save(dest,'summary_'+name,metrics)
        if name!='val':
            byfold = [dict(fold=k,**s) for k in range(1,6) for s in L.performance(
                    [r for r in rows if r['fold']==k],METHODS)]
            L.save(dest,'folds_'+name,byfold)
        intervals = paired_scores(rows,chats)
        L.save(dest,'intervals_'+name,intervals)
        L.save(dest,'coverage_'+name,coverage(rows,actions))
        changes = Counter((r['vertical'],r['action'],r['error_R'],r['error_R+']) for r in rows)
        L.save(dest,'transitions_'+name,[dict(vertical=v,action=a,before=x,after=y,n=k)
                                     for (v,a,x,y),k in sorted(changes.items())])
        R.write_rows(dest,'errors_'+name,[r for r in rows if r['error_R+']!='ok'],rows[0])
        for cat in (FOCUS,'Macro'):
            print(name,cat,{m:round(lookup[m,cat],6) for m in METHODS},flush=True)
    L.save(dest,'predictions_'+name,rows)
    L.save(dest,'proposals_'+name,actions)
    L.save(dest,'services_'+name,[r for r in rows if r['vertical']==FOCUS])
    R.write_rows(dest,'changes_'+name,[r for r in rows if r['R']!=r['R+']],rows[0])


def package(dest,repeat):
    names = R.SPLITS[:2 if repeat else 1]
    tables = ['answer']
    for split in (*names,'test','val'):
        keys = ['predictions','services','changes','proposals']
        if split!='test':
            keys += ['summary','intervals','transitions','errors','coverage']
        if split in names:
            keys += ['audit','folds','policy']
        tables.extend(k+'_'+split for k in keys)
    file = dest/'avito_15_results.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for key in tables:
            z.write(dest/(key+'.csv'),key+'.csv')
    return S.seal(file)


def evaluate(path,dest,replay,repeat=True):
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    chats,y,parts,idx = Q.dataset(path)
    with threadpool_limits(limits=1),zipfile.ZipFile(replay) as z:
        meta = json.loads(z.read('manifest.json'))
        if meta!=manifest(path,meta['repeat']) or (repeat and not meta['repeat']):
            raise ValueError('Incompatible replay file')
        for name in R.SPLITS[:2 if repeat else 1]:
            predictions,proposals,order = [],[],[]
            for k in R.BLOCKS:
                v = S.read_arrays(z,Q.member(name,(k,)))
                assert np.array_equal(v['rows'],parts[name][k])
                rows,actions = records(chats,v,k+1)
                order.extend(v['rows'])
                predictions.extend(rows)
                proposals.extend(actions)
            assert np.array_equal(np.sort(order),R.training_rows(parts[name],()))
            report(dest,name,predictions,proposals,[chats[i] for i in order],y[order])
            L.save(dest,'audit_'+name,json.loads(z.read('audit_'+name+'.json')))
            L.save(dest,'policy_'+name,json.loads(z.read('rules_'+name+'.json')))
        v = S.read_arrays(z,Q.member('strict',()))
        assert np.array_equal(v['rows'],np.r_[idx['test'],idx['val']])
        rows,actions = records(chats,v,0)
        # Split by position. IDs may overlap between files.
        cut = len(idx['test'])
        acut = sum((v['allowed'][:cut]).ravel())
        report(dest,'test',rows[:cut],actions[:acut],[chats[i] for i in idx['test']],None)
        gold = {r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
        val = [chats[i] for i in idx['val']]
        report(dest,'val',rows[cut:],actions[acut:],val,[gold[c.uid] for c in val])
    return package(dest,repeat)


def build_ranks(path,dest,repeat):
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dest) as tmp:
        d,y,parts,idx,signals,archive,mapping = R.prepare(path,None,None,tmp,repeat)
        cache = R.make_cache(path,d,parts,idx,signals,archive,Path(tmp),mapping,dest,repeat)
    return S.make_r_signals(path,cache,dest,repeat,(d,y,parts,idx))


def build_teachers(path,dest,repeat):
    # Reproduce the original T preprocessing, but do not need its report or val labels.
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    data = T.dataset(path,dest)
    T.fit_all(data,path,dest/'folds',repeat,resume=False)
    archive = dest/'teachers.zip'
    with zipfile.ZipFile(archive.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(dict(**T.identity(path),repeat=repeat)))
        for key in T.cache_files(repeat):
            z.write(dest/key,key)
    return S.seal(archive)


def run(path,dest='outputs/experiment_15',ranks=None,archive=None,replay=None,repeat=True):
    """From raw ZIP, paired R/T archives or frozen R+ action forecasts."""
    path,dest = Path(path),Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        if replay is None:
            if ranks is None:
                ranks = build_ranks(path,dest/'ranks',repeat)
            if archive is None:
                archive = build_teachers(path,dest/'teachers',repeat)
            replay = checkpoint(path,dest,ranks,archive,repeat)
        return evaluate(path,dest,replay,repeat)
