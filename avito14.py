"""T: negotiating states and paired counterfactuals. CPU, no external weights."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import csv
import io
import json
import re
import time
import zipfile

import numpy as np
from scipy import sparse as sp
from scipy.special import expit, softmax
from scipy.optimize import minimize_scalar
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

NONE, FOCUS = L.NONE, 'Services'
VARIANTS = ('T0', 'T-state', 'T-cf', 'T')
BASES = ('R', 'Switch', 'S', 'Filter')
SEEDS = (14207, 14323, 14713)
EPOCHS = (4, 8, 12)
CUTS = (.36, .32, .40)
ROLES = ('neutral', 'budget_question', 'spec_question', 'seller_quote',
         'valid_offer', 'excluded', 'correction')
F = np.float32
VERSION = 1


def pack(path, **arrays):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    return path


def unpack(path):
    with np.load(path, allow_pickle=False) as f:
        return SimpleNamespace(**{k:f[k] for k in f.files})


# T3. Self-contained grammar. The training draws are made only after the split.
def script(kind, v, diagnostic=False):
    """Both sides have known roles. Common values across labels and no style tags."""
    a = str(v)
    b, lo, hi = str(v*1000), str((v-2)*1000), str((v+2)*1000)
    if kind == 'question':
        q, r = (('Какую сумму закладываете?', 'Сколько мест в машине займете?') if diagnostic else
                ('На какой бюджет рассчитываете?', 'Сколько коробок надо перевезти?'))
        return [(q,a), (r,a)], [a,NONE], [[1],[0]], False
    if kind == 'negation':
        q = ('Получается ' if diagnostic else 'Моя цена ')+b
        yes = b+(' мне подходит' if diagnostic else ' меня устраивает')
        no = b+(' мне не подходит' if diagnostic else ' меня не устраивает')
        return [(q,yes),(q,no)], [b,NONE], [[1],[0]], False
    if kind == 'refusal':
        bid = ('Готов заплатить ' if diagnostic else 'За работу дам ')+b
        yes,no = ('По рукам', 'Слишком мало') if diagnostic else ('Согласен', 'Нет, не возьмусь')
        return [(None,bid,yes),(None,bid,no)], [b,b], [[1],[1]], True
    if kind == 'attribute':
        prefix = 'Нужен участок площадью ' if diagnostic else 'Пробег до '
        tail = (' кв м. Готов заплатить ' if diagnostic else ' км. Бюджет ')+b
        return [(None,prefix+hi+tail),(None,prefix+lo+tail)], [b,b], [[0,1],[0,1]], True
    if kind == 'revision':
        first = ('Я предлагаю ' if diagnostic else 'За весь заказ дам ')+b
        second = 'Могу заплатить ' if diagnostic else 'Готов предложить '
        return [(None,first,'Ваше последнее предложение?',second+hi),
                (None,first,'Ваше последнее предложение?',second+lo)], [hi,b], [[1,1],[1,1]], False
    if kind == 'form':
        intro = 'Могу выделить ' if diagnostic else 'Мой бюджет до '
        word, digits = a+' тысяч', b+' ₽'
        return [(None,intro+word),(None,intro+digits)], [word,digits], [[1],[1]], True
    raise ValueError(kind)


FAMILIES = ('question','negation','refusal','attribute','revision','form')


def grammar():
    # This is a static dictionary, independent of all real chats and labels.
    chats, meta = [], []
    for diagnostic, numbers in [(False, range(8,40)),(True, range(40,48))]:
        for v in numbers:
            for kind in FAMILIES:
                turns, labels, roles, stable = script(kind,v,diagnostic)
                for sequence, target, flags in zip(turns,labels,roles,strict=True):
                    dialog = tuple((i%2==0,t) for i,t in enumerate(sequence) if t is not None)
                    key = 'synthetic-'+str(len(chats))
                    chats.append(L.Dialog(key,FOCUS,dialog,key,key))
                    meta.append((kind,target,flags,stable,diagnostic))
    return chats, meta


# T1. One local sequence per numeric event. Old supervised scores are never read.
def event_window(th, node, nodes, j):
    i, u, w = node['i'], node['a'], node['b']
    before, after, price, detail = th.links(i)
    msg = th.msg
    text = msg[i]
    left = L.EVENT_BREAK.split(text[:u])[-1][-72:]
    right = L.EVENT_BREAK.split(text[w:])[0][:72]
    last = before[-1] if before else -1
    primary = price[1] if price[0] >= detail[0] else detail[1]
    prev = sorted({p for p in (last, primary, price[1], detail[1]) if p>=0})
    if not prev and i:
        prev = [i-1]
    if len(prev) == 1 and prev[0] > 0:
        prev.insert(0, prev[0]-1)
    if len(prev) > 2:
        prev = sorted({primary,last}) if primary != last else prev[-2:]
    prev = [-1]*(2-len(prev))+prev
    # Correction must refer to the current number, or follow it without another bid.
    offset = nodes[j+1]['i'] if j+1 < len(nodes) else len(msg)
    correction = next((p for p in th.b if i<p<=min(i+4,offset) and
                       Q.hit(Q.RETRACT,msg[p]) and (offset>i or text[u:w] in msg[p])), -1)
    nxt = sorted(set(([i+1] if i+1<len(msg) else [])+after[:2]))
    if correction >= 0:
        nxt = sorted({correction, *nxt[:1]})
    nxt = (nxt+[-1,-1])[:2]
    q = primary if primary>=0 else last
    response = after[0] if after else -1
    question = msg[q] if q>=0 else ''
    reply = msg[response] if response>=0 else ''
    q_price = max(price[0], float(bool(S.MONEY.search(question)))*.8)
    q_unit = max(detail[0], float(bool(S.UNIT.search(question)))*.8)
    reference = q >= 0 and bool(th.values[q])
    # Compete with an unlinked state. These potentials do not use the answer.
    prior = [0., 3.7*q_price-1., 3.7*q_unit-1., 2.7*reference-.8, -3., -2., -4.]
    post = [0., -.6, -.7, float(bool(response>=0 and th.values[response])),
            1.3*float(Q.hit(Q.PRICE_REPLY,reply) or Q.hit(P.YES_NO,reply))-.7,
            float(Q.hit(O.OBJECTION,reply))-.7, 3. if correction>=0 else -10.]
    def part(k):
        if k<0:
            return ''
        role = 'seller ' if th.chat.turns[k][0] else 'buyer '
        if k == i:
            return role+Q.strip_numbers(left+' marker '+right)
        return role+Q.strip_numbers(msg[k][:65]+' '+msg[k][-50:] if len(msg[k])>120 else msg[k])
    return ([part(k) for k in (*prev,i,*nxt)], prior, post,
            (q+1,response+1,correction+1), node['v'])


def competitors(nodes):
    # Potentially stronger rivals, even when the later bid is smaller.
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if a['v']<=0 or b['v']<=0 or i==j:
                continue
            ratio = b['v']/a['v']
            scale = .01 <= ratio <= 100.
            ratio = ratio if scale else ratio*1000 if ratio<.01 else ratio/1000
            if not 1.00001 < ratio < 20:
                continue
            strength = 1. if scale else .6
            if a['unit'] != b['unit']:
                strength *= .28
            if a['obj'] and b['obj'] and a['obj']!=b['obj']:
                strength *= .3
            if b['spec'] or b['past'] or b['fee']:
                strength *= .2
            yield i, j, strength


def features(chats):
    """Stateless inputs only. Nested IDF is estimated later in each training subset."""
    doc, link, priors, edges = [], [], [], []
    spans, form, dense, names, owner = [], [], [], [], []
    words, chars, windows, sentences = [], [], [], {'':0}
    for h, c in enumerate(chats):
        values = list(Q.anchors(c))
        if not values:
            continue
        th = P.Thread(c)
        nodes = [Q.node(th,i,t) for i,t,_ in values]
        start = len(doc)
        edges.extend((start+i,start+j,val) for i,j,val in competitors(nodes))
        mapping = {}
        for j, ((i,t,variants), node) in enumerate(zip(values,nodes,strict=True)):
            core = len(doc)
            doc.append(h)
            parts, prev, post, support, value = event_window(th,node,nodes,j)
            windows.append([sentences.setdefault(t,len(sentences)) for t in parts])
            link.append(support)
            priors.append((prev,post))
            graph, lex, _ = Q.edges(th,nodes,j)
            u,w = node['a'],node['b']
            cue, local, char = R.cues(th,i,u,w,c.turns[i][1][u:w])
            s, tokens = S.mention(th,i,u,w)
            cat = [c.v==v for v in L.CATS]
            dense.append(np.r_[np.asarray(cat)*1.7,1.,cue,s,node['basic'],node['context'],graph,
                               np.log1p(len(values)),np.log1p(len(c.turns))/3,
                               np.array(cue[:44])*cat[-1]*.6])
            words.append(lex+' '+local+' '+tokens)
            chars.append(char+' '+node['lexical'])
            for lo,hi,old in variants:
                literal = c.turns[i][1][lo:hi]
                if literal not in mapping:
                    mapping[literal] = len(names)
                    names.append(literal)
                    owner.append(h)
                boundary,_ = Q.boundary(c,i,t,lo,hi,old)
                spans.append((core,mapping[literal],i,lo,hi))
                form.append(boundary)
        if h and h%5000==0:
            print('T1',h,'chats',flush=True)
    result = dict(doc=np.array(doc,int), link=np.array(link,int), priors=np.array(priors,F),
                  edges=np.asarray(edges,F).reshape(-1,3), spans=np.array(spans,int),
                  form=np.array(form,F), dense=np.nan_to_num(np.clip(np.array(dense,F),-4.,4.)),
                  names=np.asarray(names,str), owner=np.array(owner,int),
                  windows=np.asarray(windows,int), category=np.asarray([L.CATS.index(c.v) for c in chats]))
    for key,x in [('words',L.hashed(words,'words')),('chars',L.hashed(chars,'chars')),
                  ('phrases',HashingVectorizer(n_features=4096,ngram_range=(1,2),
                 token_pattern=r'(?u)\b\w+\b', alternate_sign=False,norm=None,dtype=F).transform(sentences.keys()))]:
        result[key+'_data'],result[key+'_index'],result[key+'_ptr'] = x.data,x.indices,x.indptr
        result[key+'_shape'] = x.shape
    print('T1 phrases, anchors, spans, literals',len(sentences),len(doc),len(spans),len(names),flush=True)
    return result


def prepare(path, dest):
    chats,y,parts,indices = Q.dataset(path)
    fake, meta = grammar()
    arrays = features(chats+fake)
    cache = pack(Path(dest)/'t_inputs.npz',raw=Q.data_key(path),version=VERSION,**arrays)
    return cache


# T1b. Fold-restricted text representations and exact surface likelihood.
def dataset(path, dest, cache=None):
    if cache is None:
        cache = prepare(path,dest)
    d = unpack(cache)
    if int(d.version)!=VERSION or str(d.raw)!=Q.data_key(path):
        raise ValueError('Feature cache mismatch')
    chats,y,parts,index = Q.dataset(path)
    return hydrate(d,chats,grammar()),chats,y,parts,index


def hydrate(d,chats,synthetic):
    for key in ('words','chars','phrases'):
        x = sp.csr_matrix((getattr(d,key+'_data'),getattr(d,key+'_index'),getattr(d,key+'_ptr')),
                          shape=tuple(getattr(d,key+'_shape')))
        setattr(d,key,x)
        for suffix in ('_data','_index','_ptr','_shape'):
            delattr(d,key+suffix)
    d.n = len(chats)
    fake, meta = synthetic
    d.meta = meta
    d.cf = d.n+np.flatnonzero([not m[-1] for m in meta])
    d.probe = d.n+np.flatnonzero([m[-1] for m in meta])
    d.cf_y = np.array([m[1] for m in meta],object)
    d.role = np.full(len(d.doc),-1,F)
    d.role[d.doc>=d.n] = np.array([flag for m in meta for flag in m[2]],F)
    assert np.array_equal(np.bincount(d.doc,minlength=len(d.category))[d.n:],
                          [len(m[2]) for m in meta])
    assert len(d.category)==len(chats)+len(fake)
    for row,t in zip(range(d.n,len(d.category)),d.cf_y):
        assert t==NONE or t in d.names[d.owner==row], (row,t)
    d.real = np.arange(d.n)
    d.sa,d.lit = d.spans[:,:2].T
    assert np.array_equal(d.owner[d.lit],d.doc[d.sa])
    d.src,d.dst = d.edges[:,:2].astype(int).T
    d.serv = d.category==L.CATS.index(FOCUS)
    d.coef = np.where(d.serv,1.,.65).astype(F)
    d.mult = np.bincount(d.lit)
    d.support = np.zeros(len(d.category),int)
    d.support[:] = np.bincount(np.unique(np.c_[d.doc[d.sa],d.spans[:,2]],axis=0)[:,0],
                               minlength=len(d.category))
    return d


def frequency(x, rows, minimum):
    count = np.bincount(x[rows].indices,minlength=x.shape[1])
    return np.where(count>=minimum,1.+np.log((len(rows)+1)/(count+1)),0.).astype(F)


def tf(x, idf):
    x = x.copy()
    x.data = (1.+np.log(x.data))*idf[x.indices]
    x.eliminate_zeros()
    return normalize(x,copy=False)


class Sample:
    """All pointers are local to rows. Empty lists retain both abstention classes."""
    def __init__(self,d,rows,y=None):
        self.rows = rows = np.asarray(rows,int)
        self.n = len(rows)
        where = np.full(len(d.category),-1,int)
        where[rows] = np.arange(self.n)
        self.a = a = np.flatnonzero(where[d.doc]>=0)
        self.s = s = np.flatnonzero(where[d.doc[d.sa]]>=0)
        self.ids = ids = np.flatnonzero(where[d.owner]>=0)
        self.h = where[d.doc[a]]
        self.doc = where[d.owner[ids]]
        self.ix = np.searchsorted(a,d.sa[s])
        self.lit = np.searchsorted(ids,d.lit[s])
        self.inv = (1/d.mult[d.lit[s]]).astype(F)
        self.boundary = d.form[s]
        self.weight = d.coef[rows]
        self.out = np.column_stack([np.ones(self.n), d.serv[rows],
                                     np.log1p(np.bincount(self.h,minlength=self.n))]).astype(F)
        if y is not None:
            assert None not in y[rows]
            self.gold = (d.names[ids]==y[rows][self.doc]).astype(F)
            self.miss = ((y[rows]!=NONE)&(np.bincount(self.doc,weights=self.gold,minlength=self.n)==0)).astype(F)
        mask = where[d.doc[d.src]]>=0
        self.src = np.searchsorted(a,d.src[mask])
        self.dst = np.searchsorted(a,d.dst[mask])
        self.edge = d.edges[mask,2]
        self.cues = d.priors[a]
        self.corrected = d.link[a,2]>0
        self.role = d.role[a]


def scatter(ix, vals, n):
    if vals.ndim==1:
        return np.bincount(ix,vals,minlength=n).astype(F)
    return np.stack([np.bincount(ix,v,minlength=n) for v in vals.T],axis=1).astype(F)


def distribution(b, events, form, outside):
    # Exactly one outcome for each literal, plus NONE and missing.
    score = events[b.ix]+b.boundary@form
    raw = np.exp(np.clip(score,-35,35))*b.inv[:,None]
    mass = scatter(b.lit,raw,len(b.ids))
    miss = np.exp(np.clip(b.out@outside,-28,28))
    none = 1./(1.+miss+scatter(b.doc,mass,b.n))
    return mass*none[b.doc],miss*none,none,raw/np.maximum(mass[b.lit],1.e-30)


def derivative(b, output, weight):
    p, miss, null, share = output
    force = (p-b.gold[:,None])*weight[b.doc,None]
    each = force[b.lit]*share
    return (scatter(b.ix,each,len(b.a)), b.boundary.T@each,
            b.out.T@((miss-b.miss[:,None])*weight[:,None]))


class Adam:
    def __init__(self):
        self.v,self.m,self.t = {},{},0

    def update(self, params, grads, rate, decay=0.):
        self.t += 1
        step = rate*np.sqrt(1.-.99**self.t)/(1.-.9**self.t)
        for k,g in grads.items():
            if k not in self.v:
                self.v[k],self.m[k] = np.zeros_like(g),np.zeros_like(g)
            m,v = self.m[k],self.v[k]
            m *= .9
            m += .1*g
            v *= .99
            v += .01*g*g
            params[k] *= 1.-rate*decay
            params[k] -= F(step)*m/(np.sqrt(v)+1.e-7)


def recurrent(x, a, u):
    """Three steps towards the center. Both directions share the phrase projection."""
    h = np.zeros((len(x),u.shape[0]),F)
    cache = []
    for t in range(3):
        v = x[:,t]
        r,z,n = np.split(v@a,3,axis=1)
        r0,z0,n0 = np.split(h@u,3,axis=1)
        r,z = expit(r+r0),expit(z+z0)
        n = np.tanh(n+r*n0)
        cache.append((v,h,r,z,n,n0))
        h = z*h+(1.-z)*n
    return h,cache


def backward(g, cache, a, u):
    da,du = np.zeros_like(a),np.zeros_like(u)
    dx = []
    for v,h,r,z,n,n0 in reversed(cache):
        dn = g*(1.-z)*(1.-n*n)
        dr,dz = dn*n0*r*(1.-r),g*(h-n)*z*(1.-z)
        dv = np.concatenate((dr,dz,dn),1)
        dh = np.concatenate((dr,dz,dn*r),1)
        da += v.T@dv
        du += h.T@dh
        dx.append(dv@a.T)
        g = g*z+dh@u.T
    return np.stack(dx[::-1],axis=1),da,du


def encode(params, phrases, windows, training=False):
    look, back = np.unique(windows,return_inverse=True)
    matrix = phrases[look]
    x = np.tanh(matrix@params['embedding'])
    v = x[back.reshape(windows.shape)]
    f,c = recurrent(v[:,:3],params['fw'],params['fu'])
    r,h = recurrent(v[:,4:1:-1],params['bw'],params['bu'])
    result = np.concatenate([f,r],axis=1)
    if not training:
        return result
    return result,(c,h,matrix,x,back.reshape(windows.shape))


def propagate(params, cache, gradient):
    c,h,matrix,x,back = cache
    left, right = np.split(gradient,2,axis=1)
    df,fw,fu = backward(left,c,params['fw'],params['fu'])
    db,bw,bu = backward(right,h,params['bw'],params['bu'])
    dz = np.zeros_like(x)
    np.add.at(dz,back[:,:3],df)
    np.add.at(dz,back[:,4:1:-1],db)
    de = matrix.T@((1.-x*x)*dz)
    return dict(embedding=de,fw=fw,fu=fu,bw=bw,bu=bu)


def init_net(d, seed):
    rng = np.random.default_rng(seed)
    def new(shape,sd):
        return rng.normal(0.,sd,size=shape).astype(F)
    return dict(embedding=new((d.phrases.shape[1],64),.09),
                fw=new((64,96),.11),fu=new((32,96),.13),
                bw=new((64,96),.11),bu=new((32,96),.13),
                heads=new((64,1),.08),dense=new((d.dense.shape[1],1),.009),
                form=np.zeros((d.form.shape[1],1),F),outside=np.array([[-5.],[0.],[0.]],F))


def fold_text(d,tr,held):
    which = np.isin(d.doc,tr)
    # IDF comes only from training examples, with no synthetic families.
    selected = np.flatnonzero(which)
    terms = d.windows[selected].ravel()
    idf = frequency(d.phrases,terms[terms!=0],2)
    phrases = tf(d.phrases,idf)
    rows = np.r_[tr,held,d.cf,d.probe]
    anchors = np.flatnonzero(np.isin(d.doc,rows))
    lexical,lex_idf = [],[]
    for x in (d.words,d.chars):
        weights = frequency(x,selected,4)
        active = np.flatnonzero(weights)
        lex_idf.append((active,weights[active]))
        lexical.append(tf(x[anchors][:,active],weights[active]))
    lex = sp.hstack(lexical,format='csr')
    lookup = np.full(len(d.doc),-1,int)
    lookup[anchors] = np.arange(len(anchors))
    return SimpleNamespace(phrases=phrases,ids=anchors,lex=lex,index=lookup,
                           idf=idf,lex_idf=lex_idf)


def train_encoder(d, tr, y, text, seed):
    """Shared supervised warm-up for all four arms, fitted independently per split."""
    rng = np.random.default_rng(seed)
    net, adam = init_net(d,seed), Adam()
    lex = np.zeros((text.lex.shape[1],1),F)
    rows = tr[np.isin(tr,d.doc)]
    for epoch in range(2):
        order = rng.permutation(rows)
        for j in range(0,len(order),512):
            b = Sample(d,order[j:j+512],y)
            a = b.a
            h,cache = encode(net,text.phrases,d.windows[a],True)
            sparse = text.lex[text.index[a]]
            scores = d.dense[a]@net['dense']+h@net['heads']+sparse@lex
            out = distribution(b,scores,net['form'],net['outside'])
            g,form,miss = derivative(b,out,b.weight/len(a))
            grads = propagate(net,cache,g@net['heads'].T)
            grads.update(dense=d.dense[a].T@g,heads=h.T@g,form=form,outside=miss)
            adam.update(net,grads,.009 if epoch==0 else .005,decay=.035)
            lex += -.9*(sparse.T@(g*len(a))+.008*lex)
    x = np.zeros((len(d.doc),64),F)
    for start in range(0,len(text.ids),2048):
        a = text.ids[start:start+2048]
        x[a] = encode(net,text.phrases,d.windows[a])
    skip = np.zeros((len(d.doc),1),F)
    skip[text.ids] = text.lex@lex
    return x,skip,net,lex


# T2. Three-site conditional random field and a persistent validity flag.
def transitions():
    # States at the preceding, focal and subsequent event use the same transition law.
    w = np.zeros((7,7),F)
    w[1,4],w[2,4],w[3,4] = .95,-1.25,.15
    w[1,5],w[2,5] = -.35,.6
    w[4,4],w[4,5],w[4,6] = .5,.28,.5
    w[5,4],w[5,5] = -.4,-.1
    return w


def state_inputs(b):
    left = softmax(b.cues[:,0],axis=1)
    right = softmax(b.cues[:,1],axis=1)
    # A correction is an alternative only if it links to this very mention.
    correction = right[:,6]*b.corrected
    right[:,6] -= correction
    return left,right,correction


def chain(z, context, w):
    """Exact sum over 7^3 local paths. An explicit correction clears validity."""
    left,right,corr = context
    kernel = np.exp(w)
    l = left@kernel
    r = right@kernel.T
    joint = l*(r+corr[:,None]*kernel[:,6])
    joint[:,4] = 0.
    joint /= np.sum(joint,axis=1,keepdims=True)
    # Six non-accepting center states get equal prior mass conditional on exclusion.
    other = (l*r).sum(1)+(l@kernel[:,6])*corr-l[:,4]*(r[:,4]+corr*kernel[4,6])
    active = l[:,4]*r[:,4]
    removed = l[:,4]*corr*kernel[4,6]
    base = 6.*np.exp(np.clip(z,-30.,30.))/other
    reset = base*removed
    log_odds = np.log(base*active)-np.log1p(reset)
    return log_odds, (kernel,l,r,joint,reset/(1.+reset))


def chain_grad(g, context, cache):
    left,right,corr = context
    kernel,l,r,joint,reset = cache
    gz = g*(1.-reset)
    # center != valid contributes through the alternative path partition.
    alt = -joint*gz[:,None]
    dl = alt.copy()
    dl[:,4] = gz
    dk = left.T@(dl/l)
    full = right.copy()
    full[:,6] += corr
    dk += (alt/(r+corr[:,None]*kernel[:,6])).T@full
    dk[4] += (g/r[:,4])@right
    dw = dk*kernel
    dw[4,6] -= g@reset
    return gz,dw


def rival(b, offered):
    score = np.zeros(len(b.a),F)
    winner = np.full(len(b.a),-1,int)
    if len(b.src):
        pressure = b.edge*offered[b.dst]
        np.maximum.at(score,b.src,pressure)
        pick = pressure==score[b.src]
        np.maximum.at(winner,b.src[pick],np.flatnonzero(pick))
    return score,winner


def init_heads(net):
    x = np.vstack([net['dense'],net['heads']])
    return dict(w=np.repeat(x,4,axis=1), form=np.repeat(net['form'],4,axis=1),
                outside=np.repeat(net['outside'],4,axis=1),
                trans=np.stack([transitions(),transitions()]),
                strength=np.array([.55,.55],F))


def forward(b, p):
    local = b.x@p['w']+b.skip
    flags = local.copy()
    scores = local.copy()
    memory = []
    for j,k in enumerate((1,3)):
        v,c = chain(local[:,k],b.state,p['trans'][j])
        flags[:,k] = v
        pressure,pick = rival(b,expit(v))
        scores[:,k] = v-p['strength'][j]*pressure
        memory.append((c,pressure,pick))
    return distribution(b,scores,p['form'],p['outside']), flags, memory


def paired_grad(b, logits):
    """Supervise validity, directed changes and invariance on known controlled pairs."""
    # The same template pair never supplies labels on real chats.
    role = b.role
    expected = role[:,None]
    left,right = b.stable_left,b.stable_right
    p = expit(logits)
    grad = (.10/len(role))*(p-expected)
    if len(left):
        diff = p[left]-p[right]
        g = (.20/len(left))*diff
        grad[left] += g*p[left]*(1-p[left])
        grad[right] -= g*p[right]*(1-p[right])
    pos,neg = b.switch_pos,b.switch_neg
    if len(pos):
        direction = (.10/len(pos))*expit(logits[neg]-logits[pos])
        grad[pos] -= direction
        grad[neg] += direction
    return grad


def head_gradient(b,p,cf=False):
    output,flags,memory = forward(b,p)
    weights = np.full(b.n,.20/b.n,F) if cf else b.weight/b.weight.sum()
    g,form,miss = derivative(b,output,weights)
    if cf:
        g[:,:2],form[:,:2],miss[:,:2] = 0.,0.,0.
        aux = paired_grad(b,flags[:,2:])
        g[:,2] += aux[:,0]
    trans = np.zeros_like(p['trans'])
    strength = np.zeros_like(p['strength'])
    for j,k in enumerate((1,3)):
        if cf and j==0:
            continue
        cache,pressure,pick = memory[j]
        strength[j] = -(pressure@g[:,k])
        active = np.flatnonzero(pick>=0)
        u = pick[active]
        v = b.dst[u]
        offer = expit(flags[v,k])
        extra = -p['strength'][j]*g[active,k]*b.edge[u]*offer*(1-offer)
        np.add.at(g[:,k],v,extra)
        if cf:
            g[:,k] += aux[:,1]
        g[:,k],trans[j] = chain_grad(g[:,k],b.state,cache)
    return dict(w=b.x.T@g,form=form,outside=miss,trans=trans,strength=strength)


def attach(b, d, x, skip):
    b.x = np.concatenate([d.dense[b.a],x[b.a]],axis=1)
    b.skip = skip[b.a]
    b.state = state_inputs(b)
    return b


def counterfactual_batch(d, pairs, x, skip):
    rows = np.stack([d.cf[2*pairs],d.cf[2*pairs+1]],axis=1).ravel()
    assert not np.intersect1d(rows,d.probe).size
    y = np.full(len(d.category),None,object)
    y[d.cf] = d.cf_y[d.cf-d.n]
    b = attach(Sample(d,rows,y),d,x,skip)
    assert not b.miss.any() and (b.role>=0).all()
    l,r = np.flatnonzero(b.h%2==0),np.flatnonzero(b.h%2==1)
    assert np.array_equal(b.h[l]+1,b.h[r])
    stable = np.array([d.meta[i-d.n][3] for i in rows])[b.h[l]]
    b.stable_left,b.stable_right = l[stable],r[stable]
    changed = b.role[l] > b.role[r]
    b.switch_pos,b.switch_neg = l[changed],r[changed]
    return b


def train_heads(d, tr, va, y, text, seed, edits=None):
    """Four heads in one matrix. Columns have disjoint gradients and optimizer states."""
    x,skip,net,lex = train_encoder(d,tr,y,text,seed)
    params,adam = init_heads(net),Adam()
    rng = np.random.default_rng(seed+13)
    # No calibration or held outcome is used to score checkpoints.
    held = attach(Sample(d,va),d,x,skip)
    diagnostics = [edited_sample(alt,rows,text,net,lex) for alt,rows in (edits or [])]
    real = rng.permutation(tr)
    batches = [attach(Sample(d,rows,y),d,x,skip)
               for rows in np.array_split(real,max(2,len(tr)//1150))]
    pairs = np.arange(len(d.cf)//2)
    # Batches contain mutually disjoint pairs, including both sides exactly once per epoch.
    pairs = [counterfactual_batch(d,v,x,skip) for v in np.array_split(
             rng.permutation(pairs),len(batches))]
    for epoch in range(1,max(EPOCHS)+1):
        order = rng.permutation(len(batches))
        for j,k in zip(order,rng.permutation(len(pairs)),strict=True):
            grad = head_gradient(batches[j],params)
            delta = head_gradient(pairs[k],params,True)
            for key in grad:
                grad[key] += delta[key]
            # Each head regularizes its own textual and form corrections.
            grad['w'] += .002*params['w']
            grad['form'] += .002*params['form']
            grad['trans'] += .003*(params['trans']-transitions())
            adam.update(params,grad,.009 if epoch<=4 else .005 if epoch<=8 else .003)
            np.clip(params['strength'],0.,3.,out=params['strength'])
        if epoch in EPOCHS:
            out, validity, _ = forward(held,params)
            p,miss,null,share = out
            assert np.allclose(scatter(held.doc,p,held.n)+miss+null,1.,atol=1.e-5)
            changed = [np.concatenate(forward(alt,params)[0][:3]) for alt in diagnostics]
            yield epoch,np.concatenate([p,miss,null]),expit(validity),share,changed


def job_list(parts,index,name):
    # Each unordered pair excludes the same two blocks for both inner uses.
    for omit,_,tr,held in Q.split_jobs(parts,index,final=(name=='strict')):
        yield omit,tr,held


def identity(path):
    return dict(raw=Q.data_key(path),version=VERSION,epochs=list(EPOCHS),seeds=list(SEEDS))


def filename(name,omit):
    return name+'_'+(''.join(str(i) for i in omit) or 'deploy')+'.npz'


def edit_views(d,chats,parts):
    """Sensitivity only. Rebuild all features after removing seller messages."""
    rows = R.training_rows(parts,())
    rows = rows[d.serv[rows]]
    links = [set() for _ in range(d.n)]
    for h,t in zip(d.doc,d.link[:,0]):
        if h<d.n and t>0:
            links[h].add(t-1)
    copies = []
    for all_sellers in (False,True):
        for i in rows:
            c = chats[i]
            turns = tuple((s,t) for j,(s,t) in enumerate(c.turns)
                          if not s or (not all_sellers and j not in links[i]))
            copies.append(L.Dialog(c.uid,c.v,turns,c.group,c.template))
    alt = hydrate(SimpleNamespace(**features(copies)),copies,([],[]))
    real = Sample(d,rows)
    for ix in np.split(np.arange(len(copies)),2):
        view = Sample(alt,ix)
        assert np.array_equal(real.doc,view.doc)
        assert np.array_equal(d.names[real.ids],alt.names[view.ids])
    return alt,rows


def edited_sample(d,rows,text,net,lex):
    b = Sample(d,rows)
    phrases = tf(d.phrases,text.idf)
    x = encode(net,phrases,d.windows[b.a])
    b.x = np.concatenate([d.dense[b.a],x],axis=1)
    matrices = [tf(data[b.a][:,active],idf)
                for data,(active,idf) in zip((d.words,d.chars),text.lex_idf)]
    b.skip = sp.hstack(matrices,format='csr')@lex
    b.state = state_inputs(b)
    return b


def run_job(d,chats,y,tr,held,omit,stamp,dest,views=None):
    Q.validate_split(chats,tr,held,bool(omit))
    assert tr.max()<d.n and held.max()<d.n
    va = np.r_[held[d.serv[held]],d.probe]
    text = fold_text(d,tr,va)
    labels = O.masked(y,tr)
    start = time.monotonic()
    checkpoints = []
    edits = []
    if views is not None:
        alt,rows = views
        loc = np.searchsorted(rows,held[d.serv[held]])
        assert np.array_equal(rows[loc],held[d.serv[held]])
        edits = [(alt,loc),(alt,len(rows)+loc)]
    for seed in SEEDS:
        result = list(train_heads(d,tr,va,labels,text,seed,edits))
        checkpoints.append([np.stack([r[k] for r in result]) for k in (1,2,3,4)])
    mean = [np.mean([v[i] for v in checkpoints],axis=0,dtype=np.float64) for i in range(4)]
    if dest.exists() and edits:
        old = unpack(dest)
        if str(old.signature)==stamp and not hasattr(old,'edits'):
            np.testing.assert_allclose(old.prob,mean[0],atol=1.e-7)
    pack(dest,signature=stamp,rows=va,train=tr,prob=mean[0],valid=mean[1],share=mean[2],
         edits=mean[3])
    print(dest.name,'seconds',round(time.monotonic()-start,1),flush=True)


def fit_all(data,path,folder,repeat=True,resume=True):
    d,chats,y,parts,index = data
    folder = Path(folder)
    stamp = json.dumps(identity(path),sort_keys=True)
    views = None
    with threadpool_limits(limits=1):
        for name in R.SPLITS[:2 if repeat else 1]:
            for omit,tr,held in job_list(parts[name],index,name):
                dest = folder/filename(name,omit)
                if resume and dest.exists():
                    z = unpack(dest)
                    if str(z.signature)==stamp and np.array_equal(z.train,tr) and np.array_equal(
                            z.rows,np.r_[held[d.serv[held]],d.probe]) and (
                            len(omit)!=1 or hasattr(z,'edits')):
                        continue
                if len(omit)==1 and views is None:
                    views = edit_views(d,chats,parts[name])
                run_job(d,chats,y,tr,held,omit,stamp,dest,views if len(omit)==1 else None)


# T4. Select epoch, temperature and threshold on original inner predictions.
def load_block(d,folder,name,omit,tr,held,stamp):
    z = unpack(Path(folder)/filename(name,omit))
    if (str(z.signature)!=stamp or not np.array_equal(z.train,tr)
            or not np.array_equal(z.rows,np.r_[held[d.serv[held]],d.probe])):
        raise ValueError('Wrong checkpoint split or settings')
    assert not np.intersect1d(tr,z.rows).size
    a = Sample(d,z.rows)
    z.p,z.out,z.null = np.split(z.prob,[len(a.ids),len(a.ids)+a.n],axis=1)
    assert np.allclose(z.p.sum(axis=1)+z.out.sum(axis=1)+z.null.sum(axis=1),a.n,atol=.001)
    for j in range(len(EPOCHS)):
        assert np.allclose(scatter(a.doc,z.p[j],a.n)+z.out[j]+z.null[j],1.,atol=2.e-5)
    z.a = a
    return z


def select(d,z,rows):
    """Return probability slices in exactly the order of rows, including empty chats."""
    b = Sample(d,rows)
    loc = np.full(len(d.category),-1,int)
    loc[z.rows] = np.arange(len(z.rows))
    subset = loc[rows]
    if (subset<0).any():
        raise ValueError('Misaligned rows')
    k = np.searchsorted(z.a.ids,b.ids)
    assert np.array_equal(z.a.ids[k],b.ids)
    prob = np.concatenate([z.p[:,k],z.out[:,subset],z.null[:,subset]],axis=1)
    return b,prob


def scale(p,doc,n,temp):
    values = np.power(np.maximum(p,1.e-12),1./temp)
    return values/np.bincount(doc,weights=values,minlength=n)[doc]


def layout(b):
    return np.r_[b.doc,np.arange(b.n),np.arange(b.n)]


def top(b, prob):
    choice = np.full(b.n,-1,int)
    strength = np.zeros(b.n)
    if len(b.ids):
        score = prob[:len(b.ids)]
        np.maximum.at(strength,b.doc,score)
        winner = score==strength[b.doc]
        np.maximum.at(choice,b.doc[winner],b.ids[winner])
    return choice,strength


def tune(d, labels, slices):
    rows = np.concatenate([b.rows for b,p in slices])
    assert len(rows)==len(np.unique(rows)) and np.max(rows)<d.n
    assert np.array_equal(np.sort(rows),np.flatnonzero(labels!=None))
    b = Sample(d,rows,labels)
    merged = np.empty((len(EPOCHS),len(b.ids)+2*b.n,len(VARIANTS)))
    offset = 0
    for block,p in slices:
        k = np.searchsorted(b.ids,block.ids)
        j = len(b.ids)+offset+np.arange(block.n)
        merged[:,np.r_[k,j,j+b.n]] = p
        offset += block.n
    assert offset == b.n and np.isfinite(merged).all()
    doc = layout(b)
    correct = np.r_[b.gold,b.miss,labels[rows]==NONE].astype(bool)
    assert np.all(np.bincount(doc[correct],minlength=b.n)==1)
    gold = np.where(labels[rows]==NONE,-1,-2)
    ok = b.gold.astype(bool)
    gold[b.doc[ok]] = b.ids[ok]
    result = []
    for j,model in enumerate(VARIANTS):
        losses = -np.log(np.maximum(merged[:,correct,j],1.e-12)).mean(1)
        epoch = int(np.argmin(losses))
        p = merged[epoch,:,j]
        def nll(t):
            return -np.log(scale(p,doc,b.n,t)[correct]).mean()
        fit = minimize_scalar(nll,bounds=(.55,2.5),method='bounded',options={'xatol':1.e-5})
        if not fit.success:
            raise RuntimeError(fit.message)
        temp = float(fit.x)
        leader,confidence = top(b,scale(p,doc,b.n,temp))
        quality = [R.metric(R.counts(gold,np.where(confidence>=cut,leader,-1))) for cut in CUTS]
        ix = int(np.argmax(quality))
        result.append(dict(model=model,epoch=EPOCHS[epoch],temperature=temp,
                           cut=CUTS[ix],inner_n=len(rows),inner_f1=quality[ix],
                           nll4=losses[0],nll8=losses[1],nll12=losses[2],
                           nll_calibrated=fit.fun))
    return result


def tuning_inputs(d,blocks,parts,omit,y):
    slices = []
    for child,rows in R.child_indices(parts,omit):
        assert set(child)>set(omit)
        z = blocks[child]
        assert not np.intersect1d(z.train,np.r_[rows,blocks[omit].rows]).size
        slices.append(select(d,z,rows[d.serv[rows]]))
    train = R.training_rows(parts,omit)
    return O.masked(y,train[d.serv[train]]),slices


def calibrated(d,z,rows,rules):
    b,raw = select(d,z,rows)
    doc = layout(b)
    p = np.empty(raw.shape[1:],float)
    answer,leaders,scores = {},{},{}
    for j,rule in enumerate(rules):
        name = rule['model']
        assert name == VARIANTS[j]
        e = EPOCHS.index(rule['epoch'])
        p[:,j] = scale(raw[e,:,j],doc,b.n,rule['temperature'])
        leaders[name],scores[name] = top(b,p[:,j])
        answer[name] = np.where(scores[name]>=rule['cut'],leaders[name],-1)
    return b,p,answer,leaders,scores


def probe(d,z,rules,fold):
    b,p,answer,_,_ = calibrated(d,z,d.probe,rules)
    meta = [d.meta[i-d.n] for i in d.probe]
    result = []
    for model,ids in answer.items():
        for kind in FAMILIES:
            idx = [i for i in range(0,len(meta),2) if meta[i][0]==kind]
            hits = [sum(R.literal(d,ids[j])==meta[j][1] for j in (i,i+1)) for i in idx]
            result.append(dict(fold=fold,model=model,family=kind,pairs=len(idx),
                               both=sum(v==2 for v in hits),correct_sides=sum(hits)))
    return result


def sensitivity(d,z,rules,fold):
    rows = z.rows[z.rows<d.n]
    b,_,original,_,_ = calibrated(d,z,rows,rules)
    result = []
    for i,kind in enumerate(('remove_links','buyer_only')):
        for j,rule in enumerate(rules):
            raw = z.edits[EPOCHS.index(rule['epoch']),i,:,j]
            assert len(raw)==len(b.ids)+2*b.n
            assert np.allclose(np.bincount(layout(b),weights=raw),1.,atol=2.e-5)
            leader,score = top(b,scale(raw,layout(b),b.n,rule['temperature']))
            changed = np.where(score>=rule['cut'],leader,-1)
            old = original[rule['model']]
            result.append(dict(fold=fold,model=rule['model'],edit=kind,n=b.n,
                          changed=int(sum(old!=changed)),lost=int(sum((old>=0)&(changed<0))),
                          added=int(sum((old<0)&(changed>=0))),
                          replaced=int(sum((old>=0)&(changed>=0)&(old!=changed)))))
    return result


def reference(path,split):
    # Do not expose historical targets, previous diagnostics or scores to T.
    keys = ('chat_id','vertical','fold','turn','begin','end',*BASES)
    with zipfile.ZipFile(path) as z,io.TextIOWrapper(
            z.open('predictions_'+split+'.csv'),encoding='utf-8-sig',newline='') as f:
        rows = [{k:r[k] for k in keys} for r in csv.DictReader(f)]
    byid = {r['chat_id']:r for r in rows}
    assert len(rows)==len(byid)
    return byid


def diagnostics(d,z,b,prob,rules,fold,chats):
    # Aggregate probabilities refer to literal strings. Coordinates use the
    # most strongly supporting appearance in the ensemble.
    ep = EPOCHS.index(rules[-1]['epoch'])
    anchor = np.searchsorted(z.a.a,b.a)
    span = np.searchsorted(z.a.s,b.s)
    assert np.array_equal(z.a.s[span],b.s)
    share = z.share[ep,span,-1]
    best = np.full(len(b.ids),-np.inf)
    np.maximum.at(best,b.lit,share)
    chosen = np.full(len(b.ids),len(b.s),int)
    np.minimum.at(chosen,b.lit,np.where(share==best[b.lit],np.arange(len(b.s)),len(b.s)))
    chosen = b.s[chosen]
    support = z.valid[ep,anchor,-1]
    pressure,_ = rival(b,support)
    result = []
    loc = np.searchsorted(b.a,d.sa[chosen])
    for j,k in enumerate(b.ids):
        c = chats[d.owner[k]]
        a,literal,i,u,w = d.spans[chosen[j]]
        assert literal==k and not c.turns[i][0] and c.turns[i][1][u:w]==d.names[k]
        q,r,cor = d.link[a]
        item = dict(chat_id=c.uid,fold=fold,literal=d.names[k],turn=i+1,begin=u,end=w,
                    linked_turn=q,response_turn=r,correction_turn=cor,
                    role=ROLES[int(np.argmax(d.priors[a,0]))],valid=support[loc[j]],
                    stronger_rival=pressure[loc[j]],mentions=d.mult[k])
        item.update({name:prob[j,v] for v,name in enumerate(VARIANTS)})
        result.append(item)
    return result


def predict(d,chats,z,held,rules,fold,baseline):
    b,p,answer,leaders,scores = calibrated(d,z,held[d.serv[held]],rules)
    cand = diagnostics(d,z,b,p,rules,fold,chats)
    rows = []
    pos = {row:i for i,row in enumerate(b.rows)}
    index = {k:j for j,k in enumerate(b.ids)}
    for i in held:
        c = chats[i]
        ref = baseline[c.uid]
        assert ref['vertical']==c.v and int(ref['fold'])==fold
        rec = dict(chat_id=c.uid,vertical=c.v,fold=fold)
        rec.update({k:ref[k] for k in BASES})
        rec.update({k:rec['R'] for k in VARIANTS})
        rec.update(dict.fromkeys(('buyer_turns','top','second','p_best','p_second',
                                  'p_none','p_missing','linked_turn','response_turn',
                                  'correction_turn','role','valid','stronger_rival','turn','begin','end'),''))
        if i in pos:
            h = pos[i]
            for key in VARIANTS:
                rec[key] = R.literal(d,answer[key][h])
            rec.update(buyer_turns=d.support[i],top=R.literal(d,leaders['T'][h]),p_best=scores['T'][h],
                       p_none=p[len(b.ids)+b.n+h,-1],p_missing=p[len(b.ids)+h,-1])
            if leaders['T'][h]>=0:
                best = index[leaders['T'][h]]
                row = cand[best]
                rec.update({k:row[k] for k in ('linked_turn','response_turn','correction_turn',
                           'role','valid','stronger_rival')})
                if rec['T']!=NONE:
                    rec.update({k:row[k] for k in ('turn','begin','end')})
                lo,hi = np.searchsorted(b.doc,[h,h+1])
                if hi-lo>1:
                    second = max((j for j in range(lo,hi) if j!=best),key=lambda j:p[j,-1])
                    rec.update(second=d.names[b.ids[second]],p_second=p[second,-1])
        else:
            rec.update({k:ref[k] for k in ('turn','begin','end')})
        if rec['T']!=NONE:
            side,text = c.turns[int(rec['turn'])-1]
            assert not side and text[int(rec['begin']):int(rec['end'])]==rec['T']
        rec['action'] = R.action(rec['R'],rec['T'])
        rows.append(rec)
    return rows,cand


# T5. Freeze all predictions before joining any evaluation targets.
METHODS = BASES+VARIANTS


def leader_audit(svc,candidates):
    present = {(v['chat_id'],v['literal']) for v in candidates}
    positive = [r for r in svc if r['target']!=NONE]
    correct = [r for r in positive if r['target']==r['top']]
    recovered = [r for r in svc if r['action']=='restore']
    # Text containment is a proxy for boundary errors, not a semantic annotation.
    return dict(positives=len(positive),
                reachable=sum((r['chat_id'],r['target']) in present for r in positive),
                right_top=len(correct),right_second=sum(r['second']==r['target'] for r in positive),
                withheld=sum(r['T']==NONE for r in correct),
                exact=sum(r['T']==r['target'] for r in positive),
                nested_errors=sum(r['error_T']=='wrong' and
                              (r['T'] in r['target'] or r['target'] in r['T']) for r in positive),
                restored=len(recovered),restored_exact=sum(r['T']==r['target'] for r in recovered))


def report(dest,name,rows,candidates,chats,truth):
    assert len(rows)==len(chats)==len({r['chat_id'] for r in rows})
    assert all(r['chat_id']==c.uid for r,c in zip(rows,chats))
    svc = [r for r in rows if r['vertical']==FOCUS]
    if name=='test':
        assert truth is None and all('target' not in r for r in rows)
        L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r['T']) for r in rows],chats,dest)
    else:
        for r,t in zip(rows,truth,strict=True):
            assert t is not None
            r['target'] = t
            for key in METHODS:
                r['error_'+key] = Q.classify(t,r[key])
        metrics = L.performance(rows,METHODS)
        L.save(dest,'summary_'+name,metrics)
        if name!='val':
            L.save(dest,'folds_'+name,[dict(fold=k,**m) for k in range(1,6)
                for m in L.performance([r for r in rows if r['fold']==k],METHODS)])
        intervals = []
        for key in METHODS[:-1]:
            pair = [dict(chat_id=r['chat_id'],target=r['target'],L=r[key],M=r['T']) for r in rows]
            intervals.extend(dict(baseline=key,**v) for v in M.paired(pair,chats))
        L.save(dest,'intervals_'+name,intervals)
        changes = Counter((r['action'],r['error_R'],r['error_T']) for r in svc)
        L.save(dest,'transitions_'+name,[dict(action=a,before=b,after=c,n=n)
                for (a,b,c),n in sorted(changes.items())])
        subset = []
        for k in (0,1,2):
            group = [r for r in svc if min(2,r['buyer_turns'])==k]
            subset.extend(dict(turns='2+' if k==2 else str(k),chats=len(group),**m)
                          for m in L.performance(group,METHODS) if m['vertical']==FOCUS)
        L.save(dest,'by_turns_'+name,subset)
        L.save(dest,'leaders_'+name,[leader_audit(svc,candidates)])
        R.write_rows(dest,'errors_'+name,[r for r in rows if r['error_T']!='ok'],rows[0])
        for cat in (FOCUS,'Macro'):
            print(name,cat,{m['model']:round(m['F1'],6) for m in metrics if m['vertical']==cat},flush=True)
    L.save(dest,'predictions_'+name,rows)
    L.save(dest,'services_'+name,svc)
    L.save(dest,'candidates_'+name,candidates)
    R.write_rows(dest,'changes_'+name,[r for r in rows if r['action']!='keep'],rows[0])


def evaluate(data,path,dest,baseline,folder,name):
    d,chats,y,parts,index = data
    folds = parts[name]
    stamp = json.dumps(identity(path),sort_keys=True)
    blocks = {o:load_block(d,folder,name,o,tr,held,stamp)
              for o,tr,held in job_list(folds,index,name)}
    all_rows,all_candidates,order,policy,checks,audit = [],[],[],[],[],[]
    ref = reference(baseline,name)
    effects = []
    for omit in [(k,) for k in R.BLOCKS]+([()] if name=='strict' else []):
        z = blocks[omit]
        fold = omit[0]+1 if omit else 0
        rules = tune(d,*tuning_inputs(d,blocks,folds,omit,y))
        policy.extend(dict(fold=fold,**r) for r in rules)
        training = {chats[i].template for i in z.train}
        held = folds[omit[0]] if omit else np.r_[index['test'],index['val']]
        assert np.array_equal(z.train,R.training_rows(folds,omit))
        if omit:
            assert not training.intersection(chats[i].template for i in held)
        audit.append(dict(fold=fold,train=len(z.train),groups=len(training),held=len(held),
                          services=sum(d.serv[held]),inner_n=rules[-1]['inner_n'],
                          training_pairs=len(d.cf)//2,probe_pairs=len(d.probe)//2,seeds=len(SEEDS)))
        if omit:
            rows,cand = predict(d,chats,z,held,rules,fold,ref)
            all_rows.extend(rows)
            all_candidates.extend(cand)
            order.extend(held)
            checks.extend(probe(d,z,rules,fold))
            effects.extend(sensitivity(d,z,rules,fold))
        else:
            for split in ('test','val'):
                ix = index[split]
                rows,cand = predict(d,chats,z,ix,rules,fold,reference(baseline,split))
                sub = [chats[i] for i in ix]
                truth = None
                if split=='val':
                    gold = {r['chat_id']:r['target'] for r in L.read_rows(path,'val')}
                    truth = [gold[c.uid] for c in sub]
                report(dest,split,rows,cand,sub,truth)
    assert len(ref)==len(order) and np.array_equal(np.sort(order),Q.unite(folds,R.BLOCKS))
    report(dest,name,all_rows,all_candidates,[chats[i] for i in order],y[order])
    L.save(dest,'audit_'+name,audit)
    L.save(dest,'policy_'+name,policy)
    L.save(dest,'pairs_'+name,checks)
    L.save(dest,'context_'+name,effects)


def package(dest,repeat):
    splits = R.SPLITS[:2 if repeat else 1]
    names = ['answer']
    for name in (*splits,'test','val'):
        tables = ['predictions','services','candidates','changes']
        if name!='test':
            tables += ['summary','intervals','transitions','errors','leaders','by_turns']
        if name in splits:
            tables += ['folds','audit','policy','pairs','context']
        names.extend(k+'_'+name for k in tables)
    file = dest/'avito_14_results.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for k in names:
            z.write(dest/(k+'.csv'),k+'.csv')
    return S.seal(file)


def cache_files(repeat):
    from itertools import combinations
    yield 't_inputs.npz'
    for name in R.SPLITS[:2 if repeat else 1]:
        for size in (2,1):
            for omit in combinations(R.BLOCKS,size):
                yield 'folds/'+filename(name,omit)
    yield 'folds/'+filename('strict',())


def archive_cache(path,dest,baseline,repeat,cache):
    file = dest/'avito_14_replay.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(dict(**identity(path),repeat=repeat)))
        for key in cache_files(repeat):
            z.write(cache if key=='t_inputs.npz' else dest/key,key)
        for name in (*R.SPLITS[:2 if repeat else 1],'val','test'):
            refs = reference(baseline,name)
            buf = io.StringIO(newline='')
            w = csv.DictWriter(buf,fieldnames=list(next(iter(refs.values()))))
            w.writeheader()
            w.writerows(refs.values())
            z.writestr('predictions_'+name+'.csv',buf.getvalue())
    return S.seal(file)


def replay_cache(path,dest,replay,repeat):
    with zipfile.ZipFile(replay) as z:
        manifest = json.loads(z.read('manifest.json'))
        available = manifest.pop('repeat')
        if manifest!=identity(path) or (repeat and not available):
            raise ValueError('Replay source or split mismatch')
        for key in cache_files(repeat):
            file = dest/key
            file.parent.mkdir(exist_ok=True,parents=True)
            tmp = file.with_suffix('.partial')
            tmp.write_bytes(z.read(key))
            tmp.replace(file)
    return dest/'t_inputs.npz'


def run(path,dest='outputs/experiment_14',reference_archive=None,repeat=True,
        cache=None,replay=None,resume=True):
    path,dest = Path(path),Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    if replay is not None:
        cache = replay_cache(path,dest,replay,repeat)
        reference_archive = replay
    elif reference_archive is None:
        reference_archive = S.run(path,dest/'baseline',repeat=repeat)
    if cache is None:
        cache = prepare(path,dest)
    data = dataset(path,dest,cache)
    with threadpool_limits(limits=1):
        if replay is None:
            fit_all(data,path,dest/'folds',repeat,resume=resume)
            archive_cache(path,dest,reference_archive,repeat,cache)
        for name in R.SPLITS[:2 if repeat else 1]:
            evaluate(data,path,dest,reference_archive,dest/'folds',name)
    return package(dest,repeat)
