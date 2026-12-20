"""U. Conditional maximum, exact spelling and nested decisions, trained from scratch."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import re
import time
import zipfile

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito09 as O
import avito11 as Q
import avito12 as R
import avito13 as S
import avito14 as T
import avito16 as V
import avito17 as B

NONE, CATS = L.NONE, L.CATS
F = np.float32
NAMES = ('strict','repeat')
# Hyperparameters frozen for the two CV runs.
MIX = .45
PENALTY = 7.
VERSION = 1
STEPS = 60

# U1. Buyer-side spans from the exact same stateless Q/T extraction.
NEG = re.compile(r'не\s+(?:устраив|подход|потян|соглас|готов|могу|буду|интерес)|дорог|многовато|перебор|нет смысла')
YES = re.compile(r'устроит|подойд[её]т|(?:мне )?подходит|соглас|готов|давайте|заберу|беру\b|по рукам|оплачу|заплачу')
OFFER = re.compile(r'сдела\w*|сможете|готовы|возьм[её]тесь|выполни\w*|устроит|уложи\w*|согласны')
BUYBACK = re.compile(r'выкуп|скупк|продать|продаю|забер[её]те|купите|поч[её]м бер[её]те|сдать|дадите')
CASH = re.compile(r'руб|₽|тыс|тыщ|млн|\d\s*[кktтр]\b',re.I)
DOLLAR = re.compile(r'\$|доллар|usd')
EURO = re.compile(r'евро|€')
QUESTION = re.compile(r'[?]|поч[её]м|сколько|какая цена')
SPLIT = re.compile(r'[\n!?;]|\.(?=\s)')
NUM = re.compile(r'\d+(?:[, .]\d+)*')


def extra_inputs(d,chats):
    """Unit, topic, economic direction and negation. No IDs as features, no targets."""
    flags, sides, money, families, strings = [],[],[],[],[]
    for h,c in enumerate(chats):
        texts = [s.lower().replace('ё','е') for _,s in c.turns]
        for i,t,variants in Q.anchors(c):
            a=len(flags)
            assert d.doc[a]==h and not c.turns[i][0]
            s=texts[i]
            lo,hi=t['a'],t['end']
            raw=s[lo:hi]
            left=SPLIT.split(s[:lo])[-1][-80:]
            right=SPLIT.split(s[hi:])[0][:80]
            l=NUM.split(left)[-1][-48:]
            r=NUM.split(right)[0][:48]
            near=l+' @ '+r
            q,reply,correction=d.link[a]-1
            ask=texts[q][-170:] if q>=0 else ''
            ans=texts[reply][:140] if reply>=0 else ''
            negative=bool(NEG.search(near))
            positive=bool(YES.search(near)) and not negative
            cost=bool(Q.PAYER.search(near) or OFFER.search(near))
            sale=bool(BUYBACK.search(near) or Q.PAYEE.search(near))
            other=bool(Q.QUOTED.search(near) or Q.PAST.search(near))
            tariff=bool(QUESTION.search(s) and B.LOOK.search(near))
            budget=bool(B.PREF.search(ask))
            spec=bool(Q.Q_SPEC.search(ask))
            accept=bool(YES.search(ans))
            scope=bool(B.INCIDENTAL.search(near))
            per=Q.find_kind(Q.PER,near)
            topic=Q.find_kind(Q.TOPIC,near)
            currency='usd' if DOLLAR.search(raw+near) else 'eur' if EURO.search(raw+near) else 'rub'
            amount=float(t['value'])
            value=amount if np.isfinite(amount) and amount>0 else 0.
            known=bool(value and (value>=1000 or CASH.search(raw)))
            money.append(value)
            families.append((h,per,topic,currency,known) if value else (h,'unknown',a))
            f=[negative,positive,cost,sale,other,tariff,budget,spec,accept,scope,
               bool(BUYBACK.search(ask)),bool(Q.PRICE_REPLY.search(ans)),
               bool(NEG.search(ans)),bool(OFFER.search(ans)),bool(B.OWNER.search(near)),
               bool(Q.TOTAL.search(near)),bool(Q.RETRACT.search(near)),bool(per),bool(topic),
               bool(Q.FINAL.search(near)),bool(B.MEASURE.search(s[hi:])),known,
               budget and not spec,correction>=0,q>=0,reply>=0,
               cost and not sale,cost and sale,positive and not other,
               not (l+r).strip(),bool(Q.ALLOC.search(near)),bool(Q.CLOCK.search(near)),
               bool(B.FEE.search(near)),bool(NEG.search(l)),bool(NEG.search(r)),
               bool(B.MARK.search(l)),bool(QUESTION.search(s)),low_token(raw)]
            f=np.asarray(f,F)
            flags.append(np.r_[f,f*(c.v=='Services')*.72,
                         np.outer(f[:6],f[6:14]).ravel()*.55])
            sides.append(' '.join([*B.tokens('l',B.norm(l)),*B.tokens('r',B.norm(r)),
                         *B.tokens('q',B.norm(ask)),*B.tokens('s',B.norm(ans)),
                         'per_'+per,'topic_'+topic,'dir_'+str(int(cost)-int(sale))]))
            for u,w,_ in variants:
                k=len(strings)
                assert tuple(d.spans[k])==(a,d.lit[k],i,u,w)
                assert d.names[d.lit[k]]==c.turns[i][1][u:w]
                strings.append(Q.strip_numbers(s[max(0,u-9):u])+'<'+
                               Q.strip_numbers(s[u:w])+'>'+Q.strip_numbers(s[w:w+10]))
    assert len(flags)==np.sum(d.doc<d.n)
    d.extra=np.asarray(flags,F)
    d.money=np.asarray(money)
    d.families=families
    d.side=HashingVectorizer(n_features=32768,token_pattern=None,tokenizer=str.split,
                       alternate_sign=False,norm=None,dtype=F).transform(sides)
    d.shapes=HashingVectorizer(analyzer='char',ngram_range=(2,4),n_features=4096,
                          alternate_sign=False,dtype=F).transform(strings)


def low_token(text):
    return bool(re.search(r'\d\s*(?:к|k|т)\b',text))


def sums(ix,x,n):
    return np.bincount(ix,weights=x,minlength=n)


def peak(ix,x,n):
    out=np.full(n,-np.inf)
    np.maximum.at(out,ix,x)
    return out


def normalized(ix,z,n):
    w=np.exp(z-peak(ix,z,n)[ix])
    return w/sums(ix,w,n)[ix]


def layout(d,b):
    """Comparable anchors share one family. Unknown scales and objects stay separate."""
    groups,fams={},{}
    g,values,fg,docs=[],[],[],[]
    for j,a in enumerate(b.a):
        key=d.families[a]
        v=d.money[a]
        if (key,v) not in groups:
            groups[key,v]=len(groups)
            fg.append(fams.setdefault(key,len(fams)))
            values.append(v)
            docs.append(b.h[j])
        g.append(groups[key,v])
    b.g=np.asarray(g,int)
    b.ng=len(groups)
    b.gdoc=np.asarray(docs,int)
    b.family=np.asarray(fg,int)
    b.value=np.asarray(values,float)
    b.nf=len(fams)
    b.mult=np.bincount(b.g,minlength=b.ng)
    # Each row lists strictly higher, conservatively comparable candidates.
    by={}
    for j,key in enumerate(fg):
        by.setdefault(key,[]).append(j)
    high,low=[],[]
    for ids in by.values():
        for i in ids:
            for j in ids:
                if values[i]>0 and values[i]<values[j]<=10*values[i]:
                    high.append(j)
                    low.append(i)
    b.high,b.low=np.asarray(high,int),np.asarray(low,int)
    return b


def censored(b,y):
    """Only the maximum and its known superiors are supervised on positive chats."""
    target=b.gold[b.lit].astype(bool)
    match=sums(b.g[b.ix],target,b.ng)>0
    one=sums(b.gdoc,match,b.n)==1
    positive=match & one[b.gdoc]
    above=sums(b.high,positive[b.low],b.ng)>0
    observed=(y[b.rows][b.gdoc]==NONE)|positive|above
    weight=observed/np.maximum(1,sums(b.gdoc,observed,b.n)[b.gdoc])
    b.eligible=positive.astype(float)
    b.censor_weight=weight*b.weight[b.gdoc]
    b.info=(int(positive.sum()),int(above.sum()),int(positive[b.high].sum()))
    # Never send a false negative to a lower valid bid via the maximum loss.
    assert not np.any(observed[b.low] & positive[b.high])


def design(d,train,test,roles=True):
    def dense(b):
        if not roles:
            return np.ascontiguousarray(np.column_stack([
                .44*np.arcsinh(d.dense[b.a]),np.ones(len(b.a),F)*1.4]),dtype=F)
        return np.ascontiguousarray(np.column_stack([
            .44*np.arcsinh(d.dense[b.a]),.85*d.extra[b.a],
            .5*d.priors[b.a].reshape(len(b.a),-1),np.ones(len(b.a),F)*1.4]),dtype=F)
    train.x,test.x=dense(train),dense(test)
    a,c=[],[]
    features=[(d.words,4.3),(d.chars,5.)]
    if roles:
        features.append((d.side,3.2))
    for x,scale in features:
        idf=T.frequency(x,train.a,6)
        keep=np.flatnonzero(idf)
        for b,items in [(train,a),(test,c)]:
            items.append(T.tf(x[b.a][:,keep],idf[keep])*F(scale))
    train.lex=sp.hstack(a,format='csr')
    test.lex=sp.hstack(c,format='csr')


def event_logits(b,w):
    n=b.x.shape[1]
    return (b.x@w[:n].astype(F)+b.lex@w[n:].astype(F)).astype(float)


def event_grad(b,grad):
    v=grad.astype(F)
    return np.r_[b.x.T@v,b.lex.T@v].astype(float)


def components(b,z,form,outside):
    # One score per real event. Repetitions pool by log-mean-exp.
    ez=np.exp(z)
    denom=sums(b.g,ez,b.ng)
    alpha=ez/denom[b.g]
    mass=denom/b.mult
    share=normalized(b.ix,b.boundary@form,len(b.a))
    miss=np.exp(b.out@outside-4.)
    norm=1.+miss+sums(b.gdoc,mass,b.n)
    return alpha,mass,share,miss,norm


def objective(b,w,mix):
    nf=b.boundary.shape[1]
    theta,form,outside=np.split(w,[-nf-3,-3])
    z=event_logits(b,theta)
    alpha,mass,share,miss,norm=components(b,z,form,outside)
    gs=b.g[b.ix]
    correct=(share*alpha[b.ix]*mass[gs])*b.gold[b.lit]
    hit=sums(b.h[b.ix],correct,b.n)
    inv=np.where(hit>0,1./np.maximum(hit,1.e-100),0.)
    weight=b.weight.astype(float)*(1.-mix)
    loss=weight@(np.log(norm)-np.log(np.where(hit>0,hit,1.))-b.miss*np.log(miss))
    resp=weight[b.h[b.ix]]*correct*inv[b.h[b.ix]]
    event_resp=sums(b.ix,resp,len(b.a))
    dz=weight[b.h]*alpha*mass[b.g]/norm[b.h]-event_resp
    if mix:
        # Conditional hazard of the first eligible value in descending order.
        # Lower and incomparable bids are right-censored in this auxiliary loss.
        u=np.log(mass)
        sw=mix*b.censor_weight
        loss+=sw@(np.logaddexp(0.,u)-b.eligible*u)
        dz+=alpha*(sw*(expit(u)-b.eligible))[b.g]
    df=b.boundary.T@(share*event_resp[b.ix]-resp)
    do=b.out.T@(weight*(miss/norm-b.miss))
    penalty=np.r_[np.full(len(theta),PENALTY),np.full(nf,1.5),np.full(3,3.)]
    return loss+.5*((w*penalty)@w),np.r_[event_grad(b,dz),df,do]+penalty*w


def solve(fun,start,steps):
    fit=minimize(fun,start,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=steps,maxcor=6,ftol=1.e-8))
    if not np.isfinite(fit.fun) or (not fit.success and fit.status!=1):
        raise RuntimeError(fit.message)
    return fit.x


def infer(b,w,mix):
    theta,form,outside=np.split(w,[-b.boundary.shape[1]-3,-3])
    z=event_logits(b,theta)
    alpha,mass,share,miss,norm=components(b,z,form,outside)
    if mix:
        # Integrate uncertainty over all higher eligible competitors.
        survival=np.exp(-sums(b.low,np.log1p(mass[b.high]),b.ng))
        adjusted=mass/(1.+mass)*survival
        den=sums(b.family,adjusted,b.nf)[b.family]
        family=sums(b.family,mass,b.nf)[b.family]
        mass=(1.-mix)*mass+mix*family*adjusted/den
    p=mass[b.g]*alpha/norm[b.h]
    literal=sums(b.lit,p[b.ix]*share,len(b.ids))
    assert np.allclose(sums(b.doc,literal,b.n)+(1.+miss)/norm,1.)
    return literal,p,share,mass[b.g]/norm[b.h]


# U3. A separate conditional model of price boundaries, trained only at matched anchors.
def spelling(d,tr,va):
    def matrix(b):
        q=b.boundary
        flags=np.column_stack([q,q*d.serv[b.rows[b.h[b.ix]],None]*.55,
                     q*q[:,6:7]*.45,q*q[:,13:14]*.45])
        return sp.hstack([sp.csr_matrix(flags),d.shapes[b.s]*1.6],format='csr',dtype=float)
    match=tr.gold[tr.lit].astype(bool)
    count=np.bincount(tr.ix)
    active=(sums(tr.ix,match,len(tr.a))>0)&(count>1)
    use=active[tr.ix]
    anchor=tr.ix[use]
    n=len(tr.a)
    y=match[use]
    x=matrix(tr)[use]
    weight=1./np.maximum(1,sums(tr.h,active,tr.n)[tr.h])
    def cost(w):
        p=normalized(anchor,x@w,n)
        total=sums(anchor,p*y,n)
        obj=-weight[active]@np.log(total[active])
        grad=p*(1-y/total[anchor])*weight[anchor]
        return obj+.75*(w@w),x.T@grad+1.5*w
    w=solve(cost,np.zeros(x.shape[1]),65)
    return normalized(va.ix,matrix(va)@w,len(va.a))


def fit_job(d,chats,y,train,held,strict=True,roles=True):
    Q.validate_split(chats,train,held,strict)
    labels=O.masked(y,train)
    assert np.array_equal(np.flatnonzero(labels!=None),train)
    tr=layout(d,T.Sample(d,train,labels))
    va=layout(d,T.Sample(d,held))
    censored(tr,labels)
    design(d,tr,va,roles)
    start=np.zeros(tr.x.shape[1]+tr.lex.shape[1]+tr.boundary.shape[1]+3)
    w=solve(lambda v:objective(tr,v,0.),start,STEPS)
    u1=infer(va,w,0.)[0]
    if not roles:
        return dict(train=train,rows=held,ids=va.ids,u0=u1,info=np.array(tr.info))
    w2=solve(lambda v:objective(tr,v,MIX),w,STEPS)
    u2,events,share,group=infer(va,w2,MIX)
    shape=spelling(d,tr,va)
    u3=sums(va.lit,events[va.ix]*shape,len(va.ids))
    assert np.allclose(sums(va.doc,u3,va.n),sums(va.doc,u2,va.n))
    return dict(train=train,rows=held,ids=va.ids,u1=u1,u2=u2,u3=u3,
                info=np.array(tr.info),forms=shape,events=events,groups=group)


def train_jobs(data,path,dest,isolation=True,roles=True):
    d,chats,y,parts,idx=data
    if not hasattr(d,'extra'):
        extra_inputs(d,chats)
    for name in NAMES:
        for omit,tr,held in T.job_list(parts[name],idx,name):
            file=dest/T.filename(name,omit)
            stamp=json.dumps(dict(version=VERSION,source=Q.data_key(path),mix=MIX,
                              steps=STEPS,penalty=PENALTY),sort_keys=True)
            if file.exists():
                z=T.unpack(file)
                if (str(z.stamp)==stamp and np.array_equal(z.train,tr) and
                    np.array_equal(z.rows,held) and (not isolation or bool(z.audit))):
                    continue
            start=time.monotonic()
            z=fit_job(d,chats,y,tr,held,bool(omit),roles)
            audit=False
            if isolation and len(omit)==1:
                fake=y.copy()
                fake[held]='HELD_SENTINEL'
                other=fit_job(d,chats,fake,tr,held,roles=roles)
                for key in z:
                    np.testing.assert_array_equal(z[key],other[key])
                audit=True
            T.pack(file,**z,stamp=stamp,audit=audit or len(omit)!=1)
            print(file.name,'seconds',round(time.monotonic()-start,2),'maxima/above/lower',
                  *z['info'],'isolation',audit,flush=True)


# U4. Train on double-excluded raw scores, never on a table of full OOF decisions.
# U4 was the primary experiment. Select the pre-existing guarded all-vertical
# branch for export after comparing CV. Do not present this selection as a new holdout.
PRIMARY='U4'
MAIN='U_safe_all'
SINGLE=('U0','U1','U2','U3')
METHODS=('Stable','T','Stable_T',*SINGLE,'R_cal','U4_noT','U4',
         'U_safe','U_all','U_safe_all')
COMPARISONS=(('U0','U1'),('U1','U2'),('U2','U3'),('U3','U4_noT'),('U4_noT','U4'),('U4','U_safe'),
             ('R_cal','U4_noT'),('U_all','U_safe_all'))
GAP=.035
SWAP=.08


def raw_block(d,r,z,u):
    """Every score is keyed by global literal index, never by a chat ID alone."""
    rows,ids=r['rows'],r['ids']
    assert np.array_equal(ids,u.ids) and np.array_equal(rows,u.rows)
    assert np.array_equal(ids,d.lit[r['span']])
    assert np.array_equal(ids,np.flatnonzero(np.isin(d.owner,rows)))
    assert np.allclose(sums(d.owner[ids],r['full'],len(d.category))[rows]+
                       r['full_none']+r['full_missing'],1.)
    loc=np.full(len(d.category),-1,int)
    loc[rows]=np.arange(len(rows))
    h=loc[d.owner[ids]]
    assert np.all(h>=0)
    fixed=r['fixed'][:,:2]
    for v in fixed.T:
        assert np.array_equal(rows[v>=0],d.owner[v[v>=0]])
    # Average the predeclared epochs of the T heads. Only service scores exist.
    tp=np.zeros((len(ids),2))
    subset=rows[d.serv[rows]]
    tb,prob=T.select(d,z,subset)
    ix=np.searchsorted(ids,tb.ids)
    assert np.array_equal(ids[ix],tb.ids)
    tp[ix]=prob[:,:len(tb.ids)].mean(axis=0)[:,[0,3]]
    a=T.Sample(d,rows)
    assert np.array_equal(ids,a.ids)
    roles=peak(a.lit,u.groups[a.ix],len(ids))
    form=peak(a.lit,u.forms,len(ids))
    assert np.isfinite(roles).all()
    return dict(ids=ids,doc=d.owner[ids],p=r['full'],q=r['q'],zero=r['zero'],
                none=r['full_none'][h],miss=r['full_missing'][h],t0=tp[:,0],t=tp[:,1],
                anchor=fixed[h,0],guard=fixed[h,1],u1=u.u1,u2=u.u2,u3=u.u3,
                role=roles,form=form,span=r['span'])


def nested_blocks(data,path,name,folder,ranks):
    d,chats,_,parts,idx=data
    stamp=json.dumps(T.identity(path),sort_keys=True)
    tables,ts={},{}
    with zipfile.ZipFile(ranks) as src:
        if json.loads(src.read('manifest.json'))!=dict(version=1,raw=Q.data_key(path)):
            raise ValueError('Nested R archive mismatch')
        for omit,train,rows in T.job_list(parts[name],idx,name):
            Q.validate_split(chats,train,rows,bool(omit))
            z=T.load_block(d,folder/'cache'/'folds',name,omit,train,rows,stamp)
            ts[omit]=z
            r=S.read_arrays(src,Q.member(name,omit))
            u=T.unpack(folder/'folds'/T.filename(name,omit))
            ctrl=T.unpack(folder/'control'/T.filename(name,omit))
            assert str(ctrl.stamp)==str(u.stamp)
            for key in ('train','rows','ids'):
                assert np.array_equal(getattr(ctrl,key),getattr(u,key))
            assert json.loads(str(u.stamp))==dict(version=VERSION,source=Q.data_key(path),
                           mix=MIX,steps=STEPS,penalty=PENALTY)
            assert np.array_equal(u.train,train) and np.array_equal(u.rows,rows)
            tables[omit]=raw_block(d,r,z,u)
            tables[omit]['u0']=ctrl.u0
    return tables,ts


def inside(d,folds,tables,omit):
    chunks=[]
    for child,rows in R.child_indices(folds,omit):
        assert set(child)>set(omit)
        fit=R.training_rows(folds,child)
        assert not np.intersect1d(fit,np.r_[rows,tables[omit]['doc']]).size
        block=tables[child]
        chunks.append(R.subset(block,np.isin(block['doc'],rows)))
    tr=R.concat(chunks)
    allowed=R.training_rows(folds,omit)
    expected=np.flatnonzero(np.isin(d.owner,allowed))
    assert np.array_equal(np.sort(tr['ids']),expected)
    assert not np.intersect1d(tr['doc'],tables[omit]['doc']).size
    return SimpleNamespace(**tr),SimpleNamespace(**tables[omit])


def rivals(doc,p,n):
    best=peak(doc,p,n)
    lead=p==best[doc]
    rival=peak(doc,np.where(lead,-np.inf,p),n)
    rival[~np.isfinite(rival)]=0.
    total=sums(doc,p,n)
    return np.column_stack([p,np.where(lead,rival[doc],best[doc]),total[doc],lead])


def stack_features(d,b,key):
    cat=np.eye(4)[d.category[b.doc]]
    serv=cat[:,3]
    n=len(d.category)
    r=rivals(b.doc,b.p,n)
    base=B.safe(b.p)
    if key in SINGLE:
        p=getattr(b,key.lower())
        z=B.safe(p)
        return z,np.column_stack([np.ones(len(p)),cat,z*.3,z[:,None]*cat*.2])
    pold=np.column_stack([b.anchor==b.ids,b.guard==b.ids,b.anchor<0,b.guard<0])
    common=np.column_stack([np.ones(len(base)),cat,r,pold,b.none,b.miss,b.q,b.zero,
                 .23*base,.22*B.safe(b.q),.22*B.safe(b.zero),.2*B.safe(b.none),
                 .23*cat*base[:,None],cat*pold[:,0:1],r[:,1]-b.p,
                 np.log1p(d.support[b.doc]),np.log1p(d.mult[b.ids])])
    cols=[common]
    if key in ('U4_noT','U4'):
        a=rivals(b.doc,b.u3,n)
        cues=np.column_stack([a,b.u1,b.u2,b.role,b.form,.32*B.safe(b.u3),
             .16*B.safe(b.u1),.16*B.safe(b.u2),.24*B.safe(b.role),
             a[:,3]*r[:,3],b.u3-b.p,b.u2-b.u1,b.u3-b.u2,
             b.form*b.u3,b.role-b.u3])
        ctx=d.extra[d.sa[b.span],:37]
        cols.extend([cues,cues*serv[:,None]*.57,ctx*.48,ctx*serv[:,None]*.43])
    if key in ('Stable_T','U4'):
        a=rivals(b.doc,b.t,n)
        cols.extend([a*serv[:,None],serv*b.t0,serv*.28*B.safe(b.t),serv*.18*B.safe(b.t0),
                     serv*a[:,3]*r[:,3],serv*(b.t-b.p)])
    return base,np.ascontiguousarray(np.column_stack(cols),float)


def corrector(d,tr,va,y,key):
    # One supervised target per unique literal. Includes every justified refusal.
    t=y[tr.doc]
    assert None not in t and all(q is None for q in y[va.doc])
    gold=(d.names[tr.ids]==t).astype(float)
    offset,x=stack_features(d,tr,key)
    prior,h=stack_features(d,va,key)
    reg=6. if key in SINGLE else 20.
    def cost(w):
        z=offset+x@w
        return np.logaddexp(0.,z).sum()-gold@z+.5*reg*(w@w),x.T@(expit(z)-gold)+reg*w
    w=solve(cost,np.zeros(x.shape[1]),75)
    return expit(prior+h@w)


def cuts(d,tr,labels,train):
    """Training-only F1/2 reference using nested P, available for every depth."""
    pred=np.full(d.n,NONE,object)
    ok=tr.anchor>=0
    pred[tr.doc[ok]]=d.names[tr.anchor[ok]]
    thresholds=[]
    for j in range(4):
        rows=train[d.category[train]==j]
        a,t=pred[rows],labels[rows]
        thresholds.append(float(np.sum((t==a)&(t!=NONE))/max(1,np.sum(a!=NONE)+np.sum(t!=NONE))))
    return thresholds


def route(base,options,cut,gap=GAP,swap=SWAP):
    """Utility of a price equals its estimated probability of an exact match."""
    if not options or (base!=NONE and base not in options):
        return base
    winner=max(options,key=options.get)
    score=options[winner]
    if base==NONE:
        return winner if score>cut+gap else NONE
    old=options[base]
    if winner!=base and score>max(cut+gap,old+swap):
        return winner
    if old<cut-gap and score<cut:
        return NONE
    return base


def decisions(d,tr,va,y,train):
    labels=O.masked(y,train)
    scores={k:corrector(d,tr,va,labels,k)
            for k in (*SINGLE,'R_cal','Stable_T','U4_noT','U4')}
    assert all(np.isfinite(p).all() for p in scores.values())
    return scores,cuts(d,tr,labels,train)


def audit_inner(d,folds,tables,ts,omit,y,check=False):
    train=R.training_rows(folds,omit)
    tr,va=inside(d,folds,tables,omit)
    labels,slices=T.tuning_inputs(d,ts,folds,omit,y)
    rules=T.tune(d,labels,slices)
    scores,thresholds=decisions(d,tr,va,y,train)
    if check:
        fake=y.copy()
        fake[ts[omit].rows[ts[omit].rows<d.n]]='HELD_SENTINEL'
        if omit:
            fake[folds[omit[0]]]='HELD_SENTINEL'
        test,again=decisions(d,tr,va,fake,train)
        assert again==thresholds
        for k in scores:
            np.testing.assert_array_equal(test[k],scores[k])
        shadow,blocks=T.tuning_inputs(d,ts,folds,omit,fake)
        assert rules==T.tune(d,shadow,blocks)
    return va,rules,scores,thresholds


def select_row(base,t,group,cut,is_service):
    """No access to the target, chat ID or fold. T-only routing cannot add other answers."""
    out={'Stable':base,'T':t if is_service else base}
    opts=group.get('Stable_T',{})
    duo={s:opts[s] for s in (base,t) if s in opts}
    take=route(base,duo,cut)
    if take not in (base,t):
        take=base
    out['Stable_T']=take if is_service else base
    for m in SINGLE:
        values=group.get(m,{})
        pick=max(values,key=values.get) if values else NONE
        out[m]=pick if is_service and values and values[pick]>=cut else (NONE if is_service else base)
    for m in ('R_cal','U4_noT','U4'):
        values=group.get(m,{})
        out[m]=route(base,values,cut) if is_service else base
    full=route(base,group.get('U4',{}),cut)
    no_t=route(base,group.get('U4_noT',{}),cut)
    independent=route(base,group.get('U3',{}),cut)
    safe=full if full==no_t==independent else base
    out.update(U_safe=safe if is_service else base,U_all=full,U_safe_all=safe)
    assert tuple(out)==METHODS
    return out


def organize(data,tables,ts,name,omit,reference,check,details):
    d,chats,y,parts,idx=data
    folds=parts[name]
    va,rules,scores,thresholds=audit_inner(d,folds,tables,ts,omit,y,check)
    fold=omit[0]+1 if omit else 0
    held=folds[omit[0]] if omit else np.r_[idx['test'],idx['val']]
    tb,_,answers,_,_=T.calibrated(d,ts[omit],held[d.serv[held]],rules)
    ta={i:(d.names[j] if j>=0 else NONE) for i,j in zip(tb.rows,answers['T'],strict=True)}
    log=dict(fold=fold,n_train=len(R.training_rows(folds,omit)),n_held=len(held),
             nested_models=len(folds)-len(omit),isolation=int(check),
             t_epoch=rules[-1]['epoch'],t_temp=rules[-1]['temperature'],t_cut=rules[-1]['cut'],
             **{'cut_'+v:t for v,t in zip(CATS,thresholds)})
    assert np.array_equal(va.ids,np.flatnonzero(np.isin(d.owner,held)))
    starts=np.searchsorted(va.doc,held)
    ends=np.searchsorted(va.doc,held,side='right')
    rows={}
    for i,l,r in zip(held,starts,ends,strict=True):
        c=chats[i]
        assert i in reference and reference[i][1]==fold
        base=reference[i][0]
        t=ta.get(i,base)
        strings=d.names[va.ids[l:r]].tolist()
        group={m:dict(zip(strings,p[l:r],strict=True)) for m,p in scores.items()}
        cut=thresholds[d.category[i]]
        out=select_row(base,t,group,cut,d.serv[i])
        assert all(s==NONE or s in strings for s in out.values())
        top=sorted(strings,key=group['U4'].get,reverse=True)
        first=top[0] if top else NONE
        row=dict(chat_id=c.uid,vertical=c.v,fold=fold,**out,
                 action=R.action(base,out[MAIN]),action_all=R.action(base,out['U_all']),
                 buyer_turns=d.support[i],n_candidates=r-l,cut=cut,
                 top=first,runner=top[1] if len(top)>1 else NONE,
                 prob_before=group['U4'].get(base,''),prob_top=group['U4'].get(first,''),
                 prob_after=group['U4'].get(out[MAIN],''),prob_all=group['U4'].get(out['U_all'],''))
        rows[i]=row
        if details is not None:
            for rank,s in enumerate(top,1):
                j=l+strings.index(s)
                turn,left,right=d.spans[va.span[j],2:]
                assert not c.turns[turn][0] and c.turns[turn][1][left:right]==s
                details.append(dict(chat_id=c.uid,vertical=c.v,fold=fold,rank=rank,literal=s,
                    turn=turn,begin=left,end=right,r_prior=va.p[j],t_prior=va.t[j] if d.serv[i] else '',
                    event_mass=va.role[j],form=va.form[j],**{m:v[s] for m,v in group.items()}))
    return rows,log


# U5. Scoring is a separate pass, after every model has produced its predictions.
def references(chats,parts,idx,archive,split):
    if split in parts:
        used=R.training_rows(parts[split],())
        folds={i:k for k,g in enumerate(parts[split],1) for i in g}
    else:
        used=idx[split]
        folds={i:0 for i in used}
    source=V.table(archive,'predictions_'+split,('chat_id','vertical','fold','Stable'))
    keyed={r['chat_id']:r for r in source}
    assert len(keyed)==len(used)==len(source)
    out={}
    for i in used:
        r=keyed[chats[i].uid]
        assert chats[i].v==r['vertical'] and folds[i]==int(r['fold'])
        out[i]=(r['Stable'],folds[i])
    return out


def annotate(rows,candidates,truth):
    ranking={(v['chat_id'],v['literal']):v['rank'] for v in candidates}
    for r,t in zip(rows,truth,strict=True):
        assert t and 'target' not in r
        r['target']=t
        r['target_rank_U4']=ranking.get((r['chat_id'],t),'')
        for method in METHODS:
            r['error_'+method]=Q.classify(t,r[method])


def summaries(folder,name,rows,ordered,candidates,truth,policies):
    files=[]
    def save(key,items,example=None):
        dest=key+'_'+name
        R.write_rows(folder,dest,items,example)
        files.append(dest+'.csv')
    if truth is not None:
        annotate(rows,candidates,truth)
        scores=L.performance(rows,METHODS)
        ref={v['vertical']:v['F1'] for v in scores if v['model']=='Stable'}
        for s in scores:
            s['delta']=s['F1']-ref[s['vertical']]
        save('summary',scores)
        print(name,[(v['model'],round(v['F1'],6)) for v in scores if v['vertical']=='Macro'],flush=True)
        intervals=[]
        for a,b in [*(('Stable',m) for m in METHODS[1:]),*COMPARISONS]:
            pairs=[dict(chat_id=r['chat_id'],target=r['target'],L=r[a],M=r[b]) for r in rows]
            for x in M.paired(pairs,ordered):
                v=x['vertical']
                diff=sum(s['F1']*(1 if s['model']==b else -1)
                         for s in scores if s['vertical']==v and s['model'] in (a,b))
                intervals.append(dict(baseline=a,model=b,delta=diff,**x))
        save('intervals',intervals)
        if name in NAMES:
            save('folds',[dict(fold=k,**score) for k in range(1,6)
                   for score in L.performance([r for r in rows if r['fold']==k],METHODS)])
        save('errors',[r for r in rows if r['error_'+MAIN]!='ok'],rows[0])
        counts=Counter((m,r['vertical'],R.action(r['Stable'],r[m]),r['error_Stable'],r['error_'+m])
                       for r in rows for m in METHODS[1:])
        save('transitions',[dict(model=m,vertical=v,action=act,before=x,after=y,n=n)
                            for (m,v,act,x,y),n in sorted(counts.items())])
    else:
        assert name=='test'
        L.write_answer([dict(chat_id=r['chat_id'],Ensemble=r[MAIN]) for r in rows],ordered,folder)
        files.append('answer.csv')
    save('policy',policies)
    save('predictions',rows)
    save('services',[r for r in rows if r['vertical']=='Services'])
    save('candidates',candidates)
    save('changes',[r for r in rows if r['Stable']!=r[MAIN]],rows[0])
    return files


def evaluate(data,path,folder,ranks,stable,isolation=True):
    d,chats,y,parts,idx=data
    stored={}
    for name in NAMES:
        tables,ts=nested_blocks(data,path,name,folder,ranks)
        baseline=references(chats,parts,idx,stable,name)
        result,details,policies={},[],[]
        for k in range(5):
            a,log=organize(data,tables,ts,name,(k,),baseline,isolation,details)
            assert not set(a).intersection(result)
            result.update(a)
            policies.append(log)
            print(name,k+1,'nested check',isolation,flush=True)
        assert set(result)==set(baseline)
        stored[name]=(result,details,policies)
        if name=='strict':
            deploy={k:references(chats,parts,idx,stable,k) for k in ('val','test')}
            docs=[]
            a,log=organize(data,tables,ts,name,(),{**deploy['val'],**deploy['test']},False,docs)
            # IDs can repeat across splits. The underlying row positions do not.
            for split in ('test','val'):
                group={i:a[i] for i in idx[split]}
                stored[split]=(group,[],[log])
            start=0
            for i in np.r_[idx['test'],idx['val']]:
                n=a[i]['n_candidates']
                split='test' if i in deploy['test'] else 'val'
                stored[split][1].extend(docs[start:start+n])
                start+=n
            assert start==len(docs)
        del tables,ts
    files=[]
    for name in (*NAMES,'test','val'):
        result,candidates,policies=stored.pop(name)
        order=R.training_rows(parts[name],()) if name in parts else idx[name]
        rows=[result[i] for i in order]
        docs=[chats[i] for i in order]
        assert len({c.uid for c in docs})==len(docs)
        if name=='val':
            gold={r['chat_id']:r['target'] for r in L.read_rows(path,name)}
            truth=[gold[c.uid] for c in docs]
        else:
            truth=y[order] if name in parts else None
        files.extend(summaries(folder,name,rows,docs,candidates,truth,policies))
    dest=folder/'avito_18_results.zip'
    with zipfile.ZipFile(dest.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for fn in files:
            z.write(folder/fn,fn)
        z.writestr('protocol.json',json.dumps(dict(version=VERSION,methods=METHODS,
                     seeds=Q.SEEDS,primary=PRIMARY,export=MAIN,mix=MIX,penalty=PENALTY,steps=STEPS,
                     restore_gap=GAP,swap_gap=SWAP,isolation=isolation,source=Q.data_key(path))))
    return S.seal(dest)


def verify(archive,ref=None,old_t=None):
    reports={}
    for split in (*NAMES,'val','test'):
        cols=('chat_id','vertical','fold',*METHODS)
        if split!='test':
            cols+=('target',)
        rows=V.table(archive,'predictions_'+split,cols)
        assert len({r['chat_id'] for r in rows})==len(rows)==dict(
            strict=19823,repeat=19823,test=3349,val=3621)[split]
        for source,key in [(ref,'Stable'),(old_t,'T')]:
            if source is not None:
                fields=('chat_id','vertical','fold',key)
                orig=V.table(source,'predictions_'+split,fields)
                compare={r['chat_id']:r for r in orig}
                assert len(compare)==len(rows)
                for r in rows:
                    if key=='Stable' or r['vertical']=='Services':
                        assert all(compare[r['chat_id']][k]==r[k] for k in fields)
        if split=='test':
            answer=V.table(archive,'answer')
            assert list(answer[0])==['chat_id','target_price']
            assert answer==[dict(chat_id=r['chat_id'],target_price=r[MAIN]) for r in rows]
            assert all(r['target_price'].strip()==r['target_price'] and r['target_price'] for r in answer)
            continue
        results=L.performance(rows,METHODS)
        saved=V.table(archive,'summary_'+split)
        for x,check in zip(results,saved,strict=True):
            assert all(str(value)==check[key] for key,value in x.items())
        reports[split]={(r['model'],r['vertical']):r['F1'] for r in results}
    for m in METHODS:
        values=[reports[s][m,v] for s in (*NAMES,'val') for v in ('Services','Macro')]
        print(f'{m:12}',*(f'{q:.5f}' for q in values))
    return reports


def run(path,folder='outputs/experiment_18',ranks=None,t_cache=None,stable=None,isolation=True):
    path,folder=Path(path),Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    if all(x is None for x in (ranks,t_cache,stable)):
        old=folder/'previous'
        stable=B.run(path,old)
        ranks=old/'ranks'/'r_nested.zip'
        cache=T.prepare(path,folder/'cache')
        data=T.dataset(path,folder,cache)
        T.fit_all(data,path,folder/'cache'/'folds')
    elif all(x is not None for x in (ranks,t_cache,stable)):
        cache=T.replay_cache(path,folder/'cache',t_cache,True)
        data=T.dataset(path,folder,cache)
    else:
        raise ValueError('Supply all three input archives or none')
    with threadpool_limits(limits=1):
        train_jobs(data,path,folder/'folds',isolation)
        train_jobs(data,path,folder/'control',isolation,roles=False)
        results=evaluate(data,path,folder,ranks,stable,isolation)
    verify(results,stable)
    return results
