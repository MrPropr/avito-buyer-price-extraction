"""S. Mention-level contrastive choice, nested calibration and F1 decisions."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import avito06 as L
import avito07 as M
import avito09 as O
import avito10 as P
import avito11 as Q
import avito12 as R

FOCUS, NONE = R.FOCUS, R.NONE
SPLITS = ('strict', 'repeat')
PAIR_WEIGHT = .35
PENALTY = 8.
CAL_PENALTY = 6.
DRAWS = 48
RISK = 1.
SEED = 13261


def save_arrays(z, key, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    z.writestr(key, buf.getvalue())


def read_arrays(z, key):
    with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def seal(file):
    tmp = file.with_suffix('.partial')
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(file)
    return file


def make_r_signals(path, cache, dest, repeat=True, data=None):
    """Regenerate R3 with and without the fixed score offset. No held labels saved."""
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    R.check_cache(path, cache, repeat)
    if data is None:
        chats, y, parts, indices = Q.dataset(path)
        d = Q.Pool(chats)
    else:
        d, y, parts, indices = data
    e = R.Evidence(d)
    out = dest / 'r_nested.zip'
    with threadpool_limits(limits=1), zipfile.ZipFile(cache) as base, zipfile.ZipFile(
            out.with_suffix('.partial'), 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        z.writestr('manifest.json', json.dumps(dict(version=1, raw=Q.data_key(path))))
        for name in SPLITS[:2 if repeat else 1]:
            folds = parts[name]
            blocks = R.load_blocks(d, folds, indices, name, base)
            for omit, b in blocks.items():
                if len(omit) > 2:
                    continue
                tr = R.stack(d, folds, blocks, omit)
                Q.validate_split(d.chats, tr['rows'], b['rows'], bool(omit))
                a, h = R.Choice(e, tr), R.Choice(e, b)
                labels = O.masked(y, a.rows)
                fixed = b['policy'] if len(omit) == 2 else R.decisions_from_archive(
                    d, b, cache, indices, name, omit)
                res = dict(rows=h.rows, ids=h.ids, span=h.s, fixed=fixed, q=b['features'][:, 0])
                for key in ('full', 'zero'):
                    if key == 'zero':
                        a.offset = np.zeros_like(a.offset)
                        h.offset = np.zeros_like(h.offset)
                    p, missing, null = R.fit_choice(e, a, h, labels)
                    res[key], res[key+'_missing'], res[key+'_none'] = p, missing, null
                save_arrays(z, Q.member(name, omit), **res)
                print('R3 + control', name, omit or 'deployment', flush=True)
    return seal(out)


# S3. The only supervised fusion step uses double-excluded predictions for training.
def signals(d, parts, indices, name, rz, tz):
    blocks = {}
    for omit, rows in R.jobs(parts, indices, name):
        if len(omit) > 2:
            continue
        key = Q.member(name, omit)
        r, t = read_arrays(rz, key), read_arrays(tz, key)
        if not np.array_equal(rows, r['rows']) or not np.array_equal(rows, t['rows']):
            raise ValueError('Incorrect held rows in '+key)
        ids = np.flatnonzero(np.isin(d.dc, rows))
        assert np.array_equal(ids, r['ids']) and np.array_equal(ids, t['ids'])
        assert np.array_equal(ids, d.literal[t['text_span']])
        assert np.array_equal(ids, d.literal[r['span']])
        assert r['fixed'].shape == (len(rows), 2 if len(omit)==2 else 4)
        for column in r['fixed'].T:
            use = column >= 0
            assert np.array_equal(d.dc[column[use]], rows[use])
        block = {**r, **t, 'features':r['q'][:, None]}
        doc = np.searchsorted(rows, d.dc[ids])
        for col in ('full', 'zero', 'simple', 'paired'):
            p, miss, null = (block[col+s] for s in ('', '_missing', '_none'))
            assert min(p.min(), miss.min(), null.min()) >= 0
            assert np.allclose(np.bincount(doc, weights=p, minlength=len(rows))+miss+null, 1.)
        blocks[omit] = block
    return blocks


def ranked(p, ids, doc, n):
    top = np.full((n, 2), -1, int)
    if len(ids):
        g = M.Segments(doc)
        lead = g.top(p)
        rest = p.copy()
        rest[lead] = -1.
        top[g.ids, 0] = ids[lead]
        top[g.ids[g.count>1], 1] = ids[g.top(rest)[g.count>1]]
    return top


def log_ratio(num, den):
    return np.clip(R.logp(num) - R.logp(den), -9., 9.)


def features(d, b, rows, text):
    """All literals are scored. Only the decision layer restricts the action set."""
    use = np.isin(b['rows'], rows) & (d.v[b['rows']] == FOCUS)
    held = b['rows'][use]
    ix = np.isin(d.dc[b['ids']], held)
    ids = b['ids'][ix]
    doc = np.searchsorted(held, d.dc[ids])
    p, guard = b['fixed'][use, :2].T
    n = len(held)
    def view(key):
        a = b[key][ix]
        null = b[key+'_none'][use]
        top = ranked(a, ids, doc, n)
        best = ids == top[doc, 0]
        alt = top[doc, 1]
        other = np.where(best, alt, top[doc, 0])
        rival = np.zeros(len(ids))
        valid = other >= 0
        rival[valid] = a[np.searchsorted(ids, other[valid])]
        return (top, log_ratio(a, null[doc]), best, a-rival,
                log_ratio(b[key+'_missing'][use], null))
    r, lr, first, dr, mr = view('full')
    t, lt, top, dt, mt = view(text)
    q = ranked(b['q'][ix], ids, doc, n)
    none = p[doc] == -1
    prev = ids == p[doc]
    x = np.column_stack([np.ones(len(ids)), lr, lt, dr, dt, first, top, first & top,
                         ids == q[doc, 0], prev, ids == guard[doc], none,
                         .5*lt*none, .5*lr*none, .5*prev*lt, .5*prev*lr])
    out = np.column_stack([np.ones(n), mr, mt, r[:, 0] < 0])
    return dict(rows=held, ids=ids, x=x, out=out, p=p, rtop=r, stop=t[:, 0],
                qtop=q[:, 0], span=b['text_span'][ix], raw=b[text][ix], r3=b['full'][ix])


class Calibrator:
    def __init__(self, d, tables):
        self.v = v = R.concat(tables)
        self.rows, self.ids = v['rows'], v['ids']
        self.x, self.out = v['x'], v['out']
        assert len(np.unique(self.rows)) == len(self.rows)
        assert len(np.unique(self.ids)) == len(self.ids)
        loc = np.full(len(d.chats), -1, int)
        loc[self.rows] = np.arange(len(self.rows))
        self.doc = loc[d.dc[self.ids]]
        assert (self.doc >= 0).all()
        self.templates = np.array([d.chats[i].template for i in self.rows], object)

    def score(self, w):
        k = self.x.shape[1]
        return probabilities(self.x @ w[:k], self.out @ w[k:], self.doc)

    def loss(self, w, weight, gold, missing):
        k = self.x.shape[1]
        p, q, _, logz = self.score(w)
        pos = weight[self.doc]
        cost = weight @ (logz-missing*(self.out @ w[k:])) - (pos*gold) @ (self.x @ w[:k])
        g = np.r_[self.x.T @ (pos*(p-gold)), self.out.T @ (weight*(q-missing))]
        return cost+.5*CAL_PENALTY*(w@w), g+CAL_PENALTY*w


def calibrate(d, y, train, held, seed, draws=DRAWS):
    assert not np.intersect1d(train.rows, held.rows).size
    labels = R.label_ids(d, O.masked(y, train.rows), train.rows)
    gold = (train.ids == labels[train.doc]).astype(float)
    miss = (labels == -2).astype(float)
    # F is fixed on the inner P predictions, before fitting the calibrator.
    f0 = R.metric(R.counts(labels, train.v['p']))
    groups, inv = np.unique(train.templates, return_inverse=True)
    rng = np.random.default_rng(seed)
    initial = np.zeros(train.x.shape[1]+train.out.shape[1])
    w = solve(train.loss, initial, (np.ones(len(labels)), gold, miss))
    center, absent, null, _ = held.score(w)
    samples = []
    for _ in range(draws):
        count = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        fit = solve(train.loss, w, (count[inv], gold, miss), steps=65)
        samples.append(held.score(fit)[0])
    return f0, np.stack(samples), center, absent, null


def parents(d, folds, blocks, omit, key):
    b = blocks[omit]
    frame = R.framing(d, b, b, b['fixed'], key)
    inside = []
    for child, rows in R.child_indices(folds, omit):
        c = blocks[child]
        assert set(omit) < set(child)
        assert not np.intersect1d(rows, b['rows']).size
        assert not np.intersect1d(R.training_rows(folds, child), np.r_[rows, b['rows']]).size
        v = R.framing(d, c, c, c['fixed'], key)
        inner = R.subset(v, np.isin(c['rows'], rows))
        assert np.array_equal(inner['rows'], rows)
        inner['block'] = np.full(len(rows), next(i for i in child if i not in omit))
        inside.append(inner)
    return inside, frame


# S4. Exact-match utility relative to the deployed R policy.
def decide(cal, base, f0, samples, risk=RISK):
    v, ids, doc = cal.v, cal.ids, cal.doc
    n = len(base)
    current = np.zeros((len(samples), n))
    use = base >= 0
    k = np.searchsorted(ids, base[use])
    assert np.array_equal(ids[k], base[use]) and np.array_equal(doc[k], np.flatnonzero(use))
    current[:, use] = 2*samples[:, k] - f0
    # Same bootstrap draw on both sides keeps the covariance for replacements.
    delta = (2*samples-f0) - current[:, doc]
    allowed = ((v['rtop'][doc] == ids[:, None]).any(1) | (v['stop'][doc] == ids)
               | (v['qtop'][doc] == ids) | (v['p'][doc] == ids) | (base[doc] == ids))
    action_ids = np.r_[ids, np.full(n, -1)]
    row = np.r_[doc, np.arange(n)]
    utility = np.column_stack([delta, -current])
    mean, sd = utility.mean(0), utility.std(0)
    gain = mean-risk*sd
    good = np.r_[allowed, np.ones(n, bool)] & (action_ids != base[row])
    gain[~good] = -np.inf
    best = np.full(n, -np.inf)
    np.maximum.at(best, row, gain)
    first = np.full(n, len(gain), int)
    np.minimum.at(first, row, np.where(gain == best[row], np.arange(len(gain)), len(gain)))
    accept = best > 1.e-10
    decision = np.where(accept, action_ids[first], base)
    valid = np.isfinite(best)
    return dict(chosen=decision, proposed=np.where(valid, action_ids[first], base),
                gain=np.where(valid, best, 0.), mean=np.where(valid, mean[first], 0.),
                sd=np.where(valid, sd[first], 0.), permitted=allowed)


def experiment(d, y, folds, blocks, omit, seed, draws=DRAWS):
    b = blocks[omit]
    tr = R.training_rows(folds, omit)
    Q.validate_split(d.chats, tr, b['rows'], bool(omit))
    labels = O.masked(y, tr)
    fold = omit[0]+1 if omit else 0
    policy, audit = {}, []
    for key in ('full', 'zero'):
        inside, frame = parents(d, folds, blocks, omit, key)
        pred, logs = R.apply_policy(d, labels, inside, frame, fold, key)
        audit.extend(logs)
        if key == 'full':
            policy.update(zip(('Return', 'Filter', 'Switch', 'R'), pred))
        else:
            policy['ZeroOffset'] = pred[-1]
    service = d.v[b['rows']] == FOCUS
    base = policy['R'][service]
    for text, label in [('simple', 'NoPairs'), ('paired', 'S')]:
        children = [features(d, blocks[c], rows, text) for c, rows in R.child_indices(folds, omit)]
        train = Calibrator(d, children)
        test = Calibrator(d, [features(d, b, b['rows'], text)])
        assert np.array_equal(np.sort(train.rows), tr[d.v[tr] == FOCUS])
        assert np.array_equal(test.rows, b['rows'][service])
        if omit:
            assert set(train.templates).isdisjoint(test.templates)
        f0, samples, center, missing, null = calibrate(d, labels, train, test, seed+fold, draws)
        result = decide(test, base, f0, samples)
        policy[label] = policy['R'].copy()
        policy[label][service] = result['chosen']
    old, new = policy['R'], policy['S']
    for action, mask in [('Restore', old < 0), ('Reject', new < 0),
                         ('Replace', (old >= 0) & (new >= 0))]:
        policy['No'+action] = np.where(mask, old, new)
    assert np.array_equal(old[~service], new[~service])
    details = dict(**result, center=center, missing=missing, null=null, boot=samples.mean(0),
                   f0=f0, fold=fold, train=len(train.rows), groups=len(set(train.templates)))
    return policy, test, details, audit


# S5. Freeze all answers before joining targets. No messages in exports.
METHODS = ('P', 'Filter', 'Switch', 'R', 'ZeroOffset', 'NoPairs',
           'NoRestore', 'NoReject', 'NoReplace', 'S')


def records(d, b, policy, test, details):
    result, candidates = [], []
    svc = {row: j for j, row in enumerate(test.rows)}
    offsets = {k: s for k, s in zip(b['ids'], b['span'])}
    offsets.update(zip(test.ids, test.v['span']))
    f = details['fold']
    position = {j: k for k, j in enumerate(test.ids)}
    for k, item in enumerate(test.ids):
        i = d.dc[item]
        t, a, w = d.offsets[offsets[item]]
        side, text = d.chats[i].turns[t]
        assert not side and text[a:w] == d.names[item]
        candidates.append(dict(chat_id=d.chats[i].uid, fold=f, literal=d.names[item],
                               turn=t+1, begin=a, end=w, r_score=test.v['r3'][k],
                               text_score=test.v['raw'][k], calibrated=details['center'][k],
                               boot_mean=details['boot'][k], eligible=int(details['permitted'][k])))
    for h, i in enumerate(b['rows']):
        c = d.chats[i]
        base = b['fixed'][h]
        record = dict(chat_id=c.uid, vertical=c.v, fold=f)
        record.update({key:R.literal(d, k) for key, k in zip(('P','Guard','Q','q_leader'), base)})
        record.update({key:R.literal(d, v[h]) for key, v in policy.items()})
        record['action'] = R.action(record['R'], record['S'])
        record.update(dict.fromkeys(('r_first', 'r_second', 'text_first', 'proposed', 'p_R',
                     'p_S', 'p_none', 'p_missing', 'f_inner', 'mean_gain', 'gain_sd',
                     'adjusted_gain', 'turn', 'begin', 'end'), ''))
        if i in svc:
            j = svc[i]
            first, second = test.v['rtop'][j]
            record.update(r_first=R.literal(d, first), r_second=R.literal(d, second),
                          text_first=R.literal(d, test.v['stop'][j]),
                          proposed=R.literal(d, details['proposed'][j]),
                          p_none=details['null'][j], p_missing=details['missing'][j],
                          f_inner=details['f0'], mean_gain=details['mean'][j],
                          gain_sd=details['sd'][j], adjusted_gain=details['gain'][j])
            for key in ('R', 'S'):
                idx = policy[key][h]
                if idx >= 0:
                    record['p_'+key] = details['boot'][position[idx]]
        chosen = policy['S'][h]
        if chosen >= 0:
            assert d.dc[chosen] == i
            t, a, w = d.offsets[offsets[chosen]]
            assert not c.turns[t][0] and c.turns[t][1][a:w] == record['S']
            record.update(turn=t+1, begin=a, end=w)
        result.append(record)
    return result, candidates


def report(dest, name, rows, candidates, chats, truth):
    assert len(rows) == len(chats) == len({r['chat_id'] for r in rows})
    assert all(r['chat_id'] == c.uid for r, c in zip(rows, chats))
    if name == 'test':
        assert truth is None and all('target' not in r for r in rows)
        L.write_answer([dict(chat_id=r['chat_id'], Ensemble=r['S']) for r in rows], chats, dest)
    else:
        for r, t in zip(rows, truth, strict=True):
            assert t is not None
            r['target'] = t
            for key in ('P','R','Switch','S'):
                r['error_'+key] = Q.classify(t, r[key])
            r['common_miss'] = int(t != NONE and r['q_leader'] == t and
                                   r['P'] == r['Guard'] == r['Q'] == NONE)
        metrics = L.performance(rows, METHODS)
        L.save(dest, 'summary_'+name, metrics)
        if name != 'val':
            byfold = [dict(fold=k, **r) for k in range(1, 6)
                      for r in L.performance([v for v in rows if v['fold']==k], METHODS)]
            L.save(dest, 'folds_'+name, byfold)
        intervals = []
        for key in ('R', 'Switch', 'Filter'):
            pair = [dict(chat_id=r['chat_id'], target=r['target'], L=r[key], M=r['S']) for r in rows]
            intervals.extend(dict(baseline=key, **r) for r in M.paired(pair, chats))
        L.save(dest, 'intervals_'+name, intervals)
        changes = Counter((r['action'], r['error_R'], r['error_S'])
                          for r in rows if r['vertical'] == FOCUS)
        L.save(dest, 'transitions_'+name, [dict(action=a, before=b, after=c, n=n)
                for (a,b,c), n in sorted(changes.items())])
        for label, filtered in [('errors', [r for r in rows if r['error_S'] != 'ok']),
                                ('common', [r for r in rows if r['vertical']==FOCUS and r['common_miss']])]:
            R.write_rows(dest, label+'_'+name, filtered, rows[0])
        for cat in (FOCUS, 'Macro'):
            print(name, cat, {v['model']:round(v['F1'], 6) for v in metrics if v['vertical']==cat}, flush=True)
    L.save(dest, 'predictions_'+name, rows)
    L.save(dest, 'candidates_'+name, candidates)
    L.save(dest, 'services_'+name, [r for r in rows if r['vertical']==FOCUS])
    R.write_rows(dest, 'changes_'+name, [r for r in rows if r['action']!='keep'], rows[0])


def evaluate(data, path, dest, rz, tz, name):
    d, y, parts, indices = data
    folds = parts[name]
    blocks = signals(d, folds, indices, name, rz, tz)
    all_rows, all_cand, order, policy_rows, audit = [], [], [], [], []
    for omit in [(k,) for k in R.BLOCKS] + ([()] if name == 'strict' else []):
        b = blocks[omit]
        policy, test, det, rules = experiment(d, y, folds, blocks, omit, SEED)
        rows, cand = records(d, b, policy, test, det)
        policy_rows.extend(rules)
        audit.append(dict(fold=det['fold'], train_services=det['train'], groups=det['groups'],
                          held_services=len(test.rows), matched_pairs=int(b['n_pairs']),
                          f_inner=det['f0'], draws=DRAWS, risk=RISK))
        print('S3 + S4', name, omit or 'deployment', flush=True)
        if omit:
            all_rows.extend(rows)
            all_cand.extend(cand)
            order.extend(b['rows'])
        else:
            for split in ('test', 'val'):
                ix = indices[split]
                mask = np.isin(b['rows'], ix)
                assert np.array_equal(b['rows'][mask], ix)
                rr = [v for v, keep in zip(rows, mask) if keep]
                cc = [v for v, keep in zip(cand, np.isin(d.dc[test.ids], ix), strict=True) if keep]
                chats = [d.chats[i] for i in ix]
                truth = None
                if split == 'val':
                    gold = {r['chat_id']:r['target'] for r in L.read_rows(path, 'val')}
                    truth = [gold[c.uid] for c in chats]
                report(dest, split, rr, cc, chats, truth)
    assert np.array_equal(np.sort(order), Q.unite(folds, R.BLOCKS))
    report(dest, name, all_rows, all_cand, [d.chats[i] for i in order], y[order])
    L.save(dest, 'audit_'+name, audit)
    L.save(dest, 'policy_'+name, policy_rows)


def package(dest, repeat):
    names = SPLITS[:2 if repeat else 1]
    tables = ['answer']
    for split in (*names, 'val', 'test'):
        keys = ['predictions','services','candidates','changes']
        if split != 'test':
            keys += ['summary','intervals','transitions','errors','common']
        if split in names:
            keys += ['policy','audit','folds']
        tables.extend(k+'_'+split for k in keys)
    result = dest/'avito_13_results.zip'
    with zipfile.ZipFile(result.with_suffix('.partial'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name in tables:
            z.write(dest/(name+'.csv'), name+'.csv')
    return seal(result)


def run(path, dest='outputs/experiment_13', repeat=True, cache=None, nested=None):
    """Use original input and optionally R's numeric cache or two nested score archives."""
    path, dest = Path(path), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if nested is None and cache is None:
            with TemporaryDirectory(dir=dest) as tmp:
                d, y, parts, indices, qs, qa, mapping = R.prepare(path, None, None, tmp, repeat)
                cache = R.make_cache(path, d, parts, indices, qs, qa, Path(tmp), mapping, dest, repeat)
        else:
            chats, y, parts, indices = Q.dataset(path)
            d = Q.Pool(chats)
        data = d, y, parts, indices
        if nested is None:
            nested = (make_r_signals(path, cache, dest, repeat, data),
                      make_text_signals(path, dest, repeat, data))
        signature = dict(version=1, raw=Q.data_key(path))
        with zipfile.ZipFile(nested[0]) as rz, zipfile.ZipFile(nested[1]) as tz:
            if (json.loads(rz.read('manifest.json')) != signature or
                json.loads(tz.read('manifest.json')) != dict(signature, penalty=PENALTY, pair=PAIR_WEIGHT)):
                raise ValueError('Wrong dataset or S2 settings for nested scores')
            for name in SPLITS[:2 if repeat else 1]:
                evaluate(data, path, dest, rz, tz, name)
        return package(dest, repeat)


# S1. All appearances of a literal remain distinct until scoring.
UNIT = re.compile(r'(?<!\w)(?:км|кг|тонн\w*|см|мм|м[²³23]?|гб|gb|мл|шт|вт|метр\w*|час\w*|минут\w*|чел\w*|лет|год\w*|пробег\w*|плотност\w*|размер\w*|диаметр\w*|вес\w*|объем\w*|высот\w*)(?!\w)')
MONEY = re.compile(r'бюджет\w*|рассчитыва\w*|заплат\w*|сколько хотите|цен[ауеы]|стоимост\w*|за сколько|сумм\w*|во сколько оцен\w*|какой край')
DECLINE = re.compile(r'дорог\w*|не (?:устраива\w*|готов\w*|потяну|подход\w*|смогу)|перебор|многовато|лишн\w*|слишком|лучше (?:нов\w*|сам\w*)')
SHIFT = re.compile(r'[\n!?;]|(?<!\d)\.|\.(?!\d)|\b(?:зато|однако|бюджет\w*)\b')
FIELD = re.compile(r'^\s*(\d{1,2})[.):\s-]+([^\n]*)$', re.M)
REVISE = re.compile(r'а (?:если|до|за)|может|хотя бы|максим\w*|крайн\w*|последн\w*|окончательн\w*|могу добавить')
ELSEWHERE = re.compile(r'наш[её]л\w*|нашл\w*|друг\w* (?:мастер|фирм)|предложили|по чеку|просили|у других|раньше|сдал\w*|уже (?:куп|заказ|договор)')
OTHER_GOAL = re.compile(r'зарплат\w*|доход\w*|выручк\w*|зарабат\w*|долг\w*|взнос\w*|расход\w*|процент\w*|сдач[аи]|скидк\w*|комисси\w*')


def mention(th, i, u, w):
    msg = th.msg[i]
    before, after = msg[:u], msg[w:]
    left = L.EVENT_BREAK.split(before[-100:])[-1]
    right = L.EVENT_BREAK.split(after[:95])[0]
    phrase = left + ' @ ' + right
    window = SHIFT.split(before[-135:])[-1]
    earlier, later, price, other = th.links(i)
    last = th.msg[earlier[-1]] if earlier else ''
    reply = ' '.join(th.msg[k] for k in later[:2])[:260]
    money_q = th.msg[price[1]][-150:] if price[1] >= 0 else ''
    field = re.fullmatch(r'\s*(\d{1,2})[.):\s-]+', before.split('\n')[-1])
    matched = ''
    if field:
        for k in reversed(earlier):
            fields = dict(FIELD.findall(th.msg[k]))
            if field[1] in fields:
                matched = fields[field[1]]
                break
    open_price = bool(MONEY.search(last) or R.hit(P.MONEY_Q, last))
    price_field = bool(MONEY.search(matched))
    other_q = bool(UNIT.search(last) or R.hit(Q.Q_SPEC, last))
    follows = bool(re.match(r'\s*(?:%|(?:км|см|мм|кг|мл|гб|шт|час\w*|лет|мин\w*|год\w*)\b)', after))
    inherited = bool(UNIT.search(window) and re.search(r'\d', window)
                     and not MONEY.search(window) and not R.hit(Q.PAYER, left))
    reject = bool(DECLINE.search(phrase))
    budget = bool(MONEY.search(left[-48:]) or R.hit(Q.PAYER, left[-45:]))
    active = bool(R.hit(R.ASK, phrase) or R.hit(R.WILL, phrase) or R.hit(R.BID, L.clean(left)+' @'))
    past = bool(ELSEWHERE.search(phrase))
    change = bool(REVISE.search(left))
    pct = bool(re.search(r'\d\s*%', before[-55:]))
    answer = bool(MONEY.search(reply) or DECLINE.search(reply) or R.hit(Q.PRICE_REPLY, reply))
    terse = len(phrase.strip(' @?!,.-')) < 11
    backwards = bool(R.hit(Q.PAYEE, phrase))
    raw = msg[u:w]
    same = bool(re.search(r'(?<!\d)' + re.escape(raw) + r'(?!\d)', reply))
    flags = [open_price, other_q, bool(matched), price_field, bool(matched and not price_field),
             follows, inherited, reject, budget, active, past, change, pct, answer, terse,
             backwards, same, not earlier, not later, not (money_q or other_q),
             bool(OTHER_GOAL.search(phrase)), bool(UNIT.search(phrase)),
             bool(R.hit(Q.TOTAL, phrase)), bool(R.hit(Q.PAST, phrase)),
             bool(R.hit(R.QUOTE, phrase)), th.sale,
             pct and active and not follows, open_price and terse, open_price and not other_q,
             other_q and not open_price and terse, price_field and not follows, active and same,
             (active or budget) and not (reject or past or inherited or follows),
             past and (active or budget), reject and not change, answer and open_price,
             backwards and th.sale, backwards and open_price, change and not reject,
             price[0], other[0], i/max(1, len(th.msg)-1)]
    words = []
    for prefix, text in [('l',left[-60:]), ('r',right[:60]), ('q',money_q[-85:]),
                         ('f',matched), ('v',last[-75:]), ('a',reply[:100])]:
        words.extend(O.stems(prefix+'_', text))
    return flags, ' '.join(words)


class Mentions:
    """Each feature is local to a chat. Train-only IDF and mining follow in S2."""
    def __init__(self, d, e=None):
        self.d = d
        if e is None:
            e = R.Evidence(d)
        features, words = [], []
        prev = -1
        for j, (i, u, w) in enumerate(d.offsets):
            row = d.sc[j]
            if prev != row:
                th = P.Thread(d.chats[row])
                prev = row
            f, text = mention(th, i, u, w)
            features.append(f)
            words.append(text)
        f = np.asarray(features, np.float32)
        a = d.anchor
        own = (d.v[d.sc] == FOCUS).astype(np.float32)[:, None]
        self.x = sp.csr_matrix(np.column_stack([
            f, .7*own*f, .78*e.local, .80*d.form, .5*d.basic[a], .6*d.context[a, :52],
            .60*d.graph[a, :60], .6*e.roles[a], 1.8*d.cat[d.sc], np.ones(len(a))]))
        self.words = L.hashed(words, 'words')
        self.chars = e.chars
        self.edges = d.surfaces
        self.match = normalize(np.column_stack([
            f[:, :7], f[:, 14:16], d.form[:, [6, 8, 10, 12, 13, 14, 20]],
            d.context[a, 34:34+len(Q.TOPIC)+len(Q.PER)]]))
        self.template = np.array([c.template for c in d.chats], object)
        print('S1 features', self.x.shape, flush=True)


# S2. Marginal likelihood over appearances with one matched negative per positive chat.
class View:
    def __init__(self, d, rows):
        self.rows = rows
        self.n = len(rows)
        self.spans = d.subset(rows)[1]
        self.ids, self.literal, self.count = np.unique(d.literal[self.spans],
                                                      return_inverse=True, return_counts=True)
        self.doc = np.searchsorted(rows, d.dc[self.ids])
        self.chat = self.doc[self.literal]
        self.weight = np.where(d.v[rows] == FOCUS, 1., .55)
        self.out = np.column_stack([np.ones(self.n), d.doc[rows]])
        assert np.array_equal(rows[self.chat], d.sc[self.spans])

    def labels(self, d, y):
        gold = R.label_ids(d, y, self.rows)
        return (self.ids == gold[self.doc]).astype(float), (gold == -2).astype(float)

    def pool(self, z):
        # Stable log-mean-exp; the derivative is the within-literal softmax.
        peak = np.full(len(self.ids), -np.inf)
        np.maximum.at(peak, self.literal, z)
        exp = np.exp(z-peak[self.literal])
        total = np.bincount(self.literal, weights=exp, minlength=len(self.ids))
        return peak + np.log(total/self.count), exp/total[self.literal]


def probabilities(score, outside, doc):
    peak = np.maximum(outside, 0.)
    np.maximum.at(peak, doc, score)
    raw = np.exp(score-peak[doc])
    missing, null = np.exp(outside-peak), np.exp(-peak)
    z = null + missing + np.bincount(doc, weights=raw, minlength=len(peak))
    return raw/z[doc], missing/z, null/z, peak+np.log(z)


def hard_pairs(m, a, y, gold, words):
    """Search only training NONE dialogues, matching topic, unit, question and words."""
    rows = a.rows[a.chat]
    rank = sp.hstack([.78*sp.csr_matrix(m.match[a.spans]), words], format='csr')
    template = m.template[rows]
    found = {}
    for cat in L.CATS:
        mask = m.d.v[rows] == cat
        pos = np.flatnonzero(mask & (gold[a.literal] > 0))
        neg = np.flatnonzero(mask & (y[rows] == NONE))
        if not len(neg):
            continue
        pool = rank[neg].T.tocsr()
        for start in range(0, len(pos), 96):
            sub = pos[start:start+96]
            sim = (rank[sub] @ pool).toarray()
            for u, scores in zip(sub, sim):
                j = np.argmax(scores)
                if template[u] == template[neg[j]]:
                    scores[template[neg] == template[u]] = -1.
                    j = np.argmax(scores)
                if scores[j] <= 0:
                    continue
                g = a.literal[u]
                if g not in found or scores[j] > found[g][0]:
                    found[g] = (scores[j], a.literal[neg[j]])
    good = np.array(list(found), int)
    bad = np.array([v[1] for v in found.values()], int)
    assert np.all(y[a.rows[a.doc[bad]]] == NONE)
    assert np.all(m.template[a.rows[a.doc[good]]] != m.template[a.rows[a.doc[bad]]])
    return good, bad


def mention_loss(w, a, x, gold, missing, pairs, pair_weight):
    cols = x.shape[1]
    s, marginal = a.pool(x @ w[:cols])
    outside = a.out @ w[cols:]
    p, q, _, logz = probabilities(s, outside, a.doc)
    weight = a.weight[a.doc]
    cost = a.weight @ (logz - missing*outside) - (gold*weight) @ s
    grad = weight*(p-gold)
    if pair_weight:
        pos, neg = pairs
        gap = s[neg]-s[pos]
        pw = pair_weight*weight[pos]
        cost += pw @ np.logaddexp(0., gap)
        delta = pw*expit(gap)
        grad[pos] -= delta
        np.add.at(grad, neg, delta)
    g = np.r_[x.T @ (marginal*grad[a.literal]), a.out.T @ (a.weight*(q-missing))]
    return cost + .5*PENALTY*(w@w), g+PENALTY*w


def solve(fun, start, args, steps=95):
    opt = minimize(fun, start, args=args, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=steps, ftol=2e-7, maxcor=8))
    if not opt.success and opt.status != 1:
        raise RuntimeError(opt.message)
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
        raise ValueError('Non-finite choice model')
    return opt.x


def fit_text(m, y, tr, va, strict=True):
    d = m.d
    Q.validate_split(d.chats, tr, va, strict)
    a, b = View(d, tr), View(d, va)
    y = O.masked(y, tr)
    g, outside = a.labels(d, y)
    train, held = [m.x[a.spans]], [m.x[b.spans]]
    for table, scale in ((m.words, 5.2), (m.chars, 5.), (m.edges, 2.8)):
        x, z = L.tfidf(table[a.spans], table[b.spans])
        train.append(x*scale)
        held.append(z*scale)
    pos, neg = hard_pairs(m, a, y, g, train[1]/5.2)
    x = sp.hstack(train, format='csr', dtype=np.float64)
    z = sp.hstack(held, format='csr', dtype=np.float64)
    start = np.zeros(x.shape[1]+a.out.shape[1])
    res = dict(rows=va, ids=b.ids, n_pairs=np.array(len(pos)))
    for key, multiplier in [('simple', 0.), ('paired', PAIR_WEIGHT)]:
        w = solve(mention_loss, start, (a, x, g, outside, (pos, neg), multiplier))
        start = w
        logits, marginal = b.pool(z @ w[:x.shape[1]])
        p, miss, none, _ = probabilities(logits, b.out @ w[x.shape[1]:], b.doc)
        res[key], res[key+'_missing'], res[key+'_none'] = p, miss, none
    best = np.full(len(b.ids), -np.inf)
    np.maximum.at(best, b.literal, marginal)
    spans = np.full(len(b.ids), len(d.sc), int)
    np.minimum.at(spans, b.literal, np.where(marginal == best[b.literal], b.spans, len(d.sc)))
    assert np.array_equal(d.literal[spans], b.ids)
    res['text_span'] = spans
    return res


def make_text_signals(path, dest, repeat=True, data=None):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    if data is None:
        chats, y, parts, indices = Q.dataset(path)
        d = Q.Pool(chats)
    else:
        d, y, parts, indices = data
    m = Mentions(d)
    out = dest / 'text_nested.zip'
    with threadpool_limits(limits=1), zipfile.ZipFile(
            out.with_suffix('.partial'), 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        z.writestr('manifest.json', json.dumps(dict(version=1, raw=Q.data_key(path),
                                                    penalty=PENALTY, pair=PAIR_WEIGHT)))
        for name in SPLITS[:2 if repeat else 1]:
            folds = parts[name]
            for omit, held in R.jobs(folds, indices, name):
                if len(omit) > 2:
                    continue
                r = fit_text(m, y, R.training_rows(folds, omit), held, bool(omit))
                save_arrays(z, Q.member(name, omit), **r)
                print('S2', name, omit or 'deployment', 'pairs', int(r['n_pairs']), flush=True)
    return seal(out)
