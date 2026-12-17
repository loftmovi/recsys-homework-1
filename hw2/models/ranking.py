import numpy as np
import pandas as pd
from .candidates import classifier, pair_observations


FEATURES = ['max_relevance','max_attractiveness','mean_relevance','mean_attractiveness',
            'support','log_popularity','positive_history']


def ordered(ids, scores, k):
    return np.lexsort((ids,-scores))[:k]


def aggregate(known, index, pop, limit=100):
    anchors = [a for a,y in known.items() if y==1]
    parts = [index.rows[a] for a in anchors if len(index.rows[a])]
    if not parts:
        return np.array([],dtype=np.int32), np.empty((0,len(FEATURES)),dtype=np.float32)
    rows = np.concatenate(parts); ids = index.candidate[rows]
    n = index.n_items
    count = np.bincount(ids,minlength=n)
    rs, ats = index.relevance[rows], index.attr[rows]
    sum_r, sum_a = np.bincount(ids,weights=rs,minlength=n), np.bincount(ids,weights=ats,minlength=n)
    max_r, max_a = np.zeros(n,np.float32), np.zeros(n,np.float32)
    np.maximum.at(max_r,ids,rs); np.maximum.at(max_a,ids,ats)
    count[list(known)] = 0
    candidates = np.flatnonzero(count).astype(np.int32)
    candidates = candidates[ordered(candidates,max_r[candidates],limit)]
    c = candidates
    feat = np.column_stack([max_r[c],max_a[c],sum_r[c]/count[c],sum_a[c]/count[c],
                            count[c],pop[c],np.full(len(c),len(anchors))]).astype(np.float32)
    return c,feat


def fit_ranker(users, index, pop, M=100, seed=42):
    X,y = [],[]
    for u in users:
        ids,feat = aggregate(u['hist'],index,pop,M)
        mask=np.array([i in u['learn'] for i in ids],dtype=bool)
        if mask.any():
            X.append(feat[mask]); y.extend(u['learn'][i] for i in ids[mask])
    X=np.concatenate(X); y=np.asarray(y,dtype=np.int8)
    assert len(np.unique(y))==2, 'Недостаточно известных оценок для user-level ranker'
    m=classifier(seed); m.fit(X,y)
    return m,len(y),float(y.mean())


def dcg(labels,k=10):
    a=np.asarray(labels,dtype=float)[:k]
    return float(np.sum(a/np.log2(np.arange(2,len(a)+2))))


def measures(recs,targets,k=10):
    if not targets: raise ValueError('Нет допустимых целевых объектов')
    labels=[int(i in targets) for i in recs[:k]]
    return sum(labels)/len(targets), dcg(labels,k)/dcg(np.ones(min(k,len(targets))),k)


def eligible_pool(original,indexed,split='test'):
    """Одна аудитория всех методов; явно учитываются цели за пределами каталога."""
    known_key='train' if split=='test' else 'hist'
    included=[]
    stats={'users_total':len(original),'positive_targets_total':0,'outside_catalog':0,
           'already_known':0,'targets_without_positive_anchor':0,'users_without_anchor':0,
           'users_without_eligible_targets':0,'users_evaluated':0,'targets_evaluated':0}
    for raw,u in zip(original,indexed):
        original_pos={k for k,v in raw[split].items() if v==1}
        cat_pos={i for i,v in u[split].items() if v==1}
        known=u[known_key]
        targets=cat_pos-known.keys()
        stats['positive_targets_total']+=len(original_pos)
        stats['outside_catalog']+=len(original_pos)-len(cat_pos)
        stats['already_known']+=len(cat_pos)-len(targets)
        if not any(v==1 for v in known.values()):
            stats['users_without_anchor']+=1
            stats['targets_without_positive_anchor']+=len(targets)
        elif not targets:
            stats['users_without_eligible_targets']+=1
        else:
            stats['users_evaluated']+=1; stats['targets_evaluated']+=len(targets)
            included.append((u,targets))
    assert stats['positive_targets_total']==stats['outside_catalog']+stats['already_known']+stats['targets_without_positive_anchor']+stats['targets_evaluated']
    return included,stats


def evaluate_filter(pool,raw,filtered,pop,M=100):
    results=[]
    for label,index in [('До фильтра',raw),('После фильтра',filtered)]:
        lens=[]; hit=[]
        for u,targets in pool:
            c,_=aggregate(u['hist'],index,pop,M)
            lens.append(len(c)); hit.append(len(set(c)&targets)/len(targets))
        results.append({'variant':label,'mean i2i length':np.mean([len(r) for r in index.rows]),
                        'mean user list length':np.mean(lens), f'Recall@{M}':np.mean(hit)})
    return pd.DataFrame(results)


def evaluate_attractiveness(users,pairs,index):
    rows,y,groups=pair_observations(users,index,split='val',require_mixed=True)
    assert len(rows), 'Нет смешанных отложенных групп для оценки'
    cut=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
    out=[]
    for metric in ['relevance','attractiveness']:
        scores=pairs[metric].to_numpy()[rows]; values=[]
        for a,b in zip(cut[:-1],cut[1:]):
            yy=y[a:b]; ss=scores[a:b]
            ranking=np.argsort(-ss,kind='stable')
            values.append(dcg(yy[ranking])/dcg(np.sort(yy)[::-1]))
        out.append({'sorting':metric,'NDCG@10':np.mean(values),'groups':len(values),'pairs':len(rows)})
    return pd.DataFrame(out)


def evaluate_test(pool,index,pop,ranker,M=100,K=10):
    labels=['Популярность','Релевантность','Аттрактивность','Градиентный бустинг']
    metrics={k:[] for k in labels}; lengths={k:[] for k in labels}
    popularity=np.lexsort((np.arange(len(pop)),-pop))
    example=None
    for u,targets in pool:
        seen=u['train']; c,feat=aggregate(seen,index,pop,M)
        popular=[j for j in popularity if j not in seen][:K]
        by_rel=c[ordered(c,feat[:,0],K)]
        by_attr=c[ordered(c,feat[:,1],K)]
        by_model=c[ordered(c,ranker.predict_proba(feat)[:,1],K)] if len(c) else c
        recs=[popular,by_rel,by_attr,by_model]
        for name,items in zip(labels,recs):
            metrics[name].append(measures(items,targets,K)); lengths[name].append(len(items))
        if example is None and len(c)>=K and not np.array_equal(by_rel,by_attr):
            example={'uid':u['uid'],'rel':by_rel,'attr':by_attr,'ranker':by_model}
    rows=[]
    for name in labels:
        arr=np.asarray(metrics[name]); rows.append((name,arr[:,0].mean(),arr[:,1].mean(),np.mean(lengths[name]),len(arr)))
    return pd.DataFrame(rows,columns=['variant',f'Recall@{K}',f'NDCG@{K}','mean length','users']),example
