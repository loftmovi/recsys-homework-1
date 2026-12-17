import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier


PAIR_FEATURES = ['ppr', 'cf_cos', 'title_cos', 'log_pop_anchor', 'log_pop_candidate']
ATTR_FEATURES = PAIR_FEATURES + ['word_cos', 'semantic_cos', 'relevance']


def top_indices(scores, k):
    k = min(k, len(scores))
    if k == 0:
        return np.array([], dtype=np.int32)
    selected = np.argpartition(-scores, k-1)[:k]
    selected = selected[np.lexsort((selected, -scores[selected]))]
    return selected[scores[selected] > 0]


def interaction_graph(users, n_items, neighbors=40):
    rr, cc = [], []
    for i, u in enumerate(users):
        for j, v in u['hist'].items():
            if v == 1:
                rr.append(i); cc.append(j)
    x = sp.csr_matrix((np.ones(len(rr), np.float32), (rr, cc)), shape=(len(users), n_items))
    co = (x.T @ x).tocsr()
    scale = 1 / np.sqrt(np.maximum(np.asarray(x.sum(axis=0)).ravel(), 1))
    cosine = (sp.diags(scale) @ co @ sp.diags(scale)).tocsr()
    cosine.setdiag(0); cosine.eliminate_zeros()
    rows, cols, values = [], [], []
    for i in range(n_items):
        a, b = cosine.indptr[i:i+2]
        data, ids = cosine.data[a:b], cosine.indices[a:b]
        best = top_indices(data, neighbors)
        rows.extend([i] * len(best)); cols.extend(ids[best]); values.extend(data[best])
    graph = sp.csr_matrix((np.asarray(values, np.float32), (rows, cols)), shape=(n_items,n_items))
    transition = normalize(graph, norm='l1', axis=1).tocsr().astype(np.float32)
    return cosine, transition


def candidate_pairs(users, meta, seed=42, k_graph=60, k_text=60, restart=.25, steps=8):
    """i2i из графа (Personalized PageRank) и контентного поиска по заголовкам."""
    n = len(meta)
    cosine, transition = interaction_graph(users, n)
    # Два независимых текстовых представления: заголовки (признак для модели)
    # и полный текст (псевдоразметка по лексике и LSA-эмбеддингу).
    title = meta['title'].where(meta['title'].str.len() > 0, meta['content'].str[:200]).tolist()
    article = (meta['title'] + ' ' + meta['content']).tolist()
    title_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,4), max_features=30000,
                               min_df=2, dtype=np.float32).fit_transform(title).tocsr()
    word_vec = TfidfVectorizer(max_features=40000, min_df=2, sublinear_tf=True,
                              dtype=np.float32).fit_transform(article).tocsr()
    svd = TruncatedSVD(n_components=min(64, word_vec.shape[1]-1, n-1), random_state=seed)
    semantic = normalize(svd.fit_transform(word_vec)).astype(np.float32)
    aa, bb, pv, cv = [], [], [], []
    for start in range(0, n, 100):
        anchors = np.arange(start, min(start+100,n))
        base = np.zeros((len(anchors), n), np.float32)
        base[np.arange(len(anchors)), anchors] = 1
        r = base.copy()
        for _ in range(steps):
            r = (1-restart)*transition.T.dot(r.T).T + restart*base
        text_scores = (title_vec[anchors] @ title_vec.T).toarray()
        for j, i in enumerate(anchors):
            r[j,i] = 0; text_scores[j,i] = 0
            ids = np.union1d(top_indices(r[j],k_graph), top_indices(text_scores[j],k_text))
            aa.extend([i]*len(ids)); bb.extend(ids)
            pv.extend(r[j,ids]); cv.extend(text_scores[j,ids])
    a, b = np.array(aa,dtype=np.int32), np.array(bb,dtype=np.int32)
    lexical, dense = [], []
    for i in range(0,len(a),20000):
        x,y = a[i:i+20000],b[i:i+20000]
        lexical.extend(np.asarray(word_vec[x].multiply(word_vec[y]).sum(axis=1)).ravel())
        dense.extend(np.einsum('ij,ij->i',semantic[x],semantic[y]))
    pop = np.log1p(meta['popularity'].to_numpy())
    return pd.DataFrame({'anchor':a,'candidate':b,'ppr':np.asarray(pv),
        'cf_cos':np.asarray(cosine[a,b]).ravel(),'title_cos':np.asarray(cv),
        'log_pop_anchor':pop[a], 'log_pop_candidate':pop[b],
        'word_cos':np.asarray(lexical),'semantic_cos':np.asarray(dense)})


def classifier(seed=42):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                           learning_rate=.08, l2_regularization=1., random_state=seed)


def relevance_model(pairs, seed=42, filter_threshold=.45):
    """Разметка по тексту; обратные пары находятся в одной части split."""
    a,b = pairs.anchor.to_numpy(np.int64), pairs.candidate.to_numpy(np.int64)
    key = np.minimum(a,b)*7919 + np.maximum(a,b)*104729 + seed
    fit = (key % 10) < 8
    word_cut = max(.04, float(pairs.loc[fit,'word_cos'].quantile(.75)))
    sem_cut = max(.25, float(pairs.loc[fit,'semantic_cos'].quantile(.75)))
    label = ((pairs.word_cos >= word_cut) | ((pairs.semantic_cos >= sem_cut) & (pairs.word_cos >= .02))).astype(int)
    assert label[fit].nunique() == 2, 'Нужны оба класса псевдоразметки'
    model = classifier(seed)
    model.fit(pairs.loc[fit,PAIR_FEATURES],label[fit])
    out = pairs.copy()
    out['related'] = label
    out['rel_holdout'] = ~fit
    out['relevance'] = model.predict_proba(out[PAIR_FEATURES])[:,1]
    out['kept'] = out.relevance >= filter_threshold
    return out, model, {'word_cut':word_cut, 'semantic_cut':sem_cut, 'filter_threshold':filter_threshold}


class PairIndex:
    """Готовые i2i-списки: быстрый доступ к строкам и парам."""
    def __init__(self, pairs, n_items, filtered=True):
        self.pairs = pairs
        self.n_items = n_items
        self.rows = [np.array([],dtype=np.int32) for _ in range(n_items)]
        self.maps = [{} for _ in range(n_items)]
        part = pairs[pairs.kept] if filtered else pairs
        for anchor, g in part.groupby('anchor',sort=False):
            ids = g.index.to_numpy(np.int32)
            self.rows[anchor] = ids
            self.maps[anchor] = dict(zip(g['candidate'].astype(int),ids))
        self.candidate = pairs['candidate'].to_numpy(np.int32)
        self.relevance = pairs['relevance'].to_numpy(np.float32)
        self.attr = pairs['attractiveness'].to_numpy(np.float32) if 'attractiveness' in pairs else self.relevance


def pair_observations(users, index, split='learn', require_mixed=False):
    """Известные рейтинги кандидатов по парам (пользователь, liked anchor)."""
    rows, labels, group = [], [], []
    group_id = 0
    for u in users:
        target = u[split]
        for a,v in u['hist'].items():
            if v != 1: continue
            common = sorted(index.maps[a].keys() & target.keys())
            if not common: continue
            y = [target[b] for b in common]
            if require_mixed and (len(y)<2 or min(y)==max(y)): continue
            rows.extend(index.maps[a][b] for b in common)
            labels.extend(y); group.extend([group_id]*len(y)); group_id += 1
    return np.asarray(rows,dtype=np.int32), np.asarray(labels,dtype=np.int8), np.asarray(group,dtype=np.int64)


def attractiveness_model(pairs, index, fit_users, seed=42):
    rows,y,_ = pair_observations(fit_users,index)
    if len(rows)>500000:
        choice = np.random.default_rng(seed).choice(len(rows),500000,replace=False)
        rows,y = rows[choice],y[choice]
    assert len(np.unique(y))==2, 'Недостаточно положительных/отрицательных наблюдений'
    model = classifier(seed)
    model.fit(pairs.loc[rows,ATTR_FEATURES],y)
    out = pairs.copy()
    out['attractiveness'] = model.predict_proba(out[ATTR_FEATURES])[:,1]
    return out, model, len(y), float(y.mean())
