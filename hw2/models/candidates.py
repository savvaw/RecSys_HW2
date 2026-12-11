import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_pairs(history, meta, neighbors=40):
    users, items = zip(*[(u, i) for u, row in enumerate(history)
                         for i, value in row.items() if value == 1])
    x = csr_matrix((np.ones(len(items)), (users, items)), shape=(len(history), len(meta)))
    user_degree = np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1)
    item_degree = np.asarray(x.sum(axis=0)).ravel()
    graph = (x.T @ x.multiply((1 / user_degree)[:, None])).toarray()
    graph /= item_degree[:, None] * item_degree[None, :] ** .35

    title = TfidfVectorizer(dtype=np.float32).fit_transform(meta.title)
    title_sim = (title @ title.T).toarray()
    np.fill_diagonal(graph, 0)
    np.fill_diagonal(title_sim, 0)
    frames = []
    for i in range(len(meta)):
        g = np.argsort(-graph[i], kind="stable")[:neighbors]
        t = np.argsort(-title_sim[i], kind="stable")[:neighbors]
        j = np.union1d(g[graph[i, g] > 0], t[title_sim[i, t] > 0])
        frames.append(pd.DataFrame({"anchor": i, "item": j, "graph": graph[i, j],
                                    "title_sim": title_sim[i, j], "likes": item_degree[j]}))
    pairs = pd.concat(frames, ignore_index=True)
    # Одинаковый вес двух источников при объединении шкал.
    for col in ["graph", "title_sim"]:
        maximum = pairs.groupby("anchor")[col].transform("max")
        pairs[col + "_norm"] = pairs[col] / maximum.clip(lower=1e-12)
    pairs["retrieval"] = .5 * (pairs.graph_norm + pairs.title_sim_norm)
    return pairs


def fit_relevance(pairs, meta, seed):
    # Независимая разметка по основному тексту. В признаки модели она не входит.
    body = TfidfVectorizer(max_features=20000, min_df=2, dtype=np.float32,
                           stop_words=["это", "как", "что", "для", "или", "его", "она"])
    vectors = body.fit_transform(meta.content)
    similarity = []
    for start in range(0, len(pairs), 1000):
        batch = pairs.iloc[start:start + 1000]
        a, b = vectors[batch.anchor], vectors[batch.item]
        similarity.extend(np.asarray(a.multiply(b).sum(axis=1)).ravel())
    pairs["related"] = np.array(similarity) >= .12
    anchors = np.random.default_rng(seed).permutation(len(meta))
    holdout = pairs.anchor.isin(anchors[:len(meta) // 4])
    features = ["title_sim", "graph_norm", "title_sim_norm"]
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    model.fit(pairs.loc[~holdout, features], pairs.loc[~holdout, "related"])
    pairs["relevance"] = model.predict_proba(pairs[features])[:, 1]
    return holdout
