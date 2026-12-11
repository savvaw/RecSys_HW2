import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


FEATURES = ["graph_norm", "graph", "title_sim", "relevance", "likes"]


def make_lists(pairs, score):
    ordered = pairs.sort_values(["anchor", score, "item"], ascending=[True, False, True])
    return {i: list(zip(group.item, group[score])) for i, group in ordered.groupby("anchor")}


def anchors(history, limit=15):
    # Индексы каталога упорядочены по числу исторических лайков.
    return sorted(i for i, value in history.items() if value == 1)[:limit]


def fit_attraction(pairs, histories, ratings, seed):
    indices = {i: group.index.to_numpy() for i, group in pairs.groupby("anchor")}
    items = pairs.item.to_numpy()
    rows, labels = [], []
    for history, observed in zip(histories, ratings):
        for i in anchors(history):
            for j in indices.get(i, []):
                item = items[j]
                if item in observed and item not in history:
                    rows.append(j)
                    labels.append(observed[item])
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                           early_stopping=False, random_state=seed)
    model.fit(pairs.iloc[rows][FEATURES], labels)
    return model.predict_proba(pairs[FEATURES])[:, 1], np.bincount(labels)


def recommend(history, lists, k):
    scores = {}
    for i in anchors(history):
        for item, score in lists.get(i, []):
            if item not in history:
                scores[item] = max(scores.get(item, -np.inf), score)
    return sorted(scores, key=lambda item: (-scores[item], item))[:k]
