import numpy as np
import pandas as pd

from .ranking import anchors, recommend


def metrics(ranked, target, k):
    gains = [1 / np.log2(n + 2) for n, item in enumerate(ranked[:k]) if item in target]
    ideal = sum(1 / np.log2(n + 2) for n in range(min(k, len(target))))
    return sum(gains) / ideal, len(gains) / len(target)


def eligible(histories, ratings, index):
    targets = {}
    totals = dict(positive=0, outside=0, seen=0, no_anchor=0)
    for u, (history, row) in enumerate(zip(histories, ratings)):
        positive = {key for key, value in row.items() if value == 1}
        inside = {index[key] for key in positive if key in index}
        target = inside - history.keys()
        totals["positive"] += len(positive)
        totals["outside"] += len(positive) - len(inside)
        totals["seen"] += len(inside) - len(target)
        if not anchors(history):
            totals["no_anchor"] += len(target)
        elif target:
            targets[u] = target
    totals["users_excluded"] = len(ratings) - len(targets)
    totals["users_kept"] = len(targets)
    totals["targets_kept"] = sum(map(len, targets.values()))
    return targets, totals


def evaluate(histories, targets, lists, k, popularity=None):
    scores = []
    for u, target in targets.items():
        history = histories[u]
        if popularity is None:
            ranked = recommend(history, lists, k)
        else:
            ranked = [item for item in popularity if item not in history][:k]
        scores.append(metrics(ranked, target, k))
    return np.mean(scores, axis=0)


def group_comparison(histories, ratings, pairs):
    groups = {i: group for i, group in pairs.groupby("anchor")}
    totals = []
    for history, row in zip(histories, ratings):
        for i in anchors(history):
            if i not in groups:
                continue
            group = groups[i]
            observed = group[group.item.isin(row)]
            target = {j for j in observed.item if row[j] == 1}
            if target and len(observed) >= 2:
                scores = []
                for col in ["relevance", "attraction"]:
                    ranked = observed.sort_values([col, "item"], ascending=[False, True]).item
                    scores.append(metrics(list(ranked), target, 10)[0])
                totals.append(scores)
    return pd.Series(np.mean(totals, axis=0), index=["Релевантность", "Аттрактивность"],
                     name="NDCG@10"), len(totals)
