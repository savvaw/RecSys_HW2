import csv
import gzip
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(folder=Path("data"), n_users=2500):
    names = ["user_ratings.gz", "item_meta.gz"]
    if not all((folder / name).exists() for name in names):
        with tarfile.open(folder / "zen_dataset.tar.gz", "r|gz") as archive:
            for member in archive:
                if member.name in ["zen_dataset/" + name for name in names]:
                    with (folder / Path(member.name).name).open("wb") as out:
                        shutil.copyfileobj(archive.extractfile(member), out)

    histories, tests = [], []
    all_items, sample_items = set(), set()
    n_train = n_test = n_sample_train = n_sample_test = 0
    csv.field_size_limit(50_000_000)
    with gzip.open(folder / names[0], "rt", encoding="utf-8", newline="") as file:
        for users, row in enumerate(csv.DictReader(file), 1):
            train = json.loads(row["trainRatings"].replace("'", '"'))
            test = json.loads(row["testRatings"].replace("'", '"'))
            n_train += len(train)
            n_test += len(test)
            all_items.update(train)
            all_items.update(test)
            if len(histories) < n_users and len(train) >= 20 and sum(train.values()) >= 5:
                histories.append(train)
                tests.append(test)
                n_sample_train += len(train)
                n_sample_test += len(test)
                sample_items.update(train)
                sample_items.update(test)
    stats = pd.DataFrame(
        [[users, len(all_items), n_train, n_test],
         [len(histories), len(sample_items), n_sample_train, n_sample_test]],
        index=["Архив", "Подвыборка"], columns=["Пользователи", "Объекты", "Train", "Test"])
    return histories, tests, stats


def split(histories, seed):
    rng = np.random.default_rng(seed)
    history, train, valid = [], [], []
    for ratings in histories:
        items = sorted(ratings)
        rng.shuffle(items)
        a, b = int(.6 * len(items)), int(.8 * len(items))
        for part, keys in zip((history, train, valid), (items[:a], items[a:b], items[b:])):
            part.append({key: ratings[key] for key in keys})
    return history, train, valid


def catalog(history, limit):
    from collections import Counter

    likes = Counter(key for row in history for key, rating in row.items() if rating == 1)
    top = sorted(likes, key=lambda key: (-likes[key], key))[:limit]
    wanted = set(top)
    rows = {}
    with gzip.open("data/item_meta.gz", "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = row["itemId"]
            if key in wanted and row["title"].strip() and row["content"].strip():
                rows[key] = (row["title"], row["content"][:2500], likes[key])
    return pd.DataFrame([rows[key] for key in top if key in rows],
                        index=[key for key in top if key in rows],
                        columns=["title", "content", "likes"])


def encode(rows, index):
    return [{index[key]: value for key, value in row.items() if key in index}
            for row in rows]
