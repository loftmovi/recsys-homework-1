import ast
import csv
import gzip
import json
import os
import random
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests


URL = 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1'
FILES = ('user_ratings.gz', 'item_meta.gz')
csv.field_size_limit(100_000_000)


def ensure_data():
    """Использовать локальные данные либо скачать архив; извлекать только нужные файлы."""
    root = Path(os.environ.get('ZEN_DATA_DIR', 'data'))
    root.mkdir(parents=True, exist_ok=True)
    if all((root / f).is_file() for f in FILES):
        return root
    archive = Path(os.environ.get('ZEN_ARCHIVE', str(root / 'zen_dataset.tar.gz')))
    if not archive.exists():
        tmp = archive.with_suffix('.part')
        with requests.get(URL, stream=True, timeout=180) as response:
            response.raise_for_status()
            with tmp.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        tmp.replace(archive)
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in FILES and not (root / name).exists():
                with (root / name).open('wb') as out:
                    shutil.copyfileobj(tar.extractfile(member), out)
    if not all((root / f).is_file() for f in FILES):
        raise FileNotFoundError('В архиве отсутствуют требуемые файлы')
    return root


def parse_ratings(s):
    try:
        return json.loads(s.replace("'", '"'))
    except (ValueError, AttributeError):
        return ast.literal_eval(s)


def scan_users(root, seed=42, sample_size=5000):
    """Reservoir sampling по train, независимо от test; подсчёт исходных размеров."""
    rng = random.Random(seed)
    sampled, n_eligible, n_users, n_train, n_test = [], 0, 0, 0, 0
    items_train, items_all = set(), set()
    n_positive = 0
    with gzip.open(root / 'user_ratings.gz', 'rt', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            train = parse_ratings(row['trainRatings'])
            test = parse_ratings(row['testRatings'])
            n_users += 1
            n_train += len(train)
            n_test += len(test)
            items_train.update(train)
            items_all.update(train)
            items_all.update(test)
            positives = sum(train.values())
            n_positive += positives
            # Выбор пользователей не зависит от тестовых оценок.
            if len(train) >= 30 and positives >= 6 and len(train) - positives >= 6:
                n_eligible += 1
                record = (str(row['userId']), train, test)
                if len(sampled) < sample_size:
                    sampled.append(record)
                else:
                    j = rng.randrange(n_eligible)
                    if j < sample_size:
                        sampled[j] = record
    sampled.sort(key=lambda x: x[0])
    stats = {'users': n_users, 'train_items': len(items_train), 'items': len(items_all),
             'train_interactions': n_train, 'test_interactions': n_test,
             'train_ones': n_positive, 'eligible_users': n_eligible}
    return sampled, stats


def split_train(sampled, seed=42):
    """60/25/15% по каждому классу внутри пользователя, без временных меток."""
    output = []
    for idx, (uid, train, test) in enumerate(sampled):
        rng = np.random.default_rng(seed + idx)
        hist, learn, val = {}, {}, {}
        for y in (0, 1):
            keys = sorted(k for k, v in train.items() if v == y)
            rng.shuffle(keys)
            n = len(keys)
            a, b = int(.60 * n), int(.85 * n)
            hist.update({k: y for k in keys[:a]})
            learn.update({k: y for k in keys[a:b]})
            val.update({k: y for k in keys[b:]})
        assert not (hist.keys() & learn.keys() or hist.keys() & val.keys() or learn.keys() & val.keys())
        assert set(hist) | set(learn) | set(val) == set(train)
        output.append({'uid': uid, 'train': train, 'hist': hist, 'learn': learn, 'val': val, 'test': test})
    return output


def make_catalog(users, root, max_items=3000):
    """Популярность только по положительным историческим взаимодействиям."""
    counts = Counter(k for u in users for k, v in u['hist'].items() if v == 1)
    eligible = [k for k, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if n >= 2]
    # Запас на отсутствующие или пустые метаданные.
    wanted = set(eligible[:max_items + 500])
    text = {}
    with gzip.open(root / 'item_meta.gz', 'rt', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            k = str(row['itemId'])
            if k in wanted and (row['title'].strip() or row['content'].strip()):
                text[k] = (row['title'].strip()[:500], row['content'].strip()[:2000])
    catalog = [k for k in eligible if k in text][:max_items]
    lookup = {k: i for i, k in enumerate(catalog)}
    meta = pd.DataFrame([{'item': k, 'title': text[k][0], 'content': text[k][1],
                         'popularity': counts[k]} for k in catalog])
    # Сохраняются все исходные тестовые оценки, фильтрация применяется только в протоколе.
    return lookup, meta


def indexed_users(users, lookup):
    def idx(d):
        return {lookup[k]: int(v) for k, v in d.items() if k in lookup}
    return [dict(uid=u['uid'], **{s: idx(u[s]) for s in ('train', 'hist', 'learn', 'val', 'test')}) for u in users]


def summary(sample, stats, indexed, n_items):
    sample_items = set(k for _, a, b in sample for k in a.keys() | b.keys())
    n_train = sum(len(a) for _, a, _ in sample)
    n_test = sum(len(b) for _, _, b in sample)
    return pd.DataFrame([
        ('Исходные данные', stats['users'], stats['items'], stats['train_interactions'], stats['test_interactions']),
        ('Подвыборка пользователей', len(sample), len(sample_items), n_train, n_test),
        ('В выбранном каталоге', len(indexed), n_items, sum(len(u['train']) for u in indexed), sum(len(u['test']) for u in indexed)),
    ], columns=['stage', 'users', 'items', 'train interactions', 'test interactions'])
