"""Versioned inputs, metrics, atomic completion and measured wall-clock time."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import csv
import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('STARTGATE_DATA_ROOT', str(REPO_ROOT / 'dataset' / 'modeling_4383')))
CLINVAR_DIR = REPO_ROOT / 'dataset' / 'clinvar159'
HERE = DATA_ROOT
LENGTHS = (93,)
ANNOTATION_NT = 93
SEED = 20230226
PROTOCOL = 'full4383_disjoint_unified93_gpn64_v1'
METRICS = ('AUROC', 'AUPR', 'SEN', 'SPE', 'Precision', 'F1', 'MCC', 'ACC')


def project_python_files():
    files = list(REPO_ROOT.glob("*.py"))
    for folder in ("src", "features", "models", "tests"):
        files.extend((REPO_ROOT / folder).rglob("*.py"))
    return sorted(files)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def table(path, delimiter='\t'):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_table(path, rows, delimiter='\t'):
    rows = list(rows)
    require(bool(rows), 'empty table ' + str(path))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=delimiter, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def aupr(y, p):
    from sklearn.metrics import auc, precision_recall_curve
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision))


def metrics(y, p):
    import numpy as np
    from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, f1_score, matthews_corrcoef, accuracy_score
    y = np.asarray(y)
    p = np.asarray(p)
    require(len(y) == len(p) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), 'invalid predictions')
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(
        AUROC=float(roc_auc_score(y, p)), AUPR=aupr(y, p), SEN=tp / (tp + fn), SPE=tn / (tn + fp),
        Precision=float(precision_score(y, pred, zero_division=0)), F1=float(f1_score(y, pred, zero_division=0)),
        MCC=float(matthews_corrcoef(y, pred)), ACC=float(accuracy_score(y, pred)),
        TN=tn, FP=fp, FN=fn, TP=tp, n=len(y),
    )


@contextmanager
def timed(root, stage, **info):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    event = dict(attempt=uuid.uuid4().hex, stage=stage, started_utc=datetime.now(timezone.utc).isoformat(), **info)

    def append(x):
        with (root / 'timings.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n')

    append(dict(event, status='running'))
    print('[START] ' + stage + ' ' + json.dumps(info), flush=True)
    try:
        yield event
    except BaseException as exc:
        event.update(status='failed', error=repr(exc))
        raise
    else:
        event['status'] = 'complete'
    finally:
        event.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - t)
        append(event)
        print('[TIME] ' + stage + ' ' + event['status'] + ' %.3f s' % (event['elapsed_seconds']), flush=True)


def seal(folder, signature, files):
    folder = Path(folder)
    write_json(folder / 'COMPLETE.json', dict(protocol=PROTOCOL, signature=signature, files={str(Path(f).relative_to(folder)): sha(f) for f in files}))


def completed(folder, signature):
    p = Path(folder) / 'COMPLETE.json'
    if not p.exists():
        return False
    m = read_json(p)
    require(m['signature'] == signature and m['protocol'] == PROTOCOL, 'completed unit belongs to a different run: ' + str(folder))
    for n, h in m['files'].items():
        require(sha(Path(folder) / n) == h, 'corrupt completed unit: ' + n)
    return True


def validate_splits(rows, fixed, nested):
    dev = set(fixed['train'])
    test = set(fixed['test'])
    allrows = set(range(len(rows)))
    require(len(rows) == 4383 and len(dev) == len(fixed['train']) == 3506 and len(test) == len(fixed['test']) == 877 and dev.isdisjoint(test) and dev | test == allrows, 'fixed rows changed')
    require(sum(int(rows[i]['Label']) for i in dev) == 1974 and sum(int(rows[i]['Label']) for i in test) == 494, 'label counts changed')

    def separate(a, b):
        require(set(a).isdisjoint(b), 'row leakage')
        require({rows[i]['group'] for i in a}.isdisjoint({rows[i]['group'] for i in b}), 'group leakage')

    separate(dev, test)
    seen = []
    require(set(nested['development_indices']) == dev and set(nested['excluded_test_indices']) == test, 'nested scope changed')
    require(len(nested['outer']) == 5, 'outer fold count')
    for outer in nested['outer']:
        a, b = outer['train_indices'], outer['eval_indices']
        separate(a, b)
        require(set(a) | set(b) == dev, 'outer partition')
        seen += b
        inner_seen = []
        require(len(outer['inner']) == 5, 'inner fold count')
        for inner in outer['inner']:
            c, d = inner['train_indices'], inner['validation_indices']
            separate(c, d)
            require(set(c) | set(d) == set(a), 'inner partition')
            inner_seen += d
        require(sorted(inner_seen) == sorted(a), 'inner coverage')
    require(sorted(seen) == sorted(dev), 'outer coverage')
