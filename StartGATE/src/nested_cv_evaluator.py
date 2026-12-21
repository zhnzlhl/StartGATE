"""Nested fivefold fitting, independent evaluation and verified group checkpoints."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import hashlib
import importlib
import json
import math
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.common import (
    ANNOTATION_NT, HERE, LENGTHS, METRICS, PROTOCOL, SEED, metrics, read_json,
    require, sha, table, timed, validate_splits, write_json, write_table,
)


MODULES = {'corrected13': 'corrected_adapter'}
PREDICTION_COLUMNS = ('dataset_row', 'variant_id', 'group', 'Label', 'probability')
GROUP_FILES = (
    'SUMMARY.json', 'unit_timings.csv', 'metrics_summary.csv', 'outer_folds.csv',
    'CORRECTED_INPUTS.json', 'GRAPH_FEATURES.json', 'VARIANT_CONFIG.json',
)


def open_arm(arm, length, rows, out, training_config=None, variant_config=None):
    return importlib.import_module(MODULES[arm]).open_arm(
        length, rows, out, training_config, variant_config,
    )


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def check_files(folder, signature, names):
    marker = read_json(folder / 'COMPLETE.json')
    require(
        marker['signature'] == signature and marker['protocol'] == PROTOCOL,
        'checkpoint signature changed: ' + str(folder),
    )
    require(set(marker['files']) == set(names), 'checkpoint file set changed: ' + str(folder))
    for name in names:
        path = folder / name
        require(path.is_file() and sha(path) == marker['files'][name], 'damaged artifact: ' + str(path))


def finish(folder, signature, names):
    require(
        all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in names),
        'unit did not produce the required artifacts: ' + str(folder),
    )
    write_json(
        folder / 'COMPLETE.json',
        dict(protocol=PROTOCOL, signature=signature, files={name: sha(folder / name) for name in names}),
    )


def group_identity(arm, length, rows, fixed, nested, signature, training_config, variant_config, scope):
    require(arm in MODULES and length in LENGTHS and isinstance(signature, str) and signature, 'invalid group')
    validate_splits(rows, fixed, nested)
    require([row['dataset_row'] for row in rows] == list(range(len(rows))), 'global row identity mismatch')
    require(len({row['variant_id'] for row in rows}) == len(rows), 'duplicate variant identities')
    require([outer['outer_fold'] for outer in nested['outer']] == list(range(1, 6)), 'outer fold names')
    for outer in nested['outer']:
        require([inner['inner_fold'] for inner in outer['inner']] == list(range(1, 6)), 'inner fold names')
        for part in [outer['train_indices']] + [inner['train_indices'] for inner in outer['inner']]:
            require(len(part) == len(set(part)), 'duplicate training indices')
    require(length == 93 and ANNOTATION_NT == 93, 'unified package is restricted to 93 bp graph and 93 bp annotation')
    require(scope in ('development', 'final'), 'invalid evaluation scope')
    require(isinstance(variant_config, dict) and variant_config.get('name'), 'invalid variant configuration')
    variant_config = json.loads(json.dumps(variant_config))
    return dict(
        protocol=PROTOCOL, arm=arm, graph_bp=length, annotation_nt=ANNOTATION_NT,
        training_config=training_config, variant_config=variant_config, scope=scope,
        signature=signature, seed=SEED, split_sha256=fingerprint([fixed, nested]),
        rows_sha256=fingerprint([(row['dataset_row'], row['variant_id'], row['group'], row['Label']) for row in rows]),
    )


def predictions(rows, indices, probabilities):
    require(len(probabilities) == len(indices), 'prediction count changed')
    output = []
    for index, probability in zip(indices, probabilities):
        probability = float(probability)
        require(math.isfinite(probability) and 0 <= probability <= 1, 'invalid predicted probability')
        row = rows[index]
        output.append(dict(
            dataset_row=index, variant_id=row['variant_id'], group=row['group'],
            Label=row['Label'], probability=probability,
        ))
    return output


def annotation_values(length, rows):
    import numpy as np
    width = ANNOTATION_NT
    receipt = read_json(HERE / 'annotations13' / 'PREPARATION.json')
    path = HERE / 'annotations13' / ('annotations_%d.csv' % width)
    columns = receipt['columns']
    entry = receipt['groups'][str(length)]
    require(
        len(set(columns)) == len(columns) == 13 and width == entry['width_nt'] and sha(path) == entry['sha256'],
        'unified 13-column annotation receipt changed',
    )
    samples = table(path, ',')
    require(
        len(samples) == len(rows) == receipt['rows'] and list(samples[0]) == ['dataset_row', 'variant_id'] + columns,
        '13-column annotation schema or sample count',
    )
    for index, (sample, row) in enumerate(zip(samples, rows)):
        require(
            int(sample['dataset_row']) == row['dataset_row'] == index and sample['variant_id'] == row['variant_id'],
            'annotation dataset_row or variant identity mismatch',
        )
    values = np.asarray(
        [[float(sample[key]) if sample[key] else np.nan for key in columns] for sample in samples],
        dtype=np.float32,
    )
    require(not np.isinf(values).any(), 'infinite annotation input')
    return values


def verify_normalization(state, train, values):
    import numpy as np
    require(
        isinstance(state, dict) and all(isinstance(state.get(key), dict) for key in ('gpn', 'annotation')),
        'missing corrected normalization',
    )
    for key in ('gpn', 'annotation'):
        require(state[key].get('train_indices') == list(train), key + ' normalization training indices differ')
    for key in ('mean', 'std'):
        vector = np.asarray(state['gpn'][key], dtype=float)
        require(
            vector.shape == (768,) and np.isfinite(vector).all() and (key == 'mean' or (vector > 0).all()),
            'invalid 768-dimensional GPN normalization ' + key,
        )
    subset = np.asarray(values[train], dtype=np.float64)
    counts = np.isfinite(subset).sum(axis=0)
    means = np.nansum(subset, axis=0) / np.maximum(counts, 1)
    stds = np.where(np.isfinite(subset), subset, means).std(axis=0).clip(1e-6)
    annotation = state['annotation']
    require(
        counts.shape == (13,) and annotation['observed_count'] == counts.tolist()
        and annotation['active'] == (counts > 0).tolist(),
        '13-column training coverage mismatch',
    )
    for key, expected in [('mean', means), ('std', stds)]:
        recorded = np.asarray(annotation[key], dtype=float)
        require(
            recorded.shape == (13,) and np.allclose(recorded, expected, rtol=1e-10, atol=1e-12),
            '13-column training normalization mismatch: ' + key,
        )


def verify_fit(folder, train, valid, rounds, values, max_rounds):
    verify_normalization(read_json(folder / 'normalization.json'), train, values)
    record = read_json(folder / 'FIT.json')
    history = table(folder / 'history.csv', ',')
    selected = record['selected_rounds']
    require(
        record['train_count'] == len(train) and record['validation_count'] == len(valid or [])
        and record['seed'] == SEED and record['selection_metric'] == 'trapezoidal_AUPR',
        'fit scope mismatch',
    )
    require(
        type(selected) is int and 1 <= selected <= len(history) <= max_rounds
        and record['epochs_run'] == len(history)
        and [int(row['round']) for row in history] == list(range(1, len(history) + 1))
        and all(math.isfinite(float(row['train_loss'])) for row in history),
        'invalid training history',
    )
    if valid is None:
        require(
            selected == rounds == len(history) and record['best_validation_AUPR'] is None
            and all(row['validation_AUPR'] == '' for row in history),
            'refit duration or selection mismatch',
        )
    else:
        scores = [float(row['validation_AUPR']) for row in history]
        require(
            all(0 <= score <= 1 for score in scores) and selected == 1 + scores.index(max(scores))
            and math.isclose(record['best_validation_AUPR'], max(scores), abs_tol=1e-12),
            'inner selection mismatch',
        )
    return selected


class Protocol:
    def __init__(self, out, identity, rows, adapter=None, training_config=None, variant_config=None):
        self.out = Path(out)
        self.identity = identity
        self.rows = rows
        self.adapter = adapter
        self.training_config = training_config or identity.get('training_config')
        self.variant_config = variant_config or identity.get('variant_config')
        self.annotation = annotation_values(identity['graph_bp'], rows)
        self.units = {}
        self.durations = []

    def unit(self, stage, name, params, files, produce):
        folder = self.out / name
        signature = fingerprint([self.identity, name, params])
        names = files + ['TIME.json']
        if folder.exists():
            require((folder / 'COMPLETE.json').is_file(), 'incomplete installed unit: ' + name)
            check_files(folder, signature, names)
        else:
            require(self.adapter is not None, 'missing unit: ' + name)
            with timed(self.out, stage, unit=name):
                work = folder.with_name('.' + folder.name + '-' + uuid.uuid4().hex)
                work.mkdir(parents=True)
                start = now()
                tick = time.monotonic()
                produce(work)
                write_json(work / 'TIME.json', dict(
                    stage=stage, unit=name, started_utc=start,
                    finished_utc=now(), elapsed_seconds=time.monotonic() - tick,
                ))
                finish(work, signature, names)
                os.replace(work, folder)
        self.units[name] = sha(folder / 'COMPLETE.json')
        event = read_json(folder / 'TIME.json')
        require(
            event['stage'] == stage and event['unit'] == name and math.isfinite(event['elapsed_seconds'])
            and event['elapsed_seconds'] >= 0
            and datetime.fromisoformat(event['finished_utc']) >= datetime.fromisoformat(event['started_utc']),
            'invalid unit timing: ' + name,
        )
        self.durations.append(event)
        return folder

    def fit(self, name, train, valid=None, rounds=None, sources=()):
        params = dict(train=train, valid=valid, rounds=rounds, selections=[self.units[source] for source in sources])
        files = ['model.pt', 'normalization.json']

        def produce(folder):
            result = self.adapter.fit(train, valid, rounds, folder)
            selected = result['selected_rounds']
            limit = self.training_config['training']['max_rounds']
            require(type(selected) is int and 1 <= selected <= limit, 'invalid selected rounds')
            if rounds is not None:
                require(selected == rounds and result['best_validation_AUPR'] is None, 'refit duration or scope changed')
            else:
                require(0 <= result['best_validation_AUPR'] <= 1, 'invalid selection AUPR')
            write_json(folder / 'FIT.json', dict(
                result, train_count=len(train), validation_count=len(valid or []),
                seed=SEED, selection_metric='trapezoidal_AUPR',
            ))

        folder = self.unit('fit', name, params, files + ['FIT.json', 'history.csv'], produce)
        return verify_fit(folder, train, valid, rounds, self.annotation, self.training_config['training']['max_rounds'])

    def evaluate(self, name, indices, sources, pooled=None):
        params = dict(indices=indices, sources=[self.units[source] for source in sources])

        def produce(folder):
            values = (
                self.adapter.predict(indices, self.out / sources[0])
                if pooled is None else [pooled[index] for index in indices]
            )
            pred = predictions(self.rows, indices, values)
            write_table(folder / 'predictions.csv', pred, ',')
            write_json(
                folder / 'METRICS.json',
                metrics([row['Label'] for row in pred], [row['probability'] for row in pred]),
            )

        folder = self.unit('evaluation', name, params, ['METRICS.json', 'predictions.csv'], produce)
        pred = table(folder / 'predictions.csv', ',')
        require(len(pred) == len(indices) and tuple(pred[0]) == PREDICTION_COLUMNS, 'prediction table schema or count')
        values = [float(row['probability']) for row in pred]
        for row, index in zip(pred, indices):
            src = self.rows[index]
            require(all(row[key] == str(src[key]) for key in PREDICTION_COLUMNS[:-1]), 'prediction row identity mismatch')
        if pooled is not None:
            require(values == [pooled[index] for index in indices], 'OOF probability differs from source fold')
        result = metrics([self.rows[index]['Label'] for index in indices], values)
        saved = read_json(folder / 'METRICS.json')
        require(
            set(result) == set(saved)
            and all(math.isclose(value, saved[key], rel_tol=1e-12, abs_tol=1e-12) for key, value in result.items()),
            'saved metrics differ from predictions',
        )
        return saved, values

    def execute(self, fixed, nested):
        outer_metrics = []
        pooled = {}
        evaluation_names = []
        folds = nested['outer']
        for outer in folds:
            folder = 'outer_%d' % outer['outer_fold']
            names = []
            durations = []
            for inner in outer['inner']:
                name = folder + '/inner_%d' % inner['inner_fold']
                names.append(name)
                durations.append(self.fit(name, inner['train_indices'], inner['validation_indices']))
            refit = folder + '/refit'
            self.fit(refit, outer['train_indices'], rounds=int(statistics.median(durations)), sources=names)
            evaluation = folder + '/evaluation'
            scores, values = self.evaluate(evaluation, outer['eval_indices'], [refit])
            evaluation_names.append(evaluation)
            outer_metrics.append(dict(fold=outer['outer_fold'], **scores))
            for index, value in zip(outer['eval_indices'], values):
                require(index not in pooled, 'duplicate OOF prediction')
                pooled[index] = value
        require(set(pooled) == set(fixed['train']), 'OOF coverage')
        oof, _ = self.evaluate('OOF', sorted(fixed['train']), evaluation_names, pooled)
        info = {key: self.identity[key] for key in ('arm', 'graph_bp', 'annotation_nt')}
        outer_summary = dict(info, scope='outer5_mean_sd', n=len(pooled))
        summary = [outer_summary]
        for key in METRICS:
            values = [record[key] for record in outer_metrics]
            outer_summary[key] = statistics.mean(values)
            outer_summary[key + '_SD'] = statistics.stdev(values)
        for scope, scores in [('OOF', oof)]:
            row = dict(info, scope=scope, n=scores['n'])
            for key in METRICS:
                row[key] = scores[key]
                row[key + '_SD'] = None
            summary.append(row)
        if self.identity['scope'] == 'final':
            names = ['final/selection_%d' % fold['outer_fold'] for fold in folds]
            durations = [self.fit(name, fold['train_indices'], fold['eval_indices']) for name, fold in zip(names, folds)]
            self.fit('final/refit', fixed['train'], rounds=int(statistics.median(durations)), sources=names)
            independent, _ = self.evaluate('final/independent_test', fixed['test'], ['final/refit'])
            row = dict(info, scope='independent_test', n=independent['n'])
            for key in METRICS:
                row[key] = independent[key]
                row[key + '_SD'] = None
            summary.append(row)
        counts = {stage: sum(event['stage'] == stage for event in self.durations) for stage in ('fit', 'evaluation')}
        expected = {'fit': 36, 'evaluation': 7} if self.identity['scope'] == 'final' else {'fit': 30, 'evaluation': 6}
        require(counts == expected and len(self.units) == sum(expected.values()), 'unexpected unit counts')
        return dict(
            info, scope=self.identity['scope'], fits=counts['fit'], outer_evaluations=len(outer_metrics),
            oof_evaluations=1, independent_evaluations=1 if self.identity['scope'] == 'final' else 0,
            metrics_summary=summary, outer_folds=[dict(info, **record) for record in outer_metrics],
        )


def group_time(out, durations):
    attempts = [read_json(path) for path in sorted((out / 'attempts').glob('*.json'))]
    finished = [attempt for attempt in attempts if 'finished_utc' in attempt]
    require(finished and any(attempt['status'] == 'complete' for attempt in finished), 'missing group time')
    starts = min(datetime.fromisoformat(attempt['started_utc']) for attempt in attempts)
    ends = max(datetime.fromisoformat(attempt['finished_utc']) for attempt in finished)
    return dict(
        started_utc=starts.isoformat(), finished_utc=ends.isoformat(),
        group_attempts=len(attempts), group_attempts_without_finish=len(attempts) - len(finished),
        group_wall_seconds=(ends - starts).total_seconds(),
        group_active_seconds=sum(attempt['elapsed_seconds'] for attempt in finished),
        fit_seconds=sum(event['elapsed_seconds'] for event in durations if event['stage'] == 'fit'),
        evaluation_seconds=sum(event['elapsed_seconds'] for event in durations if event['stage'] == 'evaluation'),
    )


def group_output_signature(protocol):
    return fingerprint([protocol.identity, protocol.units])


def csv_atomic(path, records):
    tmp = path.with_name(path.name + '.partial')
    write_table(tmp, records, ',')
    os.replace(tmp, path)


def summary_matches(saved, expected):
    if isinstance(expected, dict):
        return isinstance(saved, dict) and set(saved) == set(expected) and all(
            summary_matches(saved[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(saved, list) and len(saved) == len(expected) and all(
            summary_matches(left, right) for left, right in zip(saved, expected)
        )
    if isinstance(expected, float):
        return isinstance(saved, (int, float)) and math.isclose(saved, expected, rel_tol=1e-12, abs_tol=1e-12)
    return expected == saved


def verify_csv(path, expected):
    saved = table(path, ',')
    require(len(saved) == len(expected) and saved, 'row count mismatch: ' + str(path))
    columns = list(dict.fromkeys(key for row in expected for key in row))
    for actual, record in zip(saved, expected):
        require(list(actual) == columns, 'column mismatch: ' + str(path))
        for key in columns:
            value = record.get(key)
            if isinstance(value, float):
                require(
                    math.isclose(float(actual[key]), value, rel_tol=1e-12, abs_tol=1e-12),
                    'numeric value mismatch: ' + str(path) + ' ' + key,
                )
            else:
                require(actual[key] == ('' if value is None else str(value)), 'value mismatch: ' + str(path) + ' ' + key)


def validate_group(arm, length, rows, fixed, nested, out, signature, training_config, variant_config, scope):
    out = Path(out)
    identity = group_identity(arm, length, rows, fixed, nested, signature, training_config, variant_config, scope)
    require((out / 'COMPLETE.json').is_file(), 'incomplete group: ' + str(out))
    require(read_json(out / 'IDENTITY.json') == identity, 'group identity changed')
    protocol = Protocol(out, identity, rows, training_config=training_config, variant_config=variant_config)
    derived = protocol.execute(fixed, nested)
    check_files(out, group_output_signature(protocol), GROUP_FILES)
    width = identity['annotation_nt']
    annotation = read_json(HERE / 'annotations13' / 'PREPARATION.json')
    expected_inputs = dict(
        rows=len(rows), graph_bp=length, annotation_nt=width, columns=annotation['columns'],
        window_sha256=sha(HERE / 'inputs/graph/windows' / ('windows_%d.jsonl.gz' % length)),
        annotation_sha256=annotation['groups'][str(length)]['sha256'],
    )
    require(read_json(out / 'CORRECTED_INPUTS.json') == expected_inputs, 'corrected graph/annotation pairing changed')
    expected_variant = json.loads(json.dumps(variant_config))
    require(read_json(out / 'VARIANT_CONFIG.json') == expected_variant, 'variant configuration changed')
    derived['timing'] = group_time(out, protocol.durations)
    saved = read_json(out / 'SUMMARY.json')
    require(summary_matches(saved, derived), 'group summary does not match completed units')
    verify_csv(out / 'unit_timings.csv', protocol.durations)
    verify_csv(out / 'outer_folds.csv', derived['outer_folds'])
    verify_csv(out / 'metrics_summary.csv', derived['metrics_summary'])
    return saved


def run_group(arm, length, rows, fixed, nested, out, signature, training_config, variant_config, scope='development'):
    out = Path(out)
    if (out / 'COMPLETE.json').exists():
        return validate_group(arm, length, rows, fixed, nested, out, signature, training_config, variant_config, scope)
    identity = group_identity(arm, length, rows, fixed, nested, signature, training_config, variant_config, scope)
    identity_path = out / 'IDENTITY.json'
    if identity_path.exists():
        require(read_json(identity_path) == identity, 'group identity changed')
    else:
        require(not out.exists() or not any(out.iterdir()), 'missing identity in nonempty group directory')
        write_json(identity_path, identity)
    attempt_path = out / 'attempts' / (uuid.uuid4().hex + '.json')
    event = dict(started_utc=now(), status='running')
    tick = time.monotonic()
    write_json(attempt_path, event)
    try:
        with timed(out, 'arm_open', arm=arm, graph_bp=length):
            adapter = open_arm(arm, length, rows, out, training_config, variant_config)
        protocol = Protocol(out, identity, rows, adapter, training_config, variant_config)
        result = protocol.execute(fixed, nested)
        csv_atomic(out / 'unit_timings.csv', protocol.durations)
        csv_atomic(out / 'metrics_summary.csv', result['metrics_summary'])
        csv_atomic(out / 'outer_folds.csv', result['outer_folds'])
        event['status'] = 'complete'
    except BaseException as error:
        event.update(status='failed', error=repr(error))
        raise
    finally:
        event.update(finished_utc=now(), elapsed_seconds=time.monotonic() - tick)
        write_json(attempt_path, event)
        print('[GROUP] %s %d %s %.3f s' % (arm, length, event['status'], event['elapsed_seconds']), flush=True)
    result['timing'] = group_time(out, protocol.durations)
    write_json(out / 'SUMMARY.json', result)
    finish(out, group_output_signature(protocol), GROUP_FILES)
    return result
