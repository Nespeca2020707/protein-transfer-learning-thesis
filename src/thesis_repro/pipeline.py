import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '4')

import numpy as np
import pandas as pd

from .results import ROOT, require

STITCHED_PROBABILITY_DECIMALS = 6


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def protocol():
    return read_json(ROOT / 'configs/experiment.json')


def prepare_data(work, spec):
    for name, info in spec['datasets'].items():
        source = ROOT / info['file']
        require(sha256(source) == info['compressed_sha256'], f'Corrupt packaged dataset: {name}')
        dest = dataset_path(work, name)
        if dest.exists():
            require(sha256(dest) == info['sha256'], f'Dataset differs from the final input: {name}')
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix('.tmp')
        with gzip.open(source, 'rb') as inp, temporary.open('wb') as out:
            for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                out.write(block)
        require(sha256(temporary) == info['sha256'], f'Uncompressed checksum mismatch: {name}')
        temporary.replace(dest)


def dataset_path(work, name):
    return work / 'data' / name / f'{name}_data_full.csv'


def job_dir(work, job_id):
    return work / 'runs' / job_id


def artifact(work, job_id, kind):
    directory = job_dir(work, job_id)
    if kind == 'checkpoint':
        return directory / 'lightning_logs/best_model.ckpt'
    suffix = '.pt' if kind == 'embedding' else '_metrics.json'
    return directory / (job_id.replace('/', '__') + suffix)


def job_order(spec, cell=None, job=None):
    selected = [job] if job is not None else [key for key, item in spec['jobs'].items() if cell is None or item['cell'] == cell]
    if cell is not None and job is None:
        base = spec['cells'][cell]['baseline_cell']
        selected.extend(key for key, job in spec['jobs'].items() if job['cell'] == base and
                        (key.endswith('embedding_frozen') or '/cond3_' in key))
        selected.append(spec['cells'][cell]['frozen_job'])
    ordered, active, done = [], set(), set()

    def visit(key):
        require(key in spec['jobs'], f'Unknown dependency: {key}')
        require(key not in active, f'Dependency cycle: {key}')
        if key in done:
            return
        active.add(key)
        dependency = spec['jobs'][key]['checkpoint_from']
        if dependency:
            visit(dependency)
        active.remove(key)
        done.add(key)
        ordered.append(key)

    for key in selected:
        visit(key)
    return ordered


def job_signature(spec, job_id, work):
    job = spec['jobs'][job_id]
    inputs = {'job': job, 'model_revision': spec['model_revision'], 'dataset': sha256(dataset_path(work, job['args']['data_type'])),
              'lora': sha256(ROOT / 'configs/peft/lora.json'),
              'code': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted((ROOT / 'vendor').rglob('*.py'))}}
    for filename in ('pipeline.py', 'train_worker.py'):
        path = ROOT / 'src/thesis_repro' / filename
        inputs['code'][path.relative_to(ROOT).as_posix()] = sha256(path)
    config = ROOT / 'configs/training' / job['args']['head_config']
    if config.exists():
        inputs['head'] = sha256(config)
    if job['checkpoint_from']:
        inputs['checkpoint'] = sha256(artifact(work, job['checkpoint_from'], 'checkpoint'))
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def run_job(spec, job_id, work):
    job = spec['jobs'][job_id]
    signature = job_signature(spec, job_id, work)
    directory = job_dir(work, job_id)
    record = directory / 'complete.json'
    if record.exists():
        saved = read_json(record)
        require(saved['signature'] == signature, f'Job inputs changed: {job_id}; use a new work directory')
        for relative, expected in saved['outputs'].items():
            path = directory / relative
            require(path.is_file() and sha256(path) == expected, f'Altered job output: {path}')
        print(f'Already verified: {job_id}', flush=True)
        return
    import torch
    require(torch.cuda.is_available(), 'Full ESM-2 training requires a CUDA GPU; use the CPU test suite here')
    require(not directory.exists(), f'Incomplete run directory: {directory}; inspect it or use a new work directory')
    directory.mkdir(parents=True)
    print(f'Running {job_id}', flush=True)
    subprocess.run([sys.executable, '-m', 'thesis_repro.train_worker', '--job', job_id,
                    '--work', str(work)], check=True)
    kind = 'embedding' if job['args']['function'] == 'extract_embeddings' else 'metrics'
    paths = [artifact(work, job_id, kind)]
    if job['args']['keep_checkpoint'] == 'True':
        paths.append(artifact(work, job_id, 'checkpoint'))
    for path in paths:
        require(path.is_file() and path.stat().st_size > 0, f'Missing run output: {path}')
    if kind == 'metrics':
        require('pred_data' in read_json(paths[0]), f'No predictions written: {job_id}')
    write_json(record, {'signature': signature, 'outputs': {p.relative_to(directory).as_posix(): sha256(p) for p in paths}})


def flatten_embeddings(path, frame, task, destination):
    import torch
    source_hash = sha256(path)
    identity = {'source': source_hash, 'rows': len(frame), 'lengths': frame.len.tolist(), 'task': task}
    record = destination.with_suffix('.json')
    if destination.exists() and record.exists():
        report = read_json(record)
        require(report['identity'] == identity and report['sha256'] == sha256(destination),
                f'Stale feature cache: {destination}')
        return np.load(destination, mmap_mode='r')
    require(not destination.exists() and not record.exists(), f'Incomplete cache: {destination}')
    tensor = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    require(tensor.shape[0] == len(frame), 'Embedding rows do not match dataset')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if task == 'classification':
        require(tensor.ndim == 3 and tensor.shape[1] == int(frame.len.max()) + 2,
                'Token embeddings must include BOS, sequence, EOS and padding')
        result = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32,
                                          shape=(int(frame.len.sum()), tensor.shape[-1]))
        offset = 0
        for row, length in enumerate(frame.len):
            result[offset:offset + length] = tensor[row, 1:length + 1].float().numpy()
            offset += length
    else:
        require(tensor.ndim == 2, 'Protein embeddings must be two-dimensional')
        result = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=tuple(tensor.shape))
        for start in range(0, len(frame), 4096):
            result[start:start+4096] = tensor[start:start+4096].float().numpy()
    result.flush()
    del result, tensor
    write_json(record, {'identity': identity, 'sha256': sha256(destination)})
    return np.load(destination, mmap_mode='r')


def donor_head(path):
    import torch
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)['state_dict']
    keys = [key for key in state if key.endswith('classifier.modules_to_save.default.linear.weight')]
    require(len(keys) == 1, 'Expected exactly one trained donor head')
    weight = state[keys[0]].detach().float().numpy().copy()
    bias = state[keys[0][:-6] + 'bias'].detach().float().numpy().copy()
    require(weight.shape[1] == 1280 and bias.shape == (weight.shape[0],), 'Invalid donor head shape')
    return weight, bias


def run_probes(spec, cell, work, onehot_only=False):
    from . import onehot, solvers
    settings = spec['cells'][cell]
    frame = pd.read_csv(dataset_path(work, settings['dataset']))
    task = settings['task']
    probe_spec = SimpleNamespace(key=cell, x_task=task, class_weights=settings['class_weights'])
    encode = onehot.onehot_token if task == 'classification' else onehot.onehot_protein
    categorical = encode(frame)
    features = {}
    if not onehot_only:
        for role in ('frozen', 'adapted', 'shuffled'):
            path = artifact(work, settings[role + '_job'], 'embedding')
            features[role] = flatten_embeddings(path, frame, task, work / 'cache' / cell / (role + '.npy'))
        require(features['frozen'].shape == features['adapted'].shape == features['shuffled'].shape,
                f'Unaligned embeddings: {cell}')
        weight, bias = donor_head(artifact(work, settings['donor_job'], 'checkpoint'))
        features['logits'] = solvers.compute_logits(features['adapted'], weight, bias)
    for split in settings['splits']:
        targets = solvers._token_targets(frame, split) if task == 'classification' else solvers._protein_targets(frame, split)
        output = work / 'probes' / cell / (split + '.json')
        if onehot_only:
            output = output.with_name(split + '_onehot.json')
        identity = {'dataset': sha256(dataset_path(work, settings['dataset'])), 'split': split,
                    'onehot_only': onehot_only, 'settings': settings,
                    'solver': sha256(ROOT / 'src/thesis_repro/solvers.py'),
                    'onehot': sha256(ROOT / 'src/thesis_repro/onehot.py')}
        if not onehot_only:
            identity['features'] = {role: read_json(work / 'cache' / cell / (role + '.json'))['sha256']
                                    for role in ('frozen', 'adapted', 'shuffled')}
            identity['donor_head'] = hashlib.sha256(weight.tobytes() + bias.tobytes()).hexdigest()
        if output.exists():
            previous = read_json(output)
            require(previous.get('_inputs') == identity, f'Probe inputs changed: {output}; use a new work directory')
            continue
        results = {'C1': onehot.evaluate_onehot(probe_spec, 'C1', categorical, targets, split)}
        if not onehot_only:
            for arm, values in [('A', features['frozen']),
                                ('B', np.concatenate((np.asarray(features['frozen']), features['logits']), axis=1)),
                                ('C', features['adapted']), ('D', features['logits'])]:
                print(f'Fitting {cell}/{split}/{arm}', flush=True)
                results[arm] = solvers._evaluate_arm(probe_spec, arm, values, targets, split)
            if split == settings['sentinel_split']:
                results['Y-SHUFFLED'] = solvers._evaluate_arm(probe_spec, 'Y-SHUFFLED', features['shuffled'], targets, split)
        results['_inputs'] = identity
        write_json(output, results)


def prediction_metric(frame, split, payload, task):
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score
    from .solvers import _stitch_binary, _token_targets
    pred = payload['pred_data']
    if task == 'regression':
        truth, values = np.asarray(pred['actual']).ravel(), np.asarray(pred['preds']).ravel()
        rows = frame[frame[split] == 'test']
        ids = np.asarray(pred['ids'], dtype=int).ravel()
        require(sorted(ids.tolist()) == list(range(len(rows))), 'Incomplete regression predictions')
        expected = rows.score.to_numpy()[ids].astype(np.float32).astype(np.float16).astype(np.float64)
        require(np.array_equal(truth, expected), 'Regression label mismatch')
        value = float(spearmanr(truth, values).statistic)
    else:
        rows = frame[frame[split] == 'test'].reset_index(drop=True)
        ids = [int(value) for value in pred['ids']]
        require(sorted(ids) == list(range(len(rows))), 'Incomplete or duplicate test window predictions')
        targets = _token_targets(rows, split)
        offsets = np.r_[0, np.cumsum(rows.len)]
        probabilities = np.empty(len(targets['y']), dtype=np.float64)
        for index, row_id in enumerate(ids):
            truth = np.asarray(pred['actual'][index])
            valid = truth != -100
            expected = np.asarray(ast.literal_eval(rows.iloc[row_id].label))
            require(np.array_equal(truth[valid], expected), 'Residue label mismatch')
            prob = np.asarray(pred['probs'][index], dtype=np.float64)[valid]
            probabilities[offsets[row_id]:offsets[row_id+1]] = prob
        y, p = _stitch_binary(targets['y'], probabilities, targets['keys'])
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid residue probabilities')
        value = float(average_precision_score(y, p.round(STITCHED_PROBABILITY_DECIMALS)))
    require(np.isfinite(value), 'Non-finite evaluation metric')
    return value


def collect(spec, work):
    from .results import reproduce, validate_inputs
    reference = ROOT / 'data/reference'
    runs = pd.read_csv(reference / 'runs.csv')
    shuffled = pd.read_csv(reference / 'shuffled.csv')
    probes = pd.read_csv(reference / 'sse.csv')
    cache = {}

    def metric(job_id):
        if job_id not in cache:
            job = spec['jobs'][job_id]
            args = job['args']
            frame = pd.read_csv(dataset_path(work, args['data_type']))
            cache[job_id] = prediction_metric(frame, args['split'], read_json(artifact(work, job_id, 'metrics')),
                                              spec['cells'][job['cell']]['task'])
        return cache[job_id]

    def probe(cell, split, arm):
        metric_name = 'auprc' if spec['cells'][cell]['task'] == 'classification' else 'spearman'
        return read_json(work / 'probes' / cell / (split + '.json'))[arm]['metrics'][metric_name]

    values = []
    for row in runs.itertuples():
        settings = spec['cells'][row.cell]
        if row.condition in (1, 2, 4):
            split = f'fold_{row.fold}' if settings['task'] == 'classification' else settings['splits'][0]
            values.append(probe(row.cell, split, {1: 'C1', 2: 'A', 4: 'C'}[row.condition]))
        else:
            cell = settings['baseline_cell'] if row.condition == 3 else row.cell
            if settings['task'] == 'classification':
                name = f'cond{row.condition}_scale_f{row.fold}_s{row.seed}_{row.fraction}'
            elif cell == 'melt_ss3':
                name = f'cond{row.condition}_mixed' + ('' if row.fraction == '100pct' else f'_s0_{row.fraction}')
            else:
                name = f'cond{row.condition}_scale_s0_{row.fraction}'
            values.append(metric(cell + '/' + name))
    runs['value'] = values
    for index, row in probes.iterrows():
        probes.loc[index, 'value'] = probe(row.cell, row.split, row.arm)
    for index, row in shuffled.iterrows():
        if row.condition != 'Y-SHUFFLED':
            part = runs[(runs.cell == row.cell) & (runs.condition == int(row.condition[4:])) &
                        (runs.fraction == '100pct') & (runs.fold == 0) & (runs.seed == 0)]
            value = part.value.iloc[0]
        elif row.side == 'frozen':
            value = probe(row.cell, spec['cells'][row.cell]['sentinel_split'], 'Y-SHUFFLED')
        else:
            value = metric(row.cell + '/warm_shuffled')
        shuffled.loc[index, 'value'] = value
    validate_inputs(runs, shuffled, probes)
    destination = work / 'recomputed'
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in [('runs', runs), ('shuffled', shuffled), ('sse', probes)]:
        table.to_csv(destination / (name + '.csv'), index=False, float_format='%.17g')
    write_json(destination / 'manifest.json', {'sha256': {p.name: sha256(p) for p in destination.glob('*.csv')}})
    reproduce(destination, work / 'report')


def main():
    parser = argparse.ArgumentParser(description='Run the final experiment from the exact processed datasets.')
    parser.add_argument('stage', choices=['prepare', 'plan', 'train', 'probes', 'onehot', 'collect', 'all'])
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--cell', choices=list(protocol()['cells']))
    parser.add_argument('--job', help='A single training or extraction job, including its dependencies')
    args = parser.parse_args()
    spec, work = protocol(), args.work.resolve()
    require(not (args.cell and args.job), 'Select either a cell or a single job')
    require(args.job is None or args.stage in ('plan', 'train'), '--job is available for plan and train')
    if args.stage == 'plan':
        for job_id in job_order(spec, args.cell, args.job):
            job = spec['jobs'][job_id]
            print(job_id, job['args']['function'], job['args']['data_type'], job['args']['split'],
                  'checkpoint=' + str(job['checkpoint_from']))
        return
    if args.stage in ('prepare', 'train', 'probes', 'onehot', 'all'):
        prepare_data(work, spec)
    if args.stage in ('train', 'all'):
        for job_id in job_order(spec, args.cell, args.job):
            run_job(spec, job_id, work)
    if args.stage in ('probes', 'onehot', 'all'):
        for cell in ([args.cell] if args.cell else spec['cells']):
            run_probes(spec, cell, work, onehot_only=args.stage == 'onehot')
    if args.stage == 'collect' or (args.stage == 'all' and args.cell is None):
        require(args.cell is None, 'Collect the full matrix after all six cells have completed')
        collect(spec, work)


if __name__ == '__main__':
    main()
