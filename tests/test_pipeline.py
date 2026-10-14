import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from thesis_repro import onehot, solvers
from thesis_repro.pipeline import ROOT, job_order, prediction_metric, protocol


def test_dependency_plan_and_final_parameters():
    spec = protocol()
    order = job_order(spec)
    assert len(order) == len(set(order)) == 274
    assert sum(j['args']['function'] == 'fine_tuning' for j in spec['jobs'].values()) == 258
    assert len(spec['datasets']) == 16
    for name, job in spec['jobs'].items():
        args = job['args']
        assert args['seed'] == 42
        assert args['plm'] == 'esm2_t33_650M_UR50D'
        assert args['target_layers'] == 'all'
        assert args['data_type'] in spec['datasets']
        if args['function'] == 'fine_tuning':
            assert args['split'] in spec['datasets'][args['data_type']]['columns']
            config = json.loads((ROOT / 'configs/training' / args['head_config']).read_text())
            assert config['architecture_parameters']['network_type'] == 'linear'
            if '/cond' in name or name.endswith('/warm_shuffled'):
                assert config['training_parameters']['epochs'] == 60
                assert config['training_parameters']['weight_decay'] == 0
        if job['checkpoint_from']:
            assert order.index(job['checkpoint_from']) < order.index(name)
        if '/cond3_' in name:
            assert job['checkpoint_from'] is None
        if '/cond5_' in name:
            assert job['checkpoint_from'] == job['cell'] + '/donor'
        if job['cell'] == 'melt_ss3' and ('/cond' in name or name.endswith('/warm_shuffled')):
            assert args['split'] in ('mixed', 'scale_mixed_s0_20pct', 'scale_mixed_s0_50pct')


def test_shared_baselines_in_single_cell_plan():
    spec = protocol()
    for cell, baseline in [('allo_ss3', 'allo_mcsa'), ('aav_ss3', 'aav_melt')]:
        order = job_order(spec, cell)
        assert baseline + '/embedding_frozen' in order
        assert any(name.startswith(baseline + '/cond3_') for name in order)
        assert not any(name.startswith(baseline + '/cond5_') for name in order)


def test_single_job_includes_only_required_donor():
    spec = protocol()
    direct = 'allo_mcsa/cond3_scale_f0_s0_100pct'
    warm = 'allo_mcsa/cond5_scale_f0_s0_100pct'
    assert job_order(spec, job=direct) == [direct]
    assert job_order(spec, job=warm) == ['allo_mcsa/donor', warm]
    with pytest.raises(ValueError, match='Unknown dependency'):
        job_order(spec, job='missing')


def test_dataset_archive_hashes_and_shapes():
    for name, info in protocol()['datasets'].items():
        packed = (ROOT / info['file']).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == info['compressed_sha256']
        raw = gzip.decompress(packed)
        assert hashlib.sha256(raw).hexdigest() == info['sha256']
        frame = pd.read_csv(ROOT / info['file'])
        assert len(frame) == info['rows']
        assert frame.columns.tolist() == info['columns']
        assert (frame.aa_seq.str.len() == frame['len']).all(), name


def test_real_onehot_fit_matches_thesis_fold():
    frame = pd.read_csv(ROOT / 'data/processed/allostery.csv.gz')
    targets = solvers._token_targets(frame, 'fold_0')
    spec = SimpleNamespace(key='allo_mcsa', x_task='classification', class_weights=[1.0, 30.0])
    result = onehot.evaluate_onehot(spec, 'C1', onehot.onehot_token(frame), targets, 'fold_0')
    reference = pd.read_csv(ROOT / 'data/reference/runs.csv')
    value = reference[(reference.cell == 'allo_mcsa') & (reference.condition == 1) & (reference.fold == 0)].value.iloc[0]
    assert result['selection']['selected_C'] == 0.001
    assert result['selection']['selected_validation_weighted_log_loss'] == pytest.approx(0.6887548925915412, abs=1e-12)
    assert result['metrics']['n_test_coordinates'] == 32085
    assert result['metrics']['auprc'] == pytest.approx(value, abs=5e-6)


def test_stitching_averages_overlapping_residues():
    y, probability = solvers._stitch_binary(np.array([0, 1, 1, 0]), np.array([.1, .6, .8, .3]),
                                           np.array([0, 1, 1, 2]))
    np.testing.assert_array_equal(y, [0, 1, 0])
    np.testing.assert_allclose(probability, [.1, .7, .3])
    with pytest.raises(ValueError):
        solvers._stitch_binary(np.array([0, 1]), np.array([.1, .8]), np.array([0, 0]))


def test_residue_metric_handles_reordered_window_ids():
    frame = pd.DataFrame({'aa_seq': ['AC', 'CD'], 'len': [2, 2], 'label': ['[0, 1]', '[1, 0]'],
                          'parent_id': ['p', 'p'], 'win_start': [0, 1], 'orig_len': [3, 3],
                          'fold_0': ['test', 'test']})
    payload = {'pred_data': {'ids': [1, 0], 'actual': [[-100, 1, 0, -100], [-100, 0, 1, -100]],
                            'probs': [[0, .8, .3, 0], [0, .1, .6, 0]]}}
    assert prediction_metric(frame, 'fold_0', payload, 'classification') == 1
    payload['pred_data']['ids'] = [0, 0]
    with pytest.raises(ValueError, match='Incomplete or duplicate'):
        prediction_metric(frame, 'fold_0', payload, 'classification')


def test_residue_metric_rounds_stitched_probabilities_like_the_thesis():
    frame = pd.DataFrame({'aa_seq': ['AC', 'CD'], 'len': [2, 2], 'label': ['[0, 1]', '[1, 0]'],
                          'parent_id': ['p', 'p'], 'win_start': [0, 1], 'orig_len': [3, 3],
                          'fold_0': ['test', 'test']})
    payload = {'pred_data': {'ids': [0, 1], 'actual': [[-100, 0, 1, -100], [-100, 1, 0, -100]],
                            'probs': [[0, .2, .5000004, 0], [0, .5000004, .5000002, 0]]}}
    assert prediction_metric(frame, 'fold_0', payload, 'classification') == .5
    payload['pred_data']['probs'][1][2] = .4999994
    assert prediction_metric(frame, 'fold_0', payload, 'classification') == 1


def test_ridge_selection_does_not_use_test_targets():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(300, 5))
    labels = features @ np.arange(5) + rng.normal(scale=3, size=300)
    splits = np.array(['train'] * 150 + ['validation'] * 100 + ['test'] * 50)
    first, scaler, report = solvers._fit_ridge(features, labels, splits)
    labels[splits == 'test'] = 1e12
    second, _, repeated = solvers._fit_ridge(features, labels, splits)
    assert report == repeated
    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_allclose(scaler.mean_, features[:150].mean(axis=0))


def test_regression_metric_preserves_training_label_rounding():
    midpoint = (1.0 + float(np.nextafter(np.float16(1), np.float16(2)))) / 2
    score = midpoint + 1e-9
    assert np.float16(score) != np.float16(np.float32(score))
    frame = pd.DataFrame({'score': [score, 2., 3.], 'mixed': ['test'] * 3})
    truth = frame.score.to_numpy()[[2, 0, 1]].astype(np.float32).astype(np.float16).astype(float)
    payload = {'pred_data': {'ids': [2, 0, 1], 'actual': truth.tolist(), 'preds': [3., 1., 2.]}}
    assert prediction_metric(frame, 'mixed', payload, 'regression') == 1
    payload['pred_data']['actual'][1] = float(np.float16(score))
    with pytest.raises(ValueError, match='Regression label mismatch'):
        prediction_metric(frame, 'mixed', payload, 'regression')


def test_onehot_padding_is_positional():
    frame = pd.DataFrame({'aa_seq': ['AC', 'A'], 'len': [2, 1]})
    matrix = onehot.onehot_protein(frame).toarray()
    assert matrix.shape == (2, 6)
    np.testing.assert_array_equal(matrix.sum(axis=1), [2, 2])
    assert (matrix[0] == matrix[1]).sum() == 4
