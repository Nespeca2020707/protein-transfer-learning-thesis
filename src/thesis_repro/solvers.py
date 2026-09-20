from __future__ import annotations
import ast
import math
from typing import Any
import numpy as np
import pandas as pd

def _classification_weights(spec):
    return {0: spec.class_weights[0], 1: spec.class_weights[1]}
RIDGE_ALPHAS = (1e-08, 1e-07, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
RIDGE_MSE_TIE_ATOL = 1e-08
LOGISTIC_CS = (100000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001, 1e-05, 1e-06, 1e-07, 1e-08, 1e-09, 1e-10)
LOGISTIC_UPPER_EXTENSIONS = (1000000.0, 10000000.0, 100000000.0)
LOGISTIC_LOSS_TIE_ATOL = 1e-08

def compute_logits(features: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    output = np.empty((features.shape[0], weight.shape[0]), dtype=np.float32)
    block = 65536
    for start in range(0, features.shape[0], block):
        stop = min(start + block, features.shape[0])
        output[start:stop] = np.asarray(features[start:stop], dtype=np.float32) @ weight.T + bias
    return output

def _token_targets(frame: pd.DataFrame, split_column: str) -> dict[str, Any]:
    labels = [np.asarray(ast.literal_eval(value), dtype=np.int64) for value in frame['label']]
    lengths = frame['len'].to_numpy(dtype=np.int64)
    if any((len(label) != int(length) for label, length in zip(labels, lengths))):
        raise ValueError('Label length differs from sequence length in target dataset')
    y = np.concatenate(labels)
    row_split = frame[split_column].astype(str).to_numpy()
    split = np.repeat(row_split, lengths)
    if len(split) != len(y):
        raise AssertionError('Token split expansion is inconsistent')
    if {'parent_id', 'win_start', 'orig_len'} <= set(frame.columns):
        parents, _ = pd.factorize(frame['parent_id'], sort=False)
        max_coord = int(frame['orig_len'].max()) + 1
        keys = np.empty(len(y), dtype=np.int64)
        offset = 0
        for row, length in enumerate(lengths):
            n = int(length)
            start = int(frame.iloc[row]['win_start'])
            keys[offset:offset + n] = int(parents[row]) * max_coord + start + np.arange(n)
            offset += n
    else:
        max_coord = int(lengths.max()) + 1
        keys = np.empty(len(y), dtype=np.int64)
        offset = 0
        for row, length in enumerate(lengths):
            n = int(length)
            keys[offset:offset + n] = row * max_coord + np.arange(n)
            offset += n
    return {'y': y, 'split': split, 'keys': keys}

def _protein_targets(frame: pd.DataFrame, split_column: str) -> dict[str, Any]:
    return {'y': frame['score'].to_numpy(dtype=np.float64), 'split': frame[split_column].astype(str).to_numpy(), 'keys': np.arange(len(frame), dtype=np.int64)}

def _weighted_log_loss(y: np.ndarray, probability: np.ndarray, weights: dict[int, float]) -> float:
    probability = np.clip(probability, 1e-12, 1 - 1e-12)
    sample_weight = np.where(y == 1, weights[1], weights[0])
    losses = -(y * np.log(probability) + (1 - y) * np.log(1 - probability))
    return float(np.average(losses, weights=sample_weight))

def _fit_logistic(X: np.ndarray, y: np.ndarray, split: np.ndarray, *, class_weights: dict[int, float]) -> tuple[Any, Any, dict[str, Any]]:
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    train, validation = (split == 'train', split == 'validation')
    if not train.any() or not validation.any():
        raise ValueError('Empty training or validation set')
    X_train = np.asarray(X[train], dtype=np.float64)
    X_validation = np.asarray(X[validation], dtype=np.float64)
    y_train, y_validation = (y[train], y[validation])
    scaler = StandardScaler(copy=False).fit(X_train)
    scaler.transform(X_train, copy=False)
    scaler.transform(X_validation, copy=False)
    candidates = []

    def fit_candidate(C: float) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model = LogisticRegression(C=C, penalty='l2', solver='lbfgs', class_weight=class_weights, max_iter=2000, tol=1e-06).fit(X_train, y_train)
        if any((issubclass(item.category, ConvergenceWarning) for item in caught)):
            raise ValueError(f'Logistic regression did not converge for C={C}; unconverged candidates cannot be selected')
        probability = model.predict_proba(X_validation)[:, 1]
        loss = _weighted_log_loss(y_validation, probability, class_weights)
        row = {'C': C, 'validation_weighted_log_loss': loss, 'n_iter': int(model.n_iter_[0])}
        candidates.append((row, model))

    def select_candidate() -> tuple[float, tuple[dict[str, Any], Any]]:
        minimum = min((row['validation_weighted_log_loss'] for row, _ in candidates))
        tied_here = [(row, model) for row, model in candidates if row['validation_weighted_log_loss'] <= minimum + LOGISTIC_LOSS_TIE_ATOL]
        return (minimum, min(tied_here, key=lambda item: item[0]['C']))
    for C in LOGISTIC_CS:
        fit_candidate(C)
    minimum_loss, (selected_row, selected_model) = select_candidate()
    extensions_used = []
    for C in LOGISTIC_UPPER_EXTENSIONS:
        if selected_row['C'] != max((row['C'] for row, _ in candidates)):
            break
        fit_candidate(C)
        extensions_used.append(C)
        minimum_loss, (selected_row, selected_model) = select_candidate()
    candidate_rows = [row for row, _ in candidates]
    selected_c = selected_row['C']
    candidate_grid = tuple((row['C'] for row in candidate_rows))
    if selected_c in (min(candidate_grid), max(candidate_grid)):
        raise ValueError(f'Logistic regularization selected at grid boundary (C={selected_c}); extend the grid before testing; validation candidates={candidate_rows}')
    return (selected_model, scaler, {'selected_C': selected_c, 'selected_validation_weighted_log_loss': selected_row['validation_weighted_log_loss'], 'minimum_validation_weighted_log_loss': minimum_loss, 'loss_tie_atol': LOGISTIC_LOSS_TIE_ATOL, 'tie_break': 'smallest_C_within_validation_loss_tolerance', 'grid_strategy': 'base_then_extend_upper_boundary', 'upper_extensions_used': extensions_used, 'candidates': candidate_rows})

def _fit_ridge(X: np.ndarray, y: np.ndarray, split: np.ndarray) -> tuple[Any, Any, dict[str, Any]]:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error
    from sklearn.preprocessing import StandardScaler
    train, validation = (split == 'train', split == 'validation')
    if not train.any() or not validation.any():
        raise ValueError('Empty training or validation set')
    X_train = np.asarray(X[train], dtype=np.float64)
    X_validation = np.asarray(X[validation], dtype=np.float64)
    y_train, y_validation = (y[train], y[validation])
    scaler = StandardScaler(copy=False).fit(X_train)
    scaler.transform(X_train, copy=False)
    scaler.transform(X_validation, copy=False)
    candidates = []
    for alpha in RIDGE_ALPHAS:
        model = Ridge(alpha=alpha, solver='lsqr', tol=1e-08).fit(X_train, y_train)
        loss = float(mean_squared_error(y_validation, model.predict(X_validation)))
        candidates.append(({'alpha': alpha, 'validation_mse': loss}, model))
    minimum_loss = min((row['validation_mse'] for row, _ in candidates))
    tied = [(row, model) for row, model in candidates if row['validation_mse'] <= minimum_loss + RIDGE_MSE_TIE_ATOL]
    selected_row, selected_model = max(tied, key=lambda item: item[0]['alpha'])
    candidate_rows = [row for row, _ in candidates]
    selected_alpha = selected_row['alpha']
    if selected_alpha in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]):
        raise ValueError(f'Ridge alpha selected at grid boundary ({selected_alpha}); extend the grid before testing; validation candidates={candidate_rows}')
    return (selected_model, scaler, {'selected_alpha': selected_alpha, 'selected_validation_mse': selected_row['validation_mse'], 'minimum_validation_mse': minimum_loss, 'mse_tie_atol': RIDGE_MSE_TIE_ATOL, 'tie_break': 'largest_alpha_within_validation_mse_tolerance', 'candidates': candidate_rows})

def _stitch_binary(y: np.ndarray, probability: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique, inverse = np.unique(keys, return_inverse=True)
    count = np.bincount(inverse)
    summed = np.bincount(inverse, weights=probability)
    p = summed / count
    y_sum = np.bincount(inverse, weights=y)
    if np.any((y_sum != 0) & (y_sum != count)):
        raise ValueError('Conflicting labels at the same biological coordinate')
    target = (y_sum > 0).astype(np.int64)
    return (target, p)

def _evaluate_arm(spec: CellSpec, arm: str, X: np.ndarray, targets: dict[str, Any], split_name: str) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
    from scipy.stats import spearmanr
    y, split, keys = (targets['y'], targets['split'], targets['keys'])
    keep = y != -100
    X_use, y_use, split_use, keys_use = (X[keep], y[keep], split[keep], keys[keep])
    test = split_use == 'test'
    if not test.any():
        raise ValueError(f'{spec.key}/{split_name}: Empty test set')
    if spec.x_task == 'classification':
        weights = _classification_weights(spec)
        model, scaler, selection = _fit_logistic(X_use, y_use, split_use, class_weights=weights)
        X_test = np.asarray(X_use[test], dtype=np.float64)
        scaler.transform(X_test, copy=False)
        probability = model.predict_proba(X_test)[:, 1]
        target, stitched_probability = _stitch_binary(y_use[test], probability, keys_use[test])
        metrics = {'auprc': float(average_precision_score(target, stitched_probability)), 'auroc': float(roc_auc_score(target, stitched_probability)), 'prevalence': float(target.mean()), 'n_test_coordinates': int(len(target))}
    else:
        model, scaler, selection = _fit_ridge(X_use, y_use, split_use)
        X_test = np.asarray(X_use[test], dtype=np.float64)
        scaler.transform(X_test, copy=False)
        prediction = model.predict(X_test)
        truth = y_use[test]
        mse = float(mean_squared_error(truth, prediction))
        metrics = {'spearman': float(spearmanr(truth, prediction).statistic), 'r_sq': float(r2_score(truth, prediction)), 'mse': mse, 'rmse': math.sqrt(mse), 'mae': float(mean_absolute_error(truth, prediction)), 'n_test': int(len(truth))}
    return {'arm': arm, 'feature_dim': int(X.shape[1]), 'n_total': int(len(y_use)), 'n_train': int(np.sum(split_use == 'train')), 'n_validation': int(np.sum(split_use == 'validation')), 'selection': selection, 'metrics': metrics}
