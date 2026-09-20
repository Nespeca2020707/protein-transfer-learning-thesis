from __future__ import annotations
import math
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from . import solvers as sse

def onehot_token(frame: pd.DataFrame) -> sparse.csr_matrix:
    lengths = frame['len'].to_numpy(dtype=np.int64)
    seqs = frame['aa_seq'].astype(str).to_numpy()
    if any((len(s) != int(n) for s, n in zip(seqs, lengths))):
        raise ValueError("Sequence length mismatch in one-hot encoding")
    flat = ''.join(seqs)
    b = np.frombuffer(flat.encode('ascii'), dtype=np.uint8)
    alpha = np.unique(b)
    lut = np.zeros(256, dtype=np.int64)
    lut[alpha] = np.arange(len(alpha))
    n = len(b)
    X = sparse.csr_matrix((np.ones(n, dtype=np.float64), lut[b], np.arange(n + 1)), shape=(n, len(alpha)))
    return X

def onehot_protein(frame: pd.DataFrame) -> sparse.csr_matrix:
    seqs = frame['aa_seq'].astype(str).to_numpy()
    max_len = int(frame['len'].max())
    flat = ''.join((s[:max_len].ljust(max_len, '-') for s in seqs))
    b = np.frombuffer(flat.encode('ascii'), dtype=np.uint8).reshape(len(seqs), max_len)
    alpha = np.unique(b)
    lut = np.zeros(256, dtype=np.int64)
    lut[alpha] = np.arange(len(alpha))
    V = len(alpha)
    cols = (lut[b] + np.arange(max_len, dtype=np.int64) * V).ravel()
    indptr = np.arange(len(seqs) + 1, dtype=np.int64) * max_len
    return sparse.csr_matrix((np.ones(cols.size, dtype=np.float64), cols, indptr), shape=(len(seqs), max_len * V))

def fit_logistic(Xtr, ytr, Xva, yva, class_weights):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    candidates = []

    def fit_candidate(C):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            m = LogisticRegression(C=C, penalty='l2', solver='lbfgs', class_weight=class_weights, max_iter=2000, tol=1e-06).fit(Xtr, ytr)
        if any((issubclass(w.category, ConvergenceWarning) for w in caught)):
            raise ValueError(f'Logistic regression did not converge for C={C}')
        loss = sse._weighted_log_loss(yva, m.predict_proba(Xva)[:, 1], class_weights)
        candidates.append(({'C': C, 'validation_weighted_log_loss': loss, 'n_iter': int(m.n_iter_[0])}, m))

    def select():
        minimum = min((r['validation_weighted_log_loss'] for r, _ in candidates))
        tied = [(r, m) for r, m in candidates if r['validation_weighted_log_loss'] <= minimum + sse.LOGISTIC_LOSS_TIE_ATOL]
        return (minimum, min(tied, key=lambda it: it[0]['C']))
    for C in sse.LOGISTIC_CS:
        fit_candidate(C)
    minimum, (row, model) = select()
    used = []
    for C in sse.LOGISTIC_UPPER_EXTENSIONS:
        if row['C'] != max((r['C'] for r, _ in candidates)):
            break
        fit_candidate(C)
        used.append(C)
        minimum, (row, model) = select()
    grid = tuple((r['C'] for r, _ in candidates))
    if row['C'] in (min(grid), max(grid)):
        raise ValueError(f"Logistic regularization selected at grid boundary (C={row['C']})")
    return (model, {'selected_C': row['C'], 'selected_validation_weighted_log_loss': row['validation_weighted_log_loss'], 'minimum_validation_weighted_log_loss': minimum, 'loss_tie_atol': sse.LOGISTIC_LOSS_TIE_ATOL, 'tie_break': 'smallest_C_within_validation_loss_tolerance', 'grid_strategy': 'base_then_extend_upper_boundary', 'upper_extensions_used': used, 'candidates': [r for r, _ in candidates], 'scaler': 'none (one-hot)'})

def fit_ridge(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error
    candidates = []
    for alpha in sse.RIDGE_ALPHAS:
        m = Ridge(alpha=alpha, solver='lsqr', tol=1e-08).fit(Xtr, ytr)
        loss = float(mean_squared_error(yva, m.predict(Xva)))
        candidates.append(({'alpha': alpha, 'validation_mse': loss}, m))
    minimum = min((r['validation_mse'] for r, _ in candidates))
    tied = [(r, m) for r, m in candidates if r['validation_mse'] <= minimum + sse.RIDGE_MSE_TIE_ATOL]
    row, model = max(tied, key=lambda it: it[0]['alpha'])
    if row['alpha'] in (sse.RIDGE_ALPHAS[0], sse.RIDGE_ALPHAS[-1]):
        raise ValueError(f"Ridge alpha selected at grid boundary ({row['alpha']})")
    return (model, {'selected_alpha': row['alpha'], 'selected_validation_mse': row['validation_mse'], 'minimum_validation_mse': minimum, 'mse_tie_atol': sse.RIDGE_MSE_TIE_ATOL, 'tie_break': 'largest_alpha_within_validation_mse_tolerance', 'candidates': [r for r, _ in candidates], 'scaler': 'none (one-hot)'})

def evaluate_onehot(spec: CellSpec, arm: str, X, targets, split_name: str, scaler: bool=False) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
    from scipy.stats import spearmanr
    y, split, keys = (targets['y'], targets['split'], targets['keys'])
    keep = y != -100
    X_use, y_use, split_use, keys_use = (X[keep], y[keep], split[keep], keys[keep])
    train, validation, test = (split_use == 'train', split_use == 'validation', split_use == 'test')
    if not test.any():
        raise ValueError(f'{spec.key}/{split_name}: Empty test set')
    Xtr, Xva, Xte = (X_use[train], X_use[validation], X_use[test])
    if scaler:
        from sklearn.preprocessing import StandardScaler
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Xva = np.asarray(Xva, dtype=np.float64)
        Xte = np.asarray(Xte, dtype=np.float64)
        sc = StandardScaler(copy=False).fit(Xtr)
        sc.transform(Xtr, copy=False)
        sc.transform(Xva, copy=False)
        sc.transform(Xte, copy=False)
    if spec.x_task == 'classification':
        weights = sse._classification_weights(spec)
        model, selection = fit_logistic(Xtr, y_use[train], Xva, y_use[validation], weights)
        p = model.predict_proba(Xte)[:, 1]
        target, ps = sse._stitch_binary(y_use[test], p, keys_use[test])
        metrics = {'auprc': float(average_precision_score(target, ps)), 'auroc': float(roc_auc_score(target, ps)), 'prevalence': float(target.mean()), 'n_test_coordinates': int(len(target))}
    else:
        model, selection = fit_ridge(Xtr, y_use[train], Xva, y_use[validation])
        pred = model.predict(Xte)
        truth = y_use[test]
        mse = float(mean_squared_error(truth, pred))
        metrics = {'spearman': float(spearmanr(truth, pred).statistic), 'r_sq': float(r2_score(truth, pred)), 'mse': mse, 'rmse': math.sqrt(mse), 'mae': float(mean_absolute_error(truth, pred)), 'n_test': int(len(truth))}
    if scaler:
        selection['scaler'] = 'StandardScaler fitted on training data'
    return {'arm': arm, 'feature_dim': int(X.shape[1]), 'n_total': int(len(y_use)), 'n_train': int(train.sum()), 'n_validation': int(validation.sum()), 'selection': selection, 'metrics': metrics}
