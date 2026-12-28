"""Score the published test split under Standard and Strict. Does not fit a threshold."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from policy import STANDARD_THRESHOLD, WEAK_HIGH, WEAK_LOW

ROOT = Path(__file__).resolve().parent


def rates(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = int(len(y))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    return {
        'n': n,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': (tp + tn) / n if n else None,
        'balanced_accuracy': (recall + specificity) / 2 if recall is not None and specificity is not None else None,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'fpr': fp / (fp + tn) if fp + tn else None,
        'fnr': fn / (fn + tp) if fn + tp else None,
    }


def ece(y, p, bins=10):
    y = np.asarray(y)
    p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return total


def main():
    frame = pd.read_csv(ROOT / 'stack_test.csv')
    y = frame.y.to_numpy()
    p = frame.score.to_numpy()
    published = json.loads((ROOT / 'stack.json').read_text(encoding='utf-8'))
    lo, hi = float(published['low']), float(published['high'])
    standard = (p >= STANDARD_THRESHOLD).astype(int)
    weak = (p > WEAK_LOW) & (p < WEAK_HIGH)
    accepted = (p <= lo) | (p >= hi)
    strict_pred = (p[accepted] >= hi).astype(int)
    manifest = pd.read_csv(ROOT / 'manifest.csv')
    counts = (
        manifest.groupby(['split', 'fake']).size().unstack(fill_value=0).to_dict(orient='index')
    )
    report = {
        'source': 'Existing held-out test split in stack_test.csv. Not a new external benchmark.',
        'active_model': 'stack-v1 (stack.joblib + eff.h5). Not replaced.',
        'training_completed_this_session': False,
        'n': int(len(frame)),
        'roc_auc': float(roc_auc_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'ece_10': ece(y, p),
        'standard': rates(y, standard),
        'standard_coverage': 1.0,
        'weak_band': {
            'low': WEAK_LOW,
            'high': WEAK_HIGH,
            'n': int(weak.sum()),
            'share': float(weak.mean()),
            'forced_accuracy': rates(y[weak], standard[weak])['accuracy'],
        },
        'strict': {
            'low': lo,
            'high': hi,
            'coverage': float(accepted.mean()),
            'inconclusive': int((~accepted).sum()),
            'inconclusive_rate': float((~accepted).mean()),
            'accepted': rates(y[accepted], strict_pred),
        },
        'dataset': {
            'manifest_rows': int(len(manifest)),
            'unique_sha256': int(manifest.sha256.nunique()),
            'by_split_label': {str(split): {str(label): int(n) for label, n in row.items()} for split, row in counts.items()},
        },
        'policy_note': 'No threshold was refit. Standard 0.5 is the published operating point. The weak band was pre-specified.',
    }

    def tidy(value):
        if isinstance(value, float):
            return round(value, 5)
        if isinstance(value, dict):
            return {key: tidy(item) for key, item in value.items()}
        return value

    payload = tidy(report)
    dest = ROOT / 'reports' / 'mode_eval.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
