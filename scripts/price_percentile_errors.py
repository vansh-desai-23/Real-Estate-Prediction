"""Summarize actual-price tails from full-pipeline holdout prediction arrays."""
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Phase 6 directory containing saved prediction NPZ files')
    parser.add_argument('--job', default='train_original_xgboost-raw-0', help='Filename prefix of the evaluated model')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/phase6/price_percentile_errors.csv')
    args = parser.parse_args()
    paths = {split: args.run/f'{args.job}_{split}.npz' for split in ('test', 'geographic')}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        parser.error('Missing original prediction arrays: ' + ', '.join(missing) + '. This is a full-pipeline command; see docs/guides/ANALYSIS_INPUTS.md. The published summary CSV is already included.')
    rows = []
    for split, path in paths.items():
        with np.load(path) as data:
            y, p = data['actual'], data['predicted']
            if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
                parser.error(f'Invalid actual/predicted arrays in {path}')
            for label, q in [('Bottom 5%', .05), ('Top 5%', .95)]:
                cutoff = float(np.quantile(y, q, method='linear'))
                selected = y <= cutoff if q < .5 else y >= cutoff
                rows.append(dict(holdout=split, price_group=label, cutoff_gbp=cutoff, sales=int(selected.sum()), mae_gbp=float(np.mean(abs(y[selected]-p[selected]))), rule='actual <= cutoff' if q < .5 else 'actual >= cutoff'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
