"""Recalculate final XGBoost probability and threshold metrics without fitting.

Uses only saved predictions; the evaluation partitions are internal assessments
after development reuse. The prevalence reference is retrospective.
Run: python src/summarize_final_predictions.py
"""
from pathlib import Path
import csv
import math

ROOT = Path(__file__).resolve().parents[1]

def summarize(strategy):
    source = ROOT / f'results/locked_xgboost_{strategy.lower()}_test_predictions.csv'
    with source.open() as f:
        rows = list(csv.DictReader(f))
    y = [int(r['CT_TOX']) for r in rows]
    p = [float(r['predicted_probability']) for r in rows]
    if not all(a in [0, 1] for a in y) or not all(0 <= b <= 1 for b in p):
        raise ValueError(f'Invalid labels or probabilities: {source}')
    n, pos = len(y), sum(y)
    tp = sum(a == 1 and b >= .5 for a, b in zip(y, p))
    tn = sum(a == 0 and b < .5 for a, b in zip(y, p))
    brier = sum((a-b)**2 for a,b in zip(y,p)) / n
    loss = -sum(a*math.log(max(b,1e-15)) + (1-a)*math.log(max(1-b,1e-15))
                for a,b in zip(y,p)) / n
    baseline = (pos/n) * (1-pos/n)
    return dict(Partition=strategy,N=n,N_positive=pos,Threshold=.5,
                TP=tp,FN=pos-tp,FP=n-pos-tn,TN=tn,Sensitivity=tp/pos,
                Specificity=tn/(n-pos),Brier=brier,Baseline_Brier=baseline,
                Brier_skill=1-brier/baseline,Log_loss=loss)

def main():
    rows = [summarize(s) for s in ['Random', 'Scaffold']]
    path = ROOT / 'results/manuscript_final_prediction_metrics.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(path)

if __name__ == '__main__':
    main()
