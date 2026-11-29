"""Sensibilidad al umbral: reajusta las 9 configuraciones con los hiperparámetros finales (results/test_results.csv),
predice sobre prueba y calcula métricas con umbrales 0,30; 0,40; 0,50; 0,60 y 0,70. No elige ningún umbral.
Uso: python threshold.py   (después de run_pipeline.py y analyze.py)"""
import json, os, numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, accuracy_score, average_precision_score
from run_pipeline import make_pipe
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
Xtr = pd.read_csv(R + "/X_train.csv"); ytr = pd.read_csv(R + "/y_train.csv").iloc[:, 0]
Xte = pd.read_csv(R + "/X_test.csv"); yte = pd.read_csv(R + "/y_test.csv").iloc[:, 0].values
test = pd.read_csv(R + "/test_results.csv")
rows = []
for _, r in test.iterrows():
    pipe, _ = make_pipe(r.algo, r.strat)
    pipe.set_params(**{f"clf__{k}": v for k, v in json.loads(r.best_params).items()})
    pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]
    assert abs(average_precision_score(yte, p) - r.auprc) < 1e-9, (r.config, "AUPRC no coincide")
    for th in (0.30, 0.40, 0.50, 0.60, 0.70):
        pred = (p >= th).astype(int)
        tn = int(((pred == 0) & (yte == 0)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
        fn = int(((pred == 0) & (yte == 1)).sum()); tp = int(((pred == 1) & (yte == 1)).sum())
        if th == 0.50: assert (tn, fp, fn, tp) == (r.tn, r.fp, r.fn, r.tp), (r.config, "matriz no coincide")
        rows.append(dict(config=r.config, threshold=th, tp=tp, fp=fp, tn=tn, fn=fn,
                         recall=tp / (tp + fn), specificity=tn / (tn + fp),
                         precision=tp / (tp + fp) if tp + fp else np.nan,
                         accuracy=accuracy_score(yte, pred), mcc=matthews_corrcoef(yte, pred)))
pd.DataFrame(rows).to_csv(R + "/threshold_sensitivity.csv", index=False)
print("OK: threshold_sensitivity.csv")
