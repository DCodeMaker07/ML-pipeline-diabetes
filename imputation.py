"""Sensibilidad a la imputación: reajusta las 9 configuraciones con los hiperparámetros finales (results/test_results.csv),
cambiando solo el imputador (mediana, media, KNN con k=5, iterativo con BayesianRidge). No vuelve a buscar hiperparámetros.
Salidas: imputation_test.csv (9 configs x 4 imputadores, en prueba), imputation_cv.csv (config seleccionada, CV repetida 5x10)
e imputation_importance.csv (permutación y SHAP de la config seleccionada, por imputador).
Uso: python imputation.py   (después de run_pipeline.py y analyze.py)"""
import json, os, numpy as np, pandas as pd, shap
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import matthews_corrcoef, accuracy_score, average_precision_score
from run_pipeline import make_pipe, SEED
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
Xtr = pd.read_csv(R + "/X_train.csv"); ytr = pd.read_csv(R + "/y_train.csv").iloc[:, 0]
Xte = pd.read_csv(R + "/X_test.csv"); yte = pd.read_csv(R + "/y_test.csv").iloc[:, 0].values
test = pd.read_csv(R + "/test_results.csv")
best = json.load(open(R + "/analysis.json"))["best"]
IMPS = {"mediana": lambda: SimpleImputer(strategy="median"),
        "media": lambda: SimpleImputer(strategy="mean"),
        "KNN (k=5)": lambda: KNNImputer(n_neighbors=5),
        "iterativo": lambda: IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=SEED)}

def build(r, imp):
    pipe, _ = make_pipe(r.algo, r.strat)
    pipe.set_params(**{f"clf__{k}": v for k, v in json.loads(r.best_params).items()})
    pipe.set_params(imp=IMPS[imp]()); return pipe

def met(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred), auprc=average_precision_score(y, p))

# 1) prueba, 9 configuraciones
rows = []
for _, r in test.iterrows():
    for imp in IMPS:
        pipe = build(r, imp); pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]
        m = met(yte, p)
        if imp == "mediana": assert abs(m["auprc"] - r.auprc) < 1e-9, (r.config, "AUPRC no coincide")
        rows.append(dict(config=r.config, imputer=imp, **m))
pd.DataFrame(rows).to_csv(R + "/imputation_test.csv", index=False)

# 2) validación cruzada repetida (mismas particiones que run_pipeline) de la configuración seleccionada
rb = test[test.config == best].iloc[0]
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(Xtr, ytr))
cv = []
for imp in IMPS:
    for k, (tr, te) in enumerate(splits):
        pipe = build(rb, imp); pipe.fit(Xtr.iloc[tr], ytr.iloc[tr])
        cv.append(dict(imputer=imp, fold=k, **met(ytr.iloc[te].values, pipe.predict_proba(Xtr.iloc[te])[:, 1])))
cv = pd.DataFrame(cv); cv.to_csv(R + "/imputation_cv_folds.csv", index=False)
cv.groupby("imputer")[["accuracy", "mcc", "auprc"]].agg(["mean", "std"]).to_csv(R + "/imputation_cv.csv")

# 3) importancia de la configuración seleccionada
imp_rows = []
for imp in IMPS:
    pipe = build(rb, imp); pipe.fit(Xtr, ytr)
    pi = permutation_importance(pipe, Xte, yte, scoring="average_precision", n_repeats=30, random_state=SEED, n_jobs=1)
    Xi = pd.DataFrame(pipe.named_steps["imp"].transform(Xte), columns=Xte.columns)
    sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xi)
    if isinstance(sv, list): sv = sv[1]
    sv = np.asarray(sv); sv = sv[:, :, 1] if sv.ndim == 3 else sv
    d = pd.DataFrame(dict(imputer=imp, feature=Xte.columns, pi_mean=pi.importances_mean, shap_mean_abs=np.abs(sv).mean(axis=0)))
    d["rank_pi"] = d.pi_mean.rank(ascending=False, method="min").astype(int)
    d["rank_shap"] = d.shap_mean_abs.rank(ascending=False, method="min").astype(int)
    imp_rows.append(d)
pd.concat(imp_rows).to_csv(R + "/imputation_importance.csv", index=False)
print("OK")
