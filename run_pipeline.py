"""Etapa 1: partición, validación cruzada repetida anidada (5 pliegues x 10 repeticiones)
y evaluación única en el conjunto de prueba, para las 9 configuraciones del pipeline.

Uso: python run_pipeline.py [--smoke]
"""
import json, os, sys, time, hashlib, platform
import numpy as np, pandas as pd
import sklearn, xgboost, lightgbm, imblearn, scipy
from joblib import Parallel, delayed
from sklearn.model_selection import (train_test_split, RepeatedStratifiedKFold,
                                     StratifiedKFold, GridSearchCV)
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, matthews_corrcoef, average_precision_score,
                             precision_score, recall_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
SMOKE = "--smoke" in sys.argv

COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age", "Outcome"]  # el CSV no trae encabezado
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ALGOS = ["RF", "XGBoost", "LightGBM"]
STRATS = ["none", "weight", "smote"]


class XGBBalanced(XGBClassifier):
    """XGBoost con scale_pos_weight calculado SOLO con el y de entrenamiento de cada ajuste."""
    def fit(self, X, y, **kw):
        y = np.asarray(y)
        self.set_params(scale_pos_weight=float((y == 0).sum()) / float((y == 1).sum()))
        return super().fit(X, y, **kw)


def make_pipe(algo, strat):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if strat == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
    if algo == "RF":
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1,
                                     class_weight="balanced" if strat == "weight" else None)
        grid = {"clf__max_depth": [2, 3, 4, 6, 8, None], "clf__min_samples_leaf": [1, 5]}
    elif algo == "XGBoost":
        cls = XGBBalanced if strat == "weight" else XGBClassifier
        clf = cls(n_estimators=200, random_state=SEED, n_jobs=1, eval_metric="logloss",
                  tree_method="hist")
        grid = {"clf__max_depth": [2, 3, 4, 6, 8], "clf__learning_rate": [0.01, 0.03, 0.05, 0.1]}
    else:
        clf = LGBMClassifier(n_estimators=200, random_state=SEED, n_jobs=1, verbose=-1,
                             deterministic=True, force_row_wise=True,
                             class_weight="balanced" if strat == "weight" else None)
        grid = {"clf__num_leaves": [4, 8, 16, 31], "clf__learning_rate": [0.01, 0.03, 0.05, 0.1]}
    steps.append(("clf", clf))
    return Pipeline(steps), grid


def metrics(y, proba):
    pred = (proba >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
                auprc=average_precision_score(y, proba),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred))


def fit_search(algo, strat, X, y, inner_splits):
    pipe, grid = make_pipe(algo, strat)
    gs = GridSearchCV(pipe, grid, scoring="average_precision",
                      cv=StratifiedKFold(inner_splits, shuffle=True, random_state=SEED),
                      n_jobs=1, refit=True)
    gs.fit(X, y)
    return gs


def outer_task(algo, strat, k, tr, te, X, y):
    gs = fit_search(algo, strat, X.iloc[tr], y.iloc[tr], inner_splits=3)
    proba = gs.predict_proba(X.iloc[te])[:, 1]
    row = dict(algo=algo, strat=strat, config=f"{algo}+{strat}", fold=k,
               repeat=k // 5, **metrics(y.iloc[te].values, proba),
               best_params=json.dumps({a.replace("clf__", ""): (None if b is None else float(b) if isinstance(b, float) else b)
                                       for a, b in gs.best_params_.items()}, default=str))
    return row


def main():
    t0 = time.time()
    path = os.path.join(HERE, "data", "diabetes.csv")
    raw = open(path, "rb").read()
    df = pd.read_csv(path, header=None, names=COLS)
    assert df.shape == (768, 9)
    n_dup = int(df.duplicated().sum())
    zeros = {c: int((df[c] == 0).sum()) for c in ZERO_AS_MISSING}
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    X, y = df.drop(columns="Outcome"), df["Outcome"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True), \
        ytr.reset_index(drop=True), yte.reset_index(drop=True)
    info = dict(md5=hashlib.md5(raw).hexdigest(), n_total=len(df), duplicates=n_dup,
                zeros_recoded=zeros, n_train=len(Xtr), n_test=len(Xte),
                pos_train=int(ytr.sum()), pos_test=int(yte.sum()),
                versions=dict(python=platform.python_version(), pandas=pd.__version__,
                              numpy=np.__version__, scikit_learn=sklearn.__version__,
                              xgboost=xgboost.__version__, lightgbm=lightgbm.__version__,
                              imbalanced_learn=imblearn.__version__, scipy=scipy.__version__),
                seed=SEED, smoke=SMOKE)
    Xtr.to_csv(os.path.join(OUT, "X_train.csv"), index=False)
    Xte.to_csv(os.path.join(OUT, "X_test.csv"), index=False)
    ytr.to_csv(os.path.join(OUT, "y_train.csv"), index=False)
    yte.to_csv(os.path.join(OUT, "y_test.csv"), index=False)

    # ---- validación cruzada repetida (mismas particiones para las 9 configuraciones) ----
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2 if SMOKE else 10, random_state=SEED)
    splits = list(rskf.split(Xtr, ytr))
    if SMOKE:
        splits = splits[:2]
    tasks = [(a, s, k, tr, te) for k, (tr, te) in enumerate(splits) for a in ALGOS for s in STRATS]
    print(f"{len(tasks)} ajustes externos; {len(splits)} pliegues", flush=True)
    rows = Parallel(n_jobs=-1, verbose=5)(
        delayed(outer_task)(a, s, k, tr, te, Xtr, ytr) for (a, s, k, tr, te) in tasks)
    cv = pd.DataFrame(rows).sort_values(["config", "fold"])
    cv.to_csv(os.path.join(OUT, "cv_folds_smoke.csv" if SMOKE else "cv_folds.csv"), index=False)
    print("CV listo en", round(time.time() - t0), "s", flush=True)

    # ---- evaluación única en prueba (ajuste con 5 pliegues sobre todo el entrenamiento) ----
    def test_task(a, s):
        gs = fit_search(a, s, Xtr, ytr, inner_splits=5)
        proba = gs.predict_proba(Xte)[:, 1]
        m = metrics(yte.values, proba)
        pred = (proba >= 0.5).astype(int)
        tn = int(((pred == 0) & (yte.values == 0)).sum()); fp = int(((pred == 1) & (yte.values == 0)).sum())
        fn = int(((pred == 0) & (yte.values == 1)).sum()); tp = int(((pred == 1) & (yte.values == 1)).sum())
        return dict(algo=a, strat=s, config=f"{a}+{s}", **m, tn=tn, fp=fp, fn=fn, tp=tp,
                    best_params=json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}, default=str))
    test_rows = Parallel(n_jobs=-1)(delayed(test_task)(a, s) for a in ALGOS for s in STRATS)
    pd.DataFrame(test_rows).to_csv(os.path.join(OUT, "test_results_smoke.csv" if SMOKE else "test_results.csv"), index=False)
    info["elapsed_s"] = round(time.time() - t0)
    json.dump(info, open(os.path.join(OUT, "env_smoke.json" if SMOKE else "env.json"), "w"), indent=2, default=str)
    print("TODO listo en", info["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
