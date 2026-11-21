"""Etapa 2: tablas de métricas, ranking de configuraciones, comparaciones estadísticas,
selección de la configuración final, importancia por permutación y SHAP en prueba."""
import json, os
import numpy as np, pandas as pd
from scipy import stats
import shap
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from run_pipeline import make_pipe, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
M = ["accuracy", "mcc", "auprc"]

cv = pd.read_csv(os.path.join(R, "cv_folds.csv"))
test = pd.read_csv(os.path.join(R, "test_results.csv")).set_index("config")

# 1) media ± DE en CV (50 estimaciones por configuración y métrica)
summ = cv.groupby("config")[M + ["precision", "recall"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
# 2) ranking medio: se ordena cada métrica de mayor a menor (1 = mejor), se promedian los 3 rangos
ranks = pd.DataFrame({m: summ[f"{m}_mean"].rank(ascending=False, method="min") for m in M})
ranks["rank_mean"] = ranks[M].mean(axis=1)
ranks["mcc_mean"] = summ["mcc_mean"]
ranks = ranks.sort_values(["rank_mean", "mcc_mean"], ascending=[True, False])
ranks["position"] = range(1, 10)
best = ranks.index[0]

# 3) comparaciones por pares con varianza corregida (Nadeau & Bengio, 2003), por métrica,
#    best vs. las otras 8 (una familia de 8 por métrica); corrección de Holm dentro de cada familia.
#    Diferencias por pliegue (mismas particiones). No se aplica Friedman: las estimaciones no son independientes.
K_FOLDS = 5
n_folds, n_test_over_train = 50, 1 / (K_FOLDS - 1)   # n_prueba/n_entrenamiento = 1/4
wide = {m: cv.pivot(index="fold", columns="config", values=m) for m in M}
def nb_test(a, b, m):
    d = (wide[m][a] - wide[m][b]).values
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / n_folds + n_test_over_train) * var) if var > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=n_folds - 1)
    return d.mean(), t, p
rows = []
for m in M:
    pr = [(o, *nb_test(best, o, m)) for o in ranks.index if o != best]
    ps = np.array([p for _, _, _, p in pr])
    order = np.argsort(ps); holm = np.empty(len(ps))
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[idx])); holm[idx] = run
    for (o, d, t, p), h in zip(pr, holm):
        rows.append(dict(metric=m, ref=best, other=o, mean_diff=d, t=t, p_raw=p, p_holm=h))
pairs = pd.DataFrame(rows)

# 4) posiciones en validación cruzada vs. prueba (RQ3): mismo criterio de rangos aplicado a cada fuente
def rank_table(df):
    r = pd.DataFrame({m: df[m].rank(ascending=False, method="min") for m in M})
    r["rank_mean"] = r[M].mean(axis=1)
    r["mcc_value"] = df["mcc"]
    r = r.sort_values(["rank_mean", "mcc_value"], ascending=[True, False])
    r["position"] = range(1, len(r) + 1)
    return r.rename(columns={m: f"rank_{m}" for m in M})
rk_cv = rank_table(pd.DataFrame({m: summ[f"{m}_mean"] for m in M}))
rk_te = rank_table(test[M])
pos = rk_cv.add_suffix("_cv").join(rk_te.add_suffix("_test"))
pos["position_change"] = pos["position_cv"] - pos["position_test"]
pos = pos.sort_values("position_cv")

# 4b) tabla consolidada para redactar resultados: media (DE) en CV y valor en prueba
tab = pd.DataFrame(index=summ.index)
for m in M + ["precision", "recall"]:
    tab[f"{m}_cv"] = summ[f"{m}_mean"].map("{:.3f}".format) + " (" + summ[f"{m}_std"].map("{:.3f}".format) + ")"
    tab[f"{m}_test"] = test[m].map("{:.3f}".format)
tab = tab.loc[pos.index]

# 4c) RQ2: Random Forest vs. Boosting. Matriz algoritmo x estrategia y resumen por algoritmo (descriptivo)
mat = pd.concat({**{f"cv_{m}": summ[f"{m}_mean"] for m in M}, **{f"test_{m}": test[m] for m in M}}, axis=1)
mat["algo"] = [c.split("+")[0] for c in mat.index]; mat["strat"] = [c.split("+")[1] for c in mat.index]
mat["_a"] = mat.algo.map({"RF": 0, "XGBoost": 1, "LightGBM": 2}); mat["_s"] = mat.strat.map({"none": 0, "weight": 1, "smote": 2})
mat = mat.sort_values(["_a", "_s"]).drop(columns=["_a", "_s"])
by_algo = mat.groupby("algo")[[c for c in mat.columns if c.startswith(("cv_", "test_"))]].mean().loc[["RF", "XGBoost", "LightGBM"]]
by_algo.loc["Boosting (XGBoost y LightGBM)"] = mat[mat.algo != "RF"][by_algo.columns].mean()

# 5) explicabilidad en prueba para la configuración seleccionada
Xtr = pd.read_csv(os.path.join(R, "X_train.csv")); ytr = pd.read_csv(os.path.join(R, "y_train.csv")).iloc[:, 0]
Xte = pd.read_csv(os.path.join(R, "X_test.csv")); yte = pd.read_csv(os.path.join(R, "y_test.csv")).iloc[:, 0]
algo, strat = best.split("+")
params = json.loads(test.loc[best, "best_params"])
pipe, _ = make_pipe(algo, strat)
pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
pipe.fit(Xtr, ytr)
proba = pipe.predict_proba(Xte)[:, 1]
auprc_check = average_precision_score(yte, proba)

pi = permutation_importance(pipe, Xte, yte, scoring="average_precision", n_repeats=30,
                            random_state=SEED, n_jobs=1)
pi_df = pd.DataFrame({"feature": Xte.columns, "pi_mean": pi.importances_mean, "pi_std": pi.importances_std})

imp = pipe.named_steps["imp"]
Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
expl = shap.TreeExplainer(pipe.named_steps["clf"])
sv = expl.shap_values(Xte_imp)
if isinstance(sv, list): sv = sv[1]
sv = np.asarray(sv)
if sv.ndim == 3: sv = sv[:, :, 1]
shap_df = pd.DataFrame({"feature": Xte.columns, "shap_mean_abs": np.abs(sv).mean(axis=0)})
imp_df = pi_df.merge(shap_df, on="feature")
imp_df["rank_pi"] = imp_df.pi_mean.rank(ascending=False, method="min").astype(int)
imp_df["rank_shap"] = imp_df.shap_mean_abs.rank(ascending=False, method="min").astype(int)
imp_df = imp_df.sort_values("shap_mean_abs", ascending=False)

# guardar
summ.to_csv(os.path.join(R, "cv_summary.csv")); ranks.to_csv(os.path.join(R, "ranking.csv"))
pos.to_csv(os.path.join(R, "positions_cv_vs_test.csv")); tab.to_csv(os.path.join(R, "tabla_resultados.csv"))
mat.to_csv(os.path.join(R, "matriz_algoritmo_estrategia.csv")); by_algo.to_csv(os.path.join(R, "resumen_por_algoritmo.csv"))
pairs.to_csv(os.path.join(R, "pairwise_vs_best.csv"), index=False); imp_df.to_csv(os.path.join(R, "importance.csv"), index=False)
json.dump(dict(best=best, auprc_refit_check=float(auprc_check),
               auprc_reported=float(test.loc[best, "auprc"]), best_params=params,
               versions=dict(shap=shap.__version__, scikit_learn=sklearn.__version__)),
          open(os.path.join(R, "analysis.json"), "w"), indent=2)
pd.set_option("display.width", 200); pd.set_option("display.float_format", "{:.4f}".format)
print(summ[[f"{m}_{s}" for m in M for s in ("mean", "std")]]); print(ranks)
print(pairs); print(pos); print(imp_df)
print("seleccionada:", best, params, "AUPRC refit/reportado:", auprc_check, test.loc[best, "auprc"])
print(test[M + ["precision", "recall", "tn", "fp", "fn", "tp"]])
