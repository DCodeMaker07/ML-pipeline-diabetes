# Pipeline predictivo de diabetes tipo 2 (Pima Indians Diabetes)

Código y resultados del artículo *"Desarrollo de un pipeline predictivo basado en Machine Learning para la identificación de diabetes tipo 2 mediante evaluación multimétrica, Lima, 2026"*.

Se comparan nueve configuraciones (Random Forest, XGBoost y LightGBM, cada uno sin tratamiento del desbalance, con ponderación de clases y con SMOTE) con Accuracy, MCC y AUPRC.

## Estructura

| Archivo | Contenido |
|---|---|
| `run_pipeline.py` | Partición 80/20, validación cruzada 5 × 10 y evaluación única en prueba |
| `analyze.py` | Ranking, selección, comparaciones por pares, posiciones CV vs. prueba, permutación y SHAP |
| `data/diabetes.csv` | Conjunto de datos (768 × 9, sin encabezado) |
| `results/` | Salidas generadas (ver abajo) |
| `requirements.txt` | Versiones exactas usadas |

## Datos

- Fuente: Kaggle, usuario `kumargh`, *pima-indians-diabetes.csv*, v1, licencia CC0. https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv
- Descarga: 31/10/2026. MD5 del archivo: `519a8917f5461f7d143279ff56411f7e`.
- El archivo de Kaggle no trae encabezado; `run_pipeline.py` lo detecta y asigna los nombres de columna. Una copia con encabezado (por ejemplo, la de GitHub) también funciona.
- Los ceros de Glucose, BloodPressure, SkinThickness, Insulin y BMI se tratan como faltantes. Los ceros de Pregnancies se conservan.

## Cómo ejecutar

```bash
python -m venv venv
venv\Scripts\activate        # Windows (en Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python run_pipeline.py       # unos 6-7 minutos; python run_pipeline.py --smoke es una prueba rápida
python analyze.py            # ejecutar sin la opción -I
```

La semilla es 42 en todo el flujo. Con las mismas versiones, los resultados son idénticos.

## Diseño de la evaluación

- Partición estratificada 80/20: 614 de entrenamiento (214 positivos) y 154 de prueba (54 positivos).
- Imputación por mediana y SMOTE (k = 5) dentro del pipeline, ajustados solo con datos de entrenamiento de cada partición.
- Ajuste de hiperparámetros por rejilla, con AUPRC como criterio (3 pliegues internos en la validación externa, 5 en el modelo final).
- Validación cruzada estratificada de 5 pliegues repetida 10 veces sobre el entrenamiento, con las mismas particiones para las nueve configuraciones (50 estimaciones por métrica).
- Umbral de decisión 0,5. El conjunto de prueba se evalúa una sola vez.
- Selección: rango medio de Accuracy, MCC y AUPRC en validación cruzada; desempate por MCC medio.
- Comparaciones por pares de la configuración seleccionada contra las otras ocho: t pareada con varianza corregida de Nadeau y Bengio (2003) y corrección de Holm, una familia de ocho por métrica. No se aplica Friedman, porque las estimaciones no son independientes.

## Salidas en `results/`

| Archivo | Contenido |
|---|---|
| `cv_folds.csv` | Métricas por pliegue (450 filas) y mejores hiperparámetros |
| `cv_summary.csv` | Media y desviación estándar en validación cruzada |
| `test_results.csv` | Métricas y matriz de confusión en prueba |
| `ranking.csv` | Rangos y posición final por validación cruzada |
| `positions_cv_vs_test.csv` | Rangos y posiciones en validación cruzada y en prueba (RQ3); `position_change` = posición CV menos posición en prueba (negativo: empeora en prueba) |
| `pairwise_vs_best.csv` | 24 comparaciones por pares con valores p de Holm (RQ2, RQ4) |
| `importance.csv` | Importancia por permutación y SHAP (RQ1) |
| `matriz_algoritmo_estrategia.csv` | Matriz algoritmo × estrategia, validación cruzada y prueba (RQ2) |
| `resumen_por_algoritmo.csv` | Promedios por algoritmo y para Boosting (RQ2) |
| `tabla_resultados.csv` | Tabla consolidada: media (DE) en validación cruzada y valor en prueba |
| `analysis.json` | Configuración seleccionada, hiperparámetros y versiones |
| `env.json` | Versiones, semilla y tiempo de ejecución |
| `X_*.csv`, `y_*.csv` | Particiones de entrenamiento y prueba |

Para redactar resultados, ver `NOTAS_PARA_RESULTADOS.md`.

## Uso responsable

Con fines de investigación. El modelo no debe usarse en decisiones clínicas.
