# Uptime Guard · ¿Qué discos van a fallar en los próximos 30 días?

Modelo de Machine Learning que asigna a cada disco duro de un centro de datos una puntuación de riesgo de fallo en los próximos 30 días y la convierte en un semáforo de acción: **🔴 sustituir · 🟠 vigilar · 🟢 OK**.

![App de Streamlit: semáforo con el CSV de ejemplo](docs/img/app_csv.png)

**En producción:** este modelo está desplegado como API REST en un proyecto en equipo, [uptime-guard-api](https://github.com/Sheilalbgar/uptime-guard-api) (Flask, Render y tests automáticos con GitHub Actions).

## Resultados en una línea

| | Regla de un técnico* | **Uptime Guard** (test) | **Uptime Guard** (abril, mes nunca visto) |
|---|---|---|---|
| Fallos detectados (recall, umbral vigilar) | 66 % | **71 %** (IC 95 %: 67-74 %) | **76 %** |
| Alarmas de sustituir que son fallos reales (precisión) | 57 % | **86 %** (IC 95 %: 82-90 %) | **86 %** |
| Fallos detectados (recall, umbral sustituir) | — | **55 %** (IC 95 %: 51-59 %) | — |
| PR-AUC | — | **0,725** | 0,763 |
| *A prevalencia real (0,9 fallos por 1.000 discos al mes):* | | | |
| Alarmas de sustituir que serían fallos reales | — | **4,7 %** (IC 95 %: 3,6-6,5 %; 52 veces el azar) | **4,4 %** |
| PR-AUC (azar = 0,0009) | — | **0,071** | **0,175** |

\* Avisar si el disco tiene algún sector dañado (SMART 5, 197 o 198 mayor que 0), medido en train. Abril se evalúa sobre 4.402 filas (467 fallos). El 55 % es el que se usa en el cálculo del ahorro: solo se cambian los discos en rojo. Las dos últimas filas recalculan precisión y PR-AUC a la proporción real de fallos de una flota (la muestra tiene un 10,6 % para que el modelo aprenda): por cada 1.000 discos al mes, el umbral de sustituir da unas 10 alarmas, de las que 0,5 son fallos reales. Por eso «sustituir» significa «revisar primero»: está entre el 1 % de discos con más riesgo.

Con costes supuestos de 5.000 € por fallo sorpresa, 300 € por cambio planificado y 50 € por verificar una falsa alarma, el ahorro neto es de unos 1.800 € al mes por cada 1.000 discos: en una flota como la de Backblaze (340.000 discos), unos 7,4 M€ al año. Compensa a partir de unos 1.300 € por fallo sorpresa.

## Objetivo

Que el equipo de operaciones sepa qué discos tienen un riesgo alto de fallar pronto, para cambiarlos antes de que provoquen una avería.

- **Variable objetivo:** `falla_30d` (1 = el disco falla en los próximos 30 días, 0 = no falla).
- **Tipo de problema:** clasificación binaria con clases desbalanceadas (11 % de fallos en la muestra).
- **Métrica:** PR-AUC para comparar modelos; recall para el umbral de vigilar (detectar el máximo de fallos) y precisión para el de sustituir (no cambiar discos sanos). La accuracy no sirve: decir siempre «sano» acierta el 89 %.

## Datos

- **Fuente:** [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data). Estado diario (atributos SMART) de unos 340.000 discos de los centros de datos de Backblaze.
- **Periodo:** 9 fechas de referencia semanales, del 1 de enero al 26 de febrero de 2026. Diciembre de 2025 solo se usa como historial, y la foto del 1 de abril de 2026 es la prueba final.
- **Unión de fuentes:** foto del día + tabla de fallos (target) + lecturas del mismo disco de 7, 14 y 30 días antes, unidas por número de serie y fecha.
- **Tamaño:** 25.993 filas × 123 columnas (2.764 filas que fallan, de 902 discos distintos). Prueba de abril: 4.411 discos (4.402 tras la limpieza, con 467 fallos).
- **Condiciones de uso:** Backblaze permite usar los datos citándolos como fuente; no se pueden vender los datos en sí.
- **Datos sensibles:** ninguno. Solo hay números de serie y lecturas técnicas de discos, nada personal.

Los zips originales (más de 3 GB) no están en el repositorio. Se descargan de la web de Backblaze y se leen con el notebook `01_Fuentes`.

## Método

1. **Split por disco antes de mirar los datos:** 80 % train / 20 % test, estratificado y con semilla 42. Un mismo disco aparece en varias fechas, así que cada disco va entero a train o a test.
2. **Limpieza decidida solo con train:** fuera los atributos SMART con más del 50 % de missings (solo los mide algún fabricante); medianas y escalado dentro del pipeline.
3. **Feature engineering:** fabricante, capacidad en TB, disco nuevo y 31 tendencias (cuánto ha subido cada contador en 7, 14 y 30 días).
4. **Validación cruzada agrupada por disco:** `StratifiedGroupKFold` con 5 pliegues.
5. **Modelos:** regresión logística L1, KNN, SVM, árbol de decisión, Random Forest, XGBoost, LightGBM, CatBoost y PCA + Random Forest, todos con `Pipeline` + `ColumnTransformer` y **cada uno con su propio `GridSearchCV`** (rejilla pequeña, incluido el tratamiento del desbalanceo). No supervisado: PCA y KMeans.
6. **Elección:** Random Forest (PR-AUC 0,725). Empata con CatBoost (0,723) y LightGBM (0,719) en el t-test pareado por pliegue (p = 0,63 y 0,12) y supera a la regresión logística (p = 0,003); por el principio de parsimonia, elijo el más simple de ajustar y de explicar.
7. **GridSearchCV multimétrica:** 300 árboles, `max_depth` 12, `min_samples_leaf` 5 y sin pesos de clase. PR-AUC 0,725 en validación cruzada.
8. **Desbalanceo:** probé `class_weight`, SMOTE y undersampling. Los tres bajan la PR-AUC, así que lo trato con el umbral de decisión.
9. **Umbrales con validación cruzada (sin tocar test):** vigilar = 0,20 (detecta al menos el 70 % de los fallos); sustituir = 0,55 (al menos el 85 % de alarmas reales).
10. **Evaluación una sola vez en test**, intervalos bootstrap, permutation importance y prueba final en abril.

![Comparativa de modelos](docs/img/comparativa_modelos.png)

## Qué mira el modelo

Las variables más importantes para el modelo son los **sectores pendientes** (SMART 197), el aumento de los **sectores reasignados** en los últimos 30 días y su valor actual (SMART 5). Las tres indican daño en la superficie del disco, que suele ir apareciendo antes del fallo.

![Permutation importance](docs/img/importancia_variables.png)

## Limitaciones

- **Fallos sin aviso previo:** el 89 % de los fallos no detectados (falsos negativos) no mostraba ninguna señal en los contadores de sectores antes de fallar. Son fallos repentinos que ningún modelo basado en estos datos puede anticipar; para ellos siguen siendo necesarios el RAID y las copias de seguridad.
- **Muestra con más fallos que la realidad:** la muestra tiene un 11 % de fallos para que el modelo aprenda, pero en la flota real fallan unos 0,9 de cada 1.000 discos al mes. En producción la precisión de sustituir baja del 86 % a un 5 % aproximadamente, aunque sigue siendo unas 50 veces mejor que el azar. Por eso el ahorro neto se calcula con la proporción real, y la app muestra, además de la puntuación de riesgo, la **probabilidad recalibrada a la flota real** (corrección por cambio de prevalencia; las probabilidades del modelo están bien calibradas en la muestra: media predicha 0,101 frente a 0,106 de fallos).
- **Costes supuestos:** 5.000 € por fallo sorpresa, 300 € por cambio planificado y 50 € por verificar una falsa alarma. Los umbrales están en `models/config_modelo.json` para ajustarlos a los costes de cada empresa.
- **Periodo corto:** enero-febrero de 2026 para entrenar y abril para la prueba final. El rendimiento cambia por fabricante: mejor en HGST (91 % de recall), peor en Toshiba (62 %).

## Instalación

Python 3.14.7. Desde la raíz del proyecto, en PowerShell:

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Ejecución

- **Notebooks**, en orden: `01_Fuentes` (necesita los zips de Backblaze) → `02_LimpiezaEDA` → `03_Entrenamiento_Evaluacion`.
  Antes de ejecutar `01_Fuentes`, descarga de la web de Backblaze los zips de Q4 2025, Q1 2026 y Q2 2026 y guárdalos en la carpeta `data/raw/zips/` del proyecto (la ruta ya está configurada en el notebook y los zips no se suben a GitHub).
- **Scripts**, desde la raíz del proyecto:
  ```
  python src/data_processing.py
  python src/training.py
  python src/evaluation.py
  ```
- **App:**
  ```
  streamlit run app_streamlit/app.py
  ```
  Tiene dos pestañas: subir un CSV con varios discos (o usar el de ejemplo) y revisar un disco con un formulario.
  En las dos se introducen las **lecturas SMART originales** (hoy, hace 7 y hace 30 días). La app calcula las tendencias con la **misma función que el entrenamiento** (`crear_variables` / `calcular_tendencias` en `src/data_processing.py`) y comprueba que las lecturas sean posibles (por ejemplo, un contador acumulado como los sectores reasignados no puede bajar). Los discos con datos incoherentes no se predicen y se marcan como tales.
  Vídeo de la demo (1 minuto): [docs/demo_app.mp4](docs/demo_app.mp4)

## Estructura

```
uptime-guard/
├── app_streamlit/       app.py, requirements.txt, CSV de ejemplo y valores típicos
├── data/
│   ├── raw/             fuentes extraídas de los zips de Backblaze
│   ├── processed/       dataset unido y limpio, conjuntos de variables
│   ├── train/           train.csv
│   └── test/            test.csv y test_abril.csv
├── docs/
│   ├── img/             figuras y capturas de la app
│   ├── negocio.pptx     presentación de negocio
│   ├── ds.pptx          presentación técnica
│   └── memoria.md
├── models/              final_model.pkl (Random Forest), trained_model_1/2.pkl, config_modelo.json
├── notebooks/           01_Fuentes, 02_LimpiezaEDA, 03_Entrenamiento_Evaluacion
├── src/                 data_processing.py, training.py, evaluation.py
├── requirements.txt
└── README.md
```

## Mejoras tras la revisión técnica (v2.0)

Después de la revisión del proyecto (versión entregada: [v1.0](https://github.com/Sheilalbgar/uptime-guard/releases/tag/v1.0)), apliqué estas mejoras, cada una en su issue y su pull request:

- **Todos los modelos optimizados con `GridSearchCV`** antes de compararlos, no con parámetros fijos. Random Forest sigue siendo el elegido (#3).
- **Métricas recalibradas a la prevalencia real** de una flota (0,9 fallos por 1.000 discos al mes), además de las de la muestra, y probabilidades recalibradas en la app (#5).
- **La app calcula las variables con la misma función que el entrenamiento**, a partir de las lecturas SMART originales, y valida que los datos sean coherentes (#4).
- **Rutas relativas** y carpeta `data/raw/zips/` para los datos originales (#2).
- **`requirements.txt`** generado en un entorno virtual limpio, solo con las librerías del proyecto (#1).

## In short (English)

Uptime Guard predicts which hard drives in a data center will fail within the next 30 days, using Backblaze Drive Stats (SMART data, Q1 2026). A Random Forest, validated with disk-grouped cross-validation, catches 71 % of failures at the "watch" threshold on the test set (76 % on an unseen month, April 2026), and 86 % of its "replace" alerts are real failures in both. At the real fleet failure rate (0.9 per 1,000 drives a month) that precision drops to about 5 %, still about 50 times better than chance; the app also shows the probability recalibrated to the real prevalence. A Streamlit app turns the risk scores into a traffic light for the operations team. The model is also served as a REST API in a team project: [uptime-guard-api](https://github.com/Sheilalbgar/uptime-guard-api) (Flask, Render, GitHub Actions).

---

**Sheila Albarrán García** · [GitHub](https://github.com/Sheilalbgar)

Datos: Backblaze Drive Stats.
