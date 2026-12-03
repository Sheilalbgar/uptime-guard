# Memoria · Uptime Guard

**Predicción de fallos de discos duros a 30 días en un centro de datos**

---

## 1. El problema

Un centro de datos funciona con miles de discos duros, y cada mes algunos se estropean. Si un disco falla por sorpresa, hay que recuperar datos, mover cargas de trabajo y, en el peor caso, se para un servicio. Según el *Annual Outage Analysis 2026* del Uptime Institute, el 57 % de los operadores dice que su última caída importante costó más de 100.000 $, y uno de cada cinco habla de más de un millón.

La pregunta del proyecto es sencilla: **¿qué discos van a fallar en los próximos 30 días?** Si el equipo de operaciones lo sabe con antelación, puede cambiarlos de forma planificada, que es mucho más barato que hacerlo tras una avería.

- **Variable objetivo:** `falla_30d` (1 = el disco falla en los próximos 30 días; 0 = no).
- **Tipo de problema:** clasificación binaria con clases desbalanceadas.
- **Resultado que entrego:** una puntuación de riesgo de fallo por disco (de 0 a 1) y un semáforo de acción: 🔴 sustituir, 🟠 vigilar y 🟢 OK.

## 2. Elección de la métrica

El error más caro es el **falso negativo**: el modelo dice «sano» y el disco falla. El falso positivo, revisar o cambiar un disco que estaba bien, cuesta bastante menos. Por eso me fijo sobre todo en el **recall** de la clase 1, sin perder de vista la **precisión** para no saturar al equipo con falsas alarmas.

La accuracy no sirve: decir siempre «sano» acierta el 89 % y no detecta ni un fallo. Para comparar modelos uso la **PR-AUC** (`average_precision`), que resume precisión y recall sin depender del umbral y es la recomendada cuando la clase positiva es rara.

Como las dos acciones tienen costes distintos, el modelo tiene **dos umbrales**. **Vigilar** es barato, así que ahí prima el recall. **Sustituir** cuesta dinero, así que ahí prima la precisión.

## 3. Datos y unión de fuentes

Los datos son de **Backblaze Drive Stats**, que publica cada trimestre el estado diario de unos 340.000 discos de sus centros de datos, con sus atributos SMART (contadores internos de errores, horas de uso, temperatura…).

Elegí 9 fechas de referencia, una por semana entre el 1 de enero y el 26 de febrero de 2026. No hay fechas en marzo porque cada fecha necesita 30 días completos por delante para saber si el disco falla: la del 26 de febrero mira hasta el 28 de marzo, el último margen que cabe en el trimestre. Así, los fallos de marzo sí se usan, como target de las fechas de febrero.

Para cada fecha uno tres fuentes por número de serie y fecha:

1. **La foto del día:** el estado de cada disco.
2. **La tabla de fallos del trimestre**, de la que sale el target: si el disco falla en los 30 días siguientes, vale 1.
3. **Las lecturas del mismo disco 7, 14 y 30 días antes**, para medir si empeora. Diciembre de 2025 aporta este historial para las primeras fechas.

Me quedo con todos los discos que fallan en los 30 días siguientes y con una muestra al azar de sanos (semilla 42), hasta llegar a **25.993 filas y 123 columnas**: 2.764 filas que fallan, de 902 discos distintos. Aparte guardo la foto del **1 de abril de 2026** (4.411 discos, ninguno de la muestra de enero y febrero; 4.402 tras la limpieza, con 467 fallos) como prueba final.

Los datos no contienen información personal: solo números de serie y lecturas técnicas de los discos. Backblaze permite usarlos citando la fuente.

## 4. Preparación y análisis exploratorio

**Lo primero fue separar train y test, antes de mirar nada.** Cada fila es un disco en una fecha, y un mismo disco puede aparecer en varias (23.381 discos distintos en 25.993 filas; 1.455 salen en más de una fecha). Por eso reparto discos y no filas: el 80 % a train y el 20 % a test, con la misma proporción de discos que fallan. Ningún disco está en los dos conjuntos.

Todas las decisiones de limpieza las tomé **solo con train**:

- **Missings:** cada fabricante mide los atributos SMART que quiere. Elimino los que tienen más del 50 % de huecos en train (183, 184, 187, 188, 189, 190, 241 y 242). Por ejemplo, el 187 y el 188 solo los mide Seagate; rellenarlos sería inventar datos de marcas que no los miden.
- **Feature engineering:** fabricante (sacado del modelo del disco), capacidad en TB, «disco nuevo» (sin lectura de hace 30 días) y **31 tendencias**: cuánto ha subido cada contador en 7, 14 y 30 días. Un disco con 10 sectores dañados que lleva meses igual es menos preocupante que uno que tenía 0 hace una semana: lo que avisa del fallo es que el daño crezca.
- A test (el 20 % de los discos, separado al principio) y a abril (la prueba final, un mes posterior) les aplico exactamente las mismas transformaciones, ya decididas con train: no uso sus datos para decidir nada.

Lo más relevante del análisis exploratorio:

- **El target está desbalanceado:** 89 % de sanos y 11 % de fallos. En la flota real fallan unos 0,9 de cada 1.000 discos al mes; la muestra tiene más fallos a propósito para que el modelo aprenda.
- **Los contadores de sectores dañados separan muchísimo** (Mann-Whitney, p < 0,001). El 51 % de los discos que fallan tiene sectores pendientes, frente al 2 % de los sanos. Las horas de uso también son significativas, pero separan poco: que algo sea significativo no quiere decir que sea importante para predecir.
- **Pearson y Spearman cuentan cosas distintas** con estos contadores tan asimétricos. Los atributos 192 y 193 dan 0,999 con Pearson y 0,11 con Spearman: el primero se deja arrastrar por unos pocos valores extremos. Ningún par de variables pasa de 0,9 con Spearman.
- **El fabricante está relacionado con el fallo** (chi², p < 0,001): HGST falla un 20 % y WDC un 6,5 %. Pero correlación no es causalidad: los HGST son los discos más viejos de la flota.

Preparé tres conjuntos de variables para comparar después cuál funciona mejor: todas las candidatas (46), sin las que casi nunca cambian o apenas distinguen a los discos que fallan (28) y un conjunto reducido que además quita las que repiten información de otra (15). En la validación cruzada empataron, así que me quedé con el de 15: igual de bueno y más sencillo.

## 5. Modelado

### Preprocesado

Todo va dentro de un `Pipeline` con `ColumnTransformer`: la mediana en los valores faltantes, log(1 + x) en las variables muy asimétricas, escalado solo para los modelos que lo necesitan (regresión logística, KNN y SVM) y One-Hot para el fabricante y el centro de datos, que son categóricas sin orden. Al estar dentro del pipeline, la mediana y el escalado se calculan solo con la parte de entrenamiento de cada pliegue.

### Validación

Uso `StratifiedGroupKFold` con 5 pliegues: cada pliegue mantiene la proporción de fallos y **nunca reparte las filas de un mismo disco entre dos pliegues**. Si no, el modelo se examinaría con discos que ya conoce.

### Referencias de partida (baseline)

- Decir siempre «sano»: 89 % de accuracy y 0 fallos detectados.
- **La regla de un técnico** (avisar si el disco tiene algún sector dañado): detecta el 66 % de los fallos con un 57 % de avisos acertados. Esa es la marca que hay que superar.

### Comparativa de modelos

Probé ocho modelos supervisados y uno combinado con PCA, todos con los mismos pliegues y **cada uno con su propio `GridSearchCV`**: una rejilla pequeña por modelo (de 4 a 18 combinaciones), con el tratamiento del desbalanceo (`class_weight`, `scale_pos_weight` o `auto_class_weights`) como un hiperparámetro más. Así comparo la mejor versión de cada modelo y no una configuración elegida a mano.

| Modelo | PR-AUC (CV), mejor combinación |
|---|---|
| **Random Forest** | **0,725** |
| CatBoost | 0,723 |
| LightGBM | 0,719 |
| XGBoost | 0,714 |
| PCA + Random Forest | 0,712 |
| Árbol de decisión | 0,680 |
| Regresión logística L1 | 0,676 |
| KNN | 0,667 |
| SVM | 0,654 |

Ajustar cada modelo cambia la comparación: con parámetros fijos, XGBoost se quedaba en 0,657, el árbol en 0,630 y SVM en 0,545. La variación entre pliegues (±0,04) es mayor que las diferencias entre los primeros, pero mide sobre todo que unos pliegues son más difíciles que otros para todos los modelos. Por eso los comparé **pliegue a pliegue con un t-test pareado**. Random Forest supera a la regresión logística en los 5 pliegues (p = 0,003) y empata con CatBoost (p = 0,63) y LightGBM (p = 0,12).

**Elegí Random Forest.** Rinde igual que los mejores boosting y, siguiendo el principio de parsimonia, a igual rendimiento elijo el más simple: buena precisión, pocos hiperparámetros y más fácil de explicar. Con sus mejores hiperparámetros, los tres conjuntos de variables quedan a 0,01 como mucho entre sí (46 variables: 0,735; reducido: 0,725), menos que la variación entre pliegues, así que me quedo con el **reducido (15 variables)**.

### Ajuste de hiperparámetros

Repito en detalle la búsqueda del modelo elegido con `GridSearchCV`, evaluando tres métricas a la vez (PR-AUC, recall y precisión) y seleccionando por PR-AUC (`refit`). También registro la puntuación en entrenamiento para vigilar el sobreajuste. La mejor combinación es un Random Forest de 300 árboles, con profundidad máxima 12, al menos 5 muestras por hoja y sin pesos de clase: PR-AUC de 0,725 en validación cruzada (0,85 en entrenamiento). Sin límite de profundidad, la puntuación en entrenamiento sube a 0,92, pero la de validación baja ligeramente (0,718), señal de sobreajuste.

### Desbalanceo

Comparé cuatro opciones: no hacer nada, `class_weight`, SMOTE y undersampling (las dos últimas dentro del pipeline de imblearn). Las tres técnicas suben el recall con el umbral 0,5, pero **bajan la PR-AUC**: ordenan peor los discos por riesgo. Por eso no balanceo los datos y trato el desbalanceo con el umbral de decisión.

### ¿Hacían falta más filas?

Elegí 9 fechas semanales para reunir el mayor número posible de fallos del trimestre (2.764 filas que fallan). La curva de aprendizaje lo confirma: sube de 0,692 con 3.300 filas a 0,726 con 16.600, así que más datos sí mejoran el modelo.

### No supervisado

- **PCA:** hacen falta 11 componentes de 26 para explicar el 90 % de la varianza. En dos dimensiones, los discos que fallan se concentran en una zona aunque el PCA no sabe cuáles son.
- **KMeans:** la silueta más alta es la de k = 2, pero me quedo con k = 4 porque los grupos se interpretan mejor. Aparece un grupo de 786 discos con muchos sectores pendientes en el que falla el 91 %. KMeans encuentra el deterioro sin ver el target.

## 6. Umbrales y evaluación

Los umbrales los elegí con predicciones de validación cruzada, sin tocar el test:

- **Vigilar (0,20):** el umbral más alto que todavía detecta al menos el 70 % de los fallos.
- **Sustituir (0,55):** el más bajo con al menos un 85 % de alarmas reales.

Después evalué **una sola vez en test** (5.163 filas de discos que el modelo no había visto):

| | Regla del técnico | Uptime Guard (test) | Uptime Guard (abril) |
|---|---|---|---|
| Fallos detectados, umbral vigilar | 66 % | **71 %** (IC 95 %: 67-74 %) | **76 %** |
| Alarmas reales, umbral sustituir | 57 % | **86 %** (IC 95 %: 82-90 %) | **86 %** |
| Fallos detectados, umbral sustituir | — | **55 %** (IC 95 %: 51-59 %) | — |
| PR-AUC | — | 0,725 | 0,763 |
| Alarmas reales de sustituir **a prevalencia real** | — | **4,7 %** | **4,4 %** |
| PR-AUC **a prevalencia real** (azar = 0,0009) | — | **0,071** | **0,175** |

Cada cifra corresponde a un umbral: el 71 % es el recall de vigilar, el 86 % la precisión de sustituir y el 55 % el recall de sustituir, que es el que uso en el cálculo del ahorro porque solo se cambian los discos en rojo. Los resultados de abril se calculan sobre las 4.402 filas tras la limpieza. La PR-AUC en test coincide con la de validación cruzada, así que la validación agrupada estimaba bien. Los intervalos son de bootstrap (1.000 remuestreos), e incluso en su peor extremo el modelo supera a la regla del técnico. En abril, un mes posterior con discos nuevos, el resultado es igual o mejor: **el modelo generaliza al futuro**.

**¿Y en una flota real?** La muestra tiene un 10,6 % de fallos y una flota real un 0,09 %. Eso no cambia el recall ni la tasa de falsas alarmas, pero sí la precisión y el PR-AUC, así que los recalculo a la prevalencia real (precisión = recall · π / (recall · π + tasa de falsas alarmas · (1 − π)); PR-AUC con los discos sanos ponderados). Con el umbral de sustituir, la precisión pasa del 86 % al **4,7 %** en test (4,4 % en abril): por cada 1.000 discos al mes saltan unas 10 alarmas y unos 0,5 son fallos reales. Sigue siendo unas 50 veces mejor que el azar. También recalibro las probabilidades con la corrección por cambio de prevalencia (Elkan, 2001; Saerens et al., 2002). Es válida porque el modelo está bien calibrado en la muestra (probabilidad media 0,101 frente a 0,106 de fallos); en abril, la probabilidad media recalibrada sale 0,0008, casi igual que la real (0,0009). El umbral de sustituir equivale a un 0,9 % de probabilidad real de fallar en 30 días, unas 10 veces la de un disco medio. **Conclusión:** «sustituir» significa «revisar primero», no «va a fallar seguro»; por eso el ahorro cuenta un coste por revisar cada alarma.

**¿En qué se fija?** Según la permutation importance en test, las variables más importantes son los sectores pendientes (SMART 197), el aumento de los sectores reasignados en los últimos 30 días y su valor actual (SMART 5). Tiene sentido físico: la superficie del disco se va dañando antes del fallo. Que una variable sea importante no la convierte en causa.

**¿Dónde falla?** El 89 % de los fallos no detectados (falsos negativos) no mostraba ninguna señal en los contadores de sectores: son fallos repentinos que ningún modelo basado en estos datos puede anticipar; para ellos siguen siendo necesarios el RAID y las copias de seguridad. Por fabricante, acierta más en HGST (91 %) y menos en Toshiba (62 %).

## 7. Valor para el negocio

En lugar de un ROI completo, que necesitaría el coste de implantación, calculo el ahorro neto: los costes de avería que se evitan menos lo que cuesta verificar las falsas alarmas.

Con costes supuestos (5.000 € por fallo sorpresa, 300 € por cambio planificado y 50 € por falsa alarma, que es verificar con un diagnóstico un disco marcado que resulta estar sano; solo se cambia si se confirma) y la proporción real de fallos, esto es lo que ocurre en un mes en una flota como la de Backblaze, con 340.000 discos:

| Paso | En un mes | Dinero |
|---|---|---|
| Discos que van a fallar | unos **306** | — |
| Fallos que el modelo anticipa (55 %, recall con el umbral de sustituir) | unos **168** | — |
| Coste evitado: cada uno se cambia por 300 € en vez de costar 5.000 € | 168 × 4.700 € | **+ 789.000 €** |
| Falsas alarmas: discos sanos que se verifican sin necesidad | unos **3.370** | 3.370 × 50 € = **− 169.000 €** |
| **Ahorro neto** | | **≈ 620.000 € al mes · 7,4 M€ al año** |

¿Y si un fallo por sorpresa cuesta más o menos? El ahorro cambia mucho:

| Si un fallo sorpresa cuesta… | Ahorro neto al año (340.000 discos) |
|---|---|
| 1.000 € | ❌ pérdidas (−0,6 M€): las falsas alarmas cuestan más de lo que se ahorra |
| ~1.300 € | ⚖️ ni se ahorra ni se pierde |
| 2.000 € | ✅ 1,4 M€ |
| **5.000 € (supuesto)** | ✅ **7,4 M€** |
| 10.000 € | ✅ 17,5 M€ |
| 20.000 € | ✅ 37,6 M€ |

El ahorro no está en el hardware (un disco nuevo cuesta unos 300 €), sino en evitar la avería por sorpresa: recuperar datos, horas de técnicos y servicio degradado. Un solo disco rara vez para el servicio, porque hay redundancia, pero si falla otro mientras se reconstruye el primero puede haber pérdida de datos o una caída. Según el Uptime Institute, el 57 % de los operadores dice que su última caída importante costó más de 100.000 $. Anticipar los fallos reduce ese riesgo.

Compensa a partir de unos 1.300 € por fallo, y cuanto más caro es un fallo, más rentable resulta. Como el coste real cambia de una empresa a otra, los umbrales están en `models/config_modelo.json` y se pueden ajustar sin reentrenar.

La **app de Streamlit** acerca el modelo a un usuario no técnico. Se sube un CSV con varios discos y devuelve el semáforo de cada uno, o se revisa un disco concreto con un formulario. En los dos casos se introducen las lecturas SMART originales (hoy, hace 7 y hace 30 días) y la app calcula las variables con la misma función que el entrenamiento, para no construir filas que el modelo nunca ha visto. Antes de predecir, valida que las lecturas sean posibles: los contadores acumulados (sectores reasignados, horas, encendidos, ciclos del cabezal) no pueden bajar con el tiempo. En abril, solo 23 de 4.411 discos (0,5 %) no pasan la validación: 15 con un contador que baja (normalmente porque se ha reiniciado) y 8 sin ninguna lectura.

## 8. Limitaciones y próximos pasos

**Limitaciones**

- Los fallos repentinos, sin señal previa, no se pueden predecir con datos SMART.
- La muestra tiene un 11 % de fallos y la flota real un 0,09 %. En producción la precisión de sustituir baja a un 5 % aproximadamente (sección 6); por eso el ahorro neto se calcula con la proporción real y la app muestra la probabilidad recalibrada. La corrección por prevalencia supone que la proporción real (0,9 por 1.000 al mes) es estable; si cambia, basta con actualizarla en `models/config_modelo.json`.
- Los costes usados para calcular el ahorro son supuestos, no datos de Backblaze.
- El periodo es corto (enero y febrero para entrenar, abril para la prueba final), y el rendimiento cambia según el fabricante.
- La lista de variables asimétricas y el conjunto reducido se eligieron con todo train y no dentro de cada pliegue. El efecto es mínimo, pero lo dejo anotado.

**Próximos pasos**

- Probar en mayo y junio de 2026 para seguir el rendimiento mes a mes.
- Añadir variables de temperatura y carga de trabajo, si el centro de datos las tiene.
- Validar la calibración con una muestra aleatoria de la flota completa (sin submuestrear los sanos).
- Ajustar los umbrales con los costes reales de la empresa y reentrenar cada trimestre con los datos nuevos que publica Backblaze.

## 9. Referencias

- Backblaze. *Hard Drive Data and Stats* (Drive Stats). https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
- Uptime Institute (2026). *Annual Outage Analysis 2026*. https://intelligence.uptimeinstitute.com/resource/annual-outage-analysis-2026
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830. Documentación: https://scikit-learn.org (3.4 *Metrics and scoring*).
- Lemaître, G., Nogueira, F. y Aridas, C. K. (2017). *Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning*. Journal of Machine Learning Research, 18(17), 1-5.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
- Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. IJCAI.
- Saerens, M., Latinne, P. y Decaestecker, C. (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure*. Neural Computation, 14(1), 21-41.
- Streamlit. Documentación: https://docs.streamlit.io
- Funciones de visualización del curso (`bootcampviztools.py`).
