# Progreso del proyecto

Este registro se actualiza a medida que avanzan los pasos de implementación del [plan](PLAN.md).

### Registro de cada cambio

Cada cambio del predictor debe quedar anotado aquí al terminarlo. Registra qué se añadió o retiró, qué modelo sirvió de referencia, las fechas y filas evaluadas, el criterio de selección y los valores anteriores y nuevos de **AUC-ROC, AP, precisión, recall y F1**. Incluye la diferencia y enlaza las predicciones o el informe. Si cambia el periodo, las filas o el umbral, indica cuál cambió. Para aislar el efecto de una variable, compara con las mismas filas y configuración cuando sea posible.

Un cambio de datos o de visualización también se registra, con su alcance y las métricas que quedan pendientes de medir. Cuando haya predicciones guardadas, recupera las métricas históricas que falten sin volver a seleccionar el modelo. Los resultados de enero–junio y julio–diciembre de 2025 se comparan dentro de cada periodo.

## Paso 1. Revisión de los datos del piloto

**Completado.** Revisé los dos CSV originales con una comprobación puntual en Python.

- [articles.csv](data/raw/articles.csv) contiene 40 artículos, 20 de deporte y 20 de ciencia y tecnología. Comprobé que los identificadores de página y de Wikidata son únicos y que todos los artículos tienen metadatos completos.
- [pageviews.csv](data/raw/pageviews.csv) contiene 43.840 registros, con 1.096 días por artículo del 1 de enero de 2023 al 31 de diciembre de 2025. Las series están ordenadas por fecha, todos los recuentos de visitas son enteros positivos y hay cero duplicados, días ausentes y fechas fuera del periodo. Ambas tablas contienen el mismo conjunto de artículos.

## Paso 2. Referencia histórica diaria

**Completado.** Implementé [build_peak_reference.py](scripts/build_peak_reference.py) y generé [peak_reference.csv](data/processed/peak_reference.csv). El CSV contiene una fila por artículo y fecha con las columnas `page_id`, `date`, `views`, `median_30` e `iqr_30`.

Para cada fecha, calculé la mediana y el IQR sobre las visitas originales de los 30 días naturales anteriores. Por ejemplo, para el 31 de enero se usan las visitas del 1 al 30 de enero. El IQR es la diferencia entre los percentiles 75 y 25, calculados mediante interpolación lineal. Estas dos cifras servirán para calcular el umbral diario de cada artículo en el paso 3. El horizonte de predicción abarca los siete días siguientes a la fecha de emisión.

Verifiqué las 43.840 filas. Hay 42.640 referencias completas y 1.200 con ambos campos vacíos, correspondientes a los primeros 30 días de cada artículo. También comprobé con una serie de prueba que ambos campos quedan vacíos cuando falta algún día en la ventana.

Este comando regenera la referencia desde la raíz del proyecto.

```bash
python scripts/build_peak_reference.py
```

## Paso 3. Días altos e inicios de episodios

**Completado.** Para el piloto queda fijado el umbral diario del plan, `max(2 × mediana, mediana + 3 × IQR)`. Un día es alto si sus visitas superan estrictamente su umbral. Agrupé los días altos consecutivos de cada artículo sin cortes por semana, mes o año. En la tabla diaria, `peak_start` vale `1` si el día es alto y el día natural anterior tiene un estado conocido y no fue alto. Vale `0` en los días normales y en las continuaciones. Queda vacío cuando falta la referencia del día o cuando el día es alto y se desconoce el estado del día anterior.

- [peak_days.csv](data/processed/peak_days.csv) contiene 43.840 filas con las visitas, el umbral, `is_high` y `peak_start`. Hay 1.691 días altos y 1.201 valores desconocidos de `peak_start`. Estos corresponden a los primeros 30 días por artículo y al 31 de enero de 2023 de *Heysel Stadium disaster*, que fue alto con el día anterior aún sin umbral.
- [peak_episodes.csv](data/processed/peak_episodes.csv) contiene 801 episodios con inicio confirmado y el último día alto observado. Por año de inicio hay 265 en 2023, 266 en 2024 y 270 en 2025.

### Revisión de 2024

Revisé seis artículos de ambos dominios con distintos niveles habituales de tráfico. Las gráficas muestran las visitas, el umbral diario y los inicios detectados. [Gráficas de 2024](reports/peak_review_2024/series.png)

- En *24 Hours of Le Mans*, el episodio del 12 al 17 de junio empieza con 10.358 visitas frente a un umbral de 8.842. En *Solar eclipse*, la subida principal de abril forma un episodio del 4 al 9.
- En *Mars 2020*, el artículo de menor tráfico habitual en 2024, la mediana diaria fue de 198 visitas y la menor observación fue de 128. El episodio del 26 al 31 de enero empezó con 1.498 visitas frente a un umbral de 404. En *Solar eclipse* también se detectó un caso ajustado el 28 de julio, con 5.307 visitas frente a un umbral de 5.302,25. La revisión respalda conservar los multiplicadores 2 y 3 sin añadir un mínimo absoluto para este piloto.
- De los 266 episodios de 2024, 180 corresponden a deporte y 86 a ciencia y tecnología. Los 40 artículos tuvieron al menos un episodio. Los cinco con más episodios sumaron 69, el 26 % del total. [Recuento por artículo](reports/peak_review_2024/episodes_by_article.csv)

Estos comandos regeneran los CSV y las gráficas. El segundo requiere Matplotlib.

```bash
python scripts/build_peak_episodes.py
python scripts/review_peak_episodes.py
```

## Paso 4. Etiqueta de inicio en los próximos siete días

**Completado.** Implementé [build_peak_labels.py](scripts/build_peak_labels.py) y generé [peak_labels.csv](data/processed/peak_labels.csv) a partir de `peak_days.csv`. Esta tabla intermedia contiene `page_id`, `date`, `target_start`, `target_end` y `peak_next_7d`. El dataset con predictores se construirá en el paso 5.

Para cada fecha de predicción `t`, la etiqueta vale `1` si empieza al menos un episodio entre `t+1` y `t+7`, ambos incluidos, y `0` si los siete días tienen un inicio conocido y ninguno es positivo. El día `t` queda fuera del horizonte. Se usan días naturales del mismo artículo, sin cortar las ventanas al cambiar de año.

Exigimos conocer los siete indicadores futuros: si falta alguna fecha o algún `peak_start`, la etiqueta queda vacía, incluso si otro día de la ventana contiene un inicio confirmado. Así mantenemos únicamente horizontes completos para el futuro entrenamiento y evitamos confundir datos ausentes con negativos. No se eliminan filas ni se asignan todavía a entrenamiento, validación o test.

- Filas totales: **43.840**.
- Etiquetas positivas: **5.271**.
- Etiquetas negativas: **37.128**.
- Etiquetas desconocidas: **1.441**, de las cuales 1.161 corresponden al inicio de 2023 sin referencia suficiente y 280 a los últimos siete días de 2025 de los 40 artículos.

Las cuatro pruebas de [test_peak_labels.py](tests/test_peak_labels.py) comprueban los límites del horizonte, los cambios de año, las fechas ausentes, los estados desconocidos, el final de las series, la separación entre artículos y el rechazo de duplicados o indicadores inválidos. Todas pasaron. Además, contrasté las 42.399 etiquetas conocidas con los inicios de `peak_episodes.csv`, y verifiqué la unicidad de las filas y las fechas de sus horizontes.

Estos comandos regeneran las etiquetas y ejecutan las pruebas desde la raíz del proyecto:

```bash
python scripts/build_peak_labels.py
python -m unittest discover -s tests -v
```

## Paso 5. Dataset con predictores históricos, calendario y metadatos

**Completado.** Implementé [build_peak_prediction_dataset.py](scripts/build_peak_prediction_dataset.py) y generé [peak_prediction_dataset.csv](data/processed/peak_prediction_dataset.csv), uniendo las etiquetas del paso 4 con las visitas originales y los metadatos.

El archivo contiene 43.840 filas y 25 columnas:

- Identificación, horizonte y etiqueta: `page_id`, `date`, `target_start`, `target_end`, `peak_next_7d`.
- Metadatos: `qid`, `title`, `domain`, `topic`, `topic_type`. Los tres primeros identificadores (`page_id`, `qid`, `title`) se reservan para identificar y unir artículos, no como predictores del modelo.
- Historial: `lag_1` a `lag_7`, donde `lag_1` es el día de predicción y `lag_7` seis días antes; `mean_3`, `mean_7` y `mean_30`, incluyendo el día de predicción.
- `trend_30`: pendiente por mínimos cuadrados sobre los últimos 30 valores de `ln(1 + visitas)`, ordenados cronológicamente.
- `volatility_iqr_30`: IQR de esos mismos valores logarítmicos, con percentiles de interpolación lineal.
- `peak_intensity_7`: `(1 + máximo entre t-6 y t) / (1 + mediana entre t-36 y t-7)`. Necesita 37 días consecutivos contando el día de predicción.
- Calendario: `forecast_day_of_week` utiliza lunes = 0 hasta domingo = 6; `target_week_of_year` es la semana ISO de `t+1`.

Cada variable usa días naturales del mismo artículo y únicamente visitas hasta `t`. Si falta alguna observación de su ventana, esa variable queda vacía. Se conservan todas las filas para auditar ausencias; en el paso 6 se seleccionarán las completas y se asignarán a los periodos temporales del plan. No se incorporan inicios futuros ni visitas futuras como predictores, y las categorías aún no se codifican.

Hay **42.120 filas con predictores y etiqueta completos**: 5.224 positivas y 36.896 negativas. Las 1.720 restantes no son utilizables tal como están: las primeras 36 fechas de cada artículo carecen de algún predictor (1.440 filas) y las últimas siete no tienen etiqueta completa (280 filas). Las 1.441 etiquetas desconocidas del paso 4 se solapan con esas ausencias. Estas cifras incluyen 2023; los tamaños definitivos de entrenamiento, validación y test se calcularán en el paso 6.

Pasaron las nueve pruebas de ambos pasos. Las nuevas pruebas comprueban las ventanas exactas, la pendiente y el IQR logarítmicos, el calendario al cambiar de año, las ausencias, la unión de metadatos y que modificar visitas futuras no altera los predictores. Además, verifiqué la unicidad y el total de filas y contrasté la pendiente y el IQR de las 42.120 filas completas con cálculos independientes. El CSV generado hereda los permisos de su directorio y tiene acceso para el usuario local.

```bash
python scripts/build_peak_prediction_dataset.py
python -m unittest discover -s tests -v
```

## Paso 6. Partición temporal y recuentos

**Completado.** Implementé [split_peak_dataset.py](scripts/split_peak_dataset.py). Selecciona filas con predictores, metadatos y etiqueta completos, y exige que todo el horizonte `t+1` a `t+7` esté dentro de un único periodo. Conserva las columnas y los valores originales, y ordena cada conjunto por fecha de predicción y artículo.

| Conjunto | Periodo objetivo | Fechas de predicción | Filas | Positivas | Negativas | Episodios | Episodios evaluables |
|---|---|---|---:|---:|---:|---:|---:|
| Entrenamiento | 2024 | 31/12/2023–24/12/2024 | 14.400 | 1.740 | 12.660 | 266 | 257 |
| Validación | Enero–junio de 2025 | 31/12/2024–23/06/2025 | 7.000 | 908 | 6.092 | 143 | 135 |
| Test | Julio–diciembre de 2025 | 30/06/2025–24/12/2025 | 7.120 | 821 | 6.299 | 127 | 117 |

Los tres conjuntos contienen los 40 artículos y alcanzan los tamaños máximos del plan. Un episodio se cuenta por su fecha de inicio dentro del periodo objetivo. Para considerarlo evaluable en las métricas de cobertura y antelación, las siete fechas de predicción entre `d-7` y `d-1` deben estar presentes para ese mismo artículo en el conjunto. Quedan fuera de esa evaluación 9, 8 y 10 episodios, respectivamente, por los bordes temporales.

Archivos generados:

- [peak_train.csv](data/processed/peak_train.csv), [peak_validation.csv](data/processed/peak_validation.csv) y [peak_test.csv](data/processed/peak_test.csv).
- [summary.csv](reports/peak_splits/summary.csv): recuentos globales y por dominio, fechas, filas positivas y negativas, y episodios totales, evaluables y excluidos.
- [peak_split_exclusions.csv](data/processed/peak_split_exclusions.csv): las 15.320 filas no asignadas, con un motivo de exclusión.

Los motivos se asignan de forma excluyente en este orden: `historical_only` para horizontes que terminan antes de 2024 (14.320 filas); `horizon_outside_period` para horizontes que cruzan un límite o salen de los periodos (1.000 filas); `incomplete_data` para filas dentro de un periodo que carezcan de variables, metadatos o etiqueta (ninguna en este piloto). Por esta prioridad, las filas incompletas de 2023 y del final de 2025 quedan contabilizadas en los dos primeros motivos.

Pasaron las 12 pruebas acumuladas, incluidas las nuevas comprobaciones de límites exactos, horizontes que cruzan periodos, filas incompletas, duplicados y elegibilidad de episodios. También comprobé que las 43.840 filas originales están contabilizadas una sola vez, que los valores se conservan y que no hay fechas objetivo compartidas entre conjuntos. Los CSV generados heredan los permisos del directorio.

```bash
python scripts/split_peak_dataset.py
python -m unittest discover -s tests -v
```

## Paso 7. Entrenamiento y selección en validación

**Completado.** Implementé [train_peak_models.py](scripts/train_peak_models.py). Entrené con las 14.400 filas de entrenamiento y comparé las configuraciones sobre las 7.000 filas de validación. El script solo lee `peak_train.csv` y `peak_validation.csv`; no utiliza el conjunto de test.

### Comparación realizada

Comparé 16 configuraciones: dos algoritmos, dos estrategias (global y local), dos opciones de variables (con y sin calendario) y dos configuraciones de hiperparámetros por algoritmo. Esto implica 24 clasificadores ajustados, porque cada configuración local entrena uno por dominio.

- Random Forest: 160 árboles, profundidad máxima 12, `max_features="sqrt"`, `class_weight="balanced_subsample"` y hojas de tamaño mínimo 5 o 20.
- HistGradientBoosting: 150 iteraciones, tasa de aprendizaje 0,08, y dos configuraciones: 15 hojas / mínimo 20 muestras / regularización L2 de 1; o 31 hojas / mínimo 40 muestras / regularización L2 de 3.
- Semilla 42. HistGradientBoosting utiliza `early_stopping=False` para evitar una partición interna aleatoria de la serie temporal.
- Las categorías se codifican con OneHotEncoder ajustado solo en entrenamiento y `handle_unknown="ignore"`. Los identificadores, fechas, horizontes y etiquetas quedan fuera de los predictores. En los modelos locales también se omite `domain`, que se usa para seleccionar el clasificador correspondiente.

Dentro de cada combinación de algoritmo y estrategia, seleccioné la configuración con mayor Average Precision (AP) conjunta de validación. Para la estrategia local se utiliza una misma configuración de hiperparámetros y calendario en ambos dominios, con clasificadores ajustados por separado. El umbral de alerta también es único para la estrategia local, elegido sobre las probabilidades reunidas de ambos dominios. Esto mantiene el mismo criterio de selección y alerta para las estrategias global y local.

El umbral maximiza F1 de validación usando la regla `probabilidad >= umbral`; en empates de F1 se prefiere el umbral mayor. Los empates de AP conservan el primer candidato de la rejilla, que prueba primero la opción sin calendario.

### Resultados de validación

| Algoritmo | Estrategia | Calendario | AUC-ROC | AP | Precisión | Recall | F1 | Umbral |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Random Forest | Global | No | 0,6981 | 0,2782 | 0,2678 | 0,5011 | 0,3491 | 0,439011 |
| Random Forest | Local | No | 0,6900 | 0,2555 | 0,2658 | 0,5000 | 0,3471 | 0,399665 |
| HistGradientBoosting | Global | No | 0,6785 | 0,2459 | 0,2435 | 0,4956 | 0,3266 | 0,138418 |
| HistGradientBoosting | Local | Sí | 0,6735 | 0,2517 | 0,2453 | 0,4934 | 0,3277 | 0,120819 |

El AUC-ROC se recuperó a partir de las puntuaciones de validación guardadas. [Predicciones de validación](reports/peak_validation/predictions.csv)

Random Forest sin calendario queda seleccionado para ambas estrategias, con hojas de tamaño mínimo 5. En esta validación, el modelo global tiene mayor AP conjunta. Dentro de HistGradientBoosting, la estrategia local mejora ligeramente la global. La proporción de ventanas positivas de validación es del 12,97 %.

Los resultados varían por dominio. Para Random Forest, la AP global/local es 0,3369/0,3272 en deporte y 0,1212/0,1244 en ciencia y tecnología. Con el umbral global fijado, el recall es 0,6808 en deporte y 0,1259 en ciencia y tecnología. Por tanto, la ventaja conjunta del modelo global no implica una mejora en todos los dominios. Estos resultados han servido para seleccionar configuraciones: la comparación final debe hacerse en test, sin volver a ajustar los umbrales. Las salidas no se han calibrado como probabilidades.

### Archivos y verificación

- [candidates.csv](reports/peak_validation/candidates.csv): las 16 configuraciones con métricas conjuntas y por dominio (48 filas), alertas y matriz de confusión.
- [selected.csv](reports/peak_validation/selected.csv): el mejor candidato de cada algoritmo y estrategia, con su desglose por dominio.
- [predictions.csv](reports/peak_validation/predictions.csv): las 7.000 predicciones de validación de los cuatro candidatos seleccionados y sus alertas.
- [selection.json](models/peak/selection.json): configuraciones, variables, métricas, umbrales exactos, ganadores global/local, versiones y hashes SHA-256 de los dos conjuntos utilizados.
- Cuatro archivos `.joblib` en `models/peak/`, uno por combinación de algoritmo y estrategia. Cada archivo local incluye los dos clasificadores y sus codificadores. Se conservan los modelos ajustados solo con entrenamiento, sin reajustarlos con validación.
- [requirements-training.txt](requirements-training.txt): versiones de las dependencias utilizadas.

Pasaron las 15 pruebas acumuladas. Las nuevas pruebas contrastan el umbral con una búsqueda exhaustiva, los empates, las categorías desconocidas, la exclusión de identificadores y etiquetas de las entradas, la opción sin calendario y la asignación al clasificador local. Además, recargué los cuatro archivos de modelos y verifiqué que reproducen las probabilidades y alertas guardadas, que la selección maximiza AP dentro de cada algoritmo y estrategia y que los transformadores excluyen las columnas no predictoras. Los archivos tienen permisos de acceso para el usuario local.

```bash
python -m pip install -r requirements-training.txt
python scripts/train_peak_models.py
python -m unittest discover -s tests -v
```

En este equipo, ejecuté el entrenamiento con `C:\Users\joans\anaconda3\python.exe`, que ya tenía instaladas estas dependencias.

## Paso 8. Predicciones de test con configuración fijada

**Completado.** Implementé [evaluate_peak_test.py](scripts/evaluate_peak_test.py) y generé [test_predictions.csv](data/processed/test_predictions.csv): 7.120 filas, del 30 de junio al 24 de diciembre de 2025 como fechas de emisión, con etiquetas, probabilidades y alertas de los cuatro modelos seleccionados en validación.

No entrené de nuevo ni ajusté variables, hiperparámetros o umbrales con test. Cada modelo usa los predictores disponibles hasta el día de emisión, incluidos los valores reales de ese día. La inferencia se ejecuta de forma vectorizada sobre las filas diarias: equivale al avance diario con modelos fijos, sin retroalimentar predicciones ni incorporar visitas futuras. La regla de alerta sigue siendo `probabilidad >= umbral`.

El script comprueba los hashes de entrenamiento y validación contra el manifiesto de selección, verifica la correspondencia de los modelos y umbrales, y guarda los hashes del test, del manifiesto y de los cuatro modelos en [audit.json](reports/peak_test/audit.json). Verifiqué que los archivos de modelos no cambian durante la evaluación.

## Paso 9. Evaluación final y conclusiones del piloto

**Completado.** El test contiene 821 ventanas positivas (11,53 %), 127 episodios y 117 episodios evaluables. Los diez restantes no tienen sus siete fechas previas de predicción dentro del conjunto y quedan fuera de las métricas por episodio.

| Modelo | AUC-ROC | AP | Precisión | Recall por ventana | F1 | Episodios cubiertos | Cobertura | Alertas/semana |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest global | 0,7102 | 0,2512 | 0,2475 | 0,4495 | 0,3192 | 79/117 | 67,52 % | 58,63 |
| Random Forest local | 0,6799 | 0,2241 | 0,2219 | 0,4275 | 0,2921 | 74/117 | 63,25 % | 62,21 |
| HistGradientBoosting global | 0,6774 | 0,2168 | 0,2137 | 0,4336 | 0,2863 | 85/117 | 72,65 % | 65,52 |
| HistGradientBoosting local | 0,6619 | 0,2022 | 0,2021 | 0,4251 | 0,2739 | 70/117 | 59,83 % | 67,92 |

El AUC-ROC se recuperó a partir de las puntuaciones de test guardadas. [Predicciones de test](data/processed/test_predictions.csv)

La mediana de antelación es de siete días para los cuatro modelos, calculada únicamente entre los episodios cubiertos y usando la primera alerta de `d-7` a `d-1`. No implica que todas las alertas sean útiles ni que el modelo localice el día exacto del inicio. El volumen semanal es el total de alertas dividido por los 178 días distintos de predicción / 7, sobre el conjunto de artículos del grupo; las alertas repetidas se cuentan por separado.

### Conclusiones

- Random Forest global conserva la mejor AP y F1 en test. Su AP baja de 0,2782 en validación a 0,2512 en test. La selección realizada en validación se mantiene como referencia; no se reajusta a partir del test.
- La especialización por dominio no mejora la AP conjunta en ninguno de los dos algoritmos en test. La ligera ventaja local de HistGradientBoosting en validación no se mantiene.
- HistGradientBoosting global cubre más episodios, pero genera 1.666 alertas y 1.310 falsos positivos, frente a 1.491 alertas y 1.122 falsos positivos de Random Forest global. La comparación debe considerar tanto cobertura como carga de avisos.
- Los resultados son muy desiguales por dominio. Random Forest global obtiene AP de 0,2943 en deporte y 0,0941 en ciencia y tecnología. Cubre 73/88 episodios deportivos evaluables (82,95 %) y 6/29 de ciencia y tecnología (20,69 %). HistGradientBoosting global cubre 10/29 de ciencia y tecnología (34,48 %), con más falsas alertas en ese dominio (362 frente a 155).
- Hay capacidad para ordenar ventanas por riesgo, pero la precisión de las alertas es limitada: para Random Forest global solo el 24,75 % son correctas. El piloto no justifica presentar el sistema como una herramienta fiable de aviso sin más investigación.
- La evaluación se limita a 40 artículos y un semestre de test, con ventanas solapadas y episodios relacionados. No se han calculado intervalos de incertidumbre ni pruebas de significación; las diferencias son descriptivas. Los resultados de test ya se han observado y no deben reutilizarse para ajustar configuraciones y seguir denominándolo test independiente.

### Archivos y comprobaciones

- [summary.csv](reports/peak_test/summary.csv): métricas por ventana y episodio, globales y por dominio, para los cuatro modelos (12 filas).
- [by_article.csv](reports/peak_test/by_article.csv): métricas por artículo y modelo (160 filas). AP y recall quedan vacíos si no hay ventanas positivas; cobertura y antelación quedan sin definir cuando no hay episodios evaluables o cubiertos, respectivamente.
- [episodes.csv](reports/peak_test/episodes.csv): elegibilidad, cobertura y antelación de cada episodio para cada modelo (508 filas).
- [resultats.html](reports/resultats.html): informe autónomo actualizado, con secciones separadas de test y validación, filtros, detalle por artículo y cuatro casos con visitas, umbral, inicios reales y alertas de Random Forest global. Se regenera con [build_results_html.py](scripts/build_results_html.py).

Pasaron las 17 pruebas acumuladas. Contrasté de forma independiente las matrices de confusión, los episodios evaluables, su cobertura y la antelación para los 12 grupos; verifiqué las 7.120 claves únicas de predicción. Comprobé los datos incrustados del HTML, la ejecución de JavaScript, los filtros y la búsqueda, y la presencia de los cuatro SVG. No realicé una inspección visual en navegador.

```bash
python scripts/evaluate_peak_test.py
python scripts/build_results_html.py
python -m unittest discover -s tests -v
```

## Comparación complementaria con baselines

**Completada por petición expresa del equipo.** Implementé [evaluate_peak_baselines.py](scripts/evaluate_peak_baselines.py) con las dos reglas previstas en el apartado 7.4 del plan. Esta comparación se incorpora después de observar el test y debe interpretarse como complementaria, sin ajustes posteriores de las reglas según sus resultados.

- **Frecuencia histórica:** proporción de ventanas positivas de cada artículo en entrenamiento. No usa las etiquetas de validación o test para estimar esa frecuencia.
- **Subida reciente:** `(1 + media de t-2 a t) / (1 + mediana de t-32 a t-3)`, con días naturales del mismo artículo y sin visitas futuras. Es una puntuación, no una probabilidad.
- Para ambos baselines fijé un único umbral conjunto maximizando F1 de validación, con la misma regla y desempate utilizados para los modelos. Los umbrales son 0,1722222222 y 1,0730696798, respectivamente. Se fijan antes de puntuar test y se aplican sin reajuste.
- Se usan exactamente las mismas 7.000 filas de validación y 7.120 de test, con los mismos criterios de elegibilidad de episodios y volumen semanal.

| Método, test | AUC-ROC | AP | Precisión | Recall | F1 | Episodios cubiertos | Alertas/semana |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frecuencia histórica | 0,6945 | 0,2104 | 0,2067 | 0,4482 | 0,2830 | 53/117 (45,30 %) | 70,00 |
| Subida reciente | 0,6490 | 0,1895 | 0,1840 | 0,5420 | 0,2748 | 96/117 (82,05 %) | 95,09 |
| Random Forest global | 0,7102 | 0,2512 | 0,2475 | 0,4495 | 0,3192 | 79/117 (67,52 %) | 58,63 |

| Método, validación | AUC-ROC | AP | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Frecuencia histórica | 0,6355 | 0,1976 | 0,2309 | 0,4449 | 0,3040 |
| Subida reciente | 0,6660 | 0,2102 | 0,2106 | 0,6101 | 0,3131 |

El AUC-ROC se recuperó de las puntuaciones guardadas de ambos periodos. [Validación](reports/peak_baselines/validation_predictions.csv) · [Test](reports/peak_baselines/test_predictions.csv)

Random Forest global supera ambas reglas en AP, F1 y precisión, y emite menos alertas. Frente a frecuencia histórica, mejora AP aproximadamente un 19,3 % relativo y cubre más episodios con menos avisos. Sin embargo, la regla de subida reciente cubre más episodios y tiene mayor recall por ventana, a costa de 2.418 alertas y 1.973 falsos positivos, frente a 1.491 y 1.122 de Random Forest global. Esto apoya el valor del modelo para priorizar riesgo y reducir falsas alertas, pero no una superioridad en todos los criterios. No se ha realizado una comparación a igual volumen de alertas ni una prueba de significación.

La frecuencia histórica es constante dentro de cada artículo: no localiza cambios temporales y puede anticipar episodios avisando todos los días de determinados artículos. La mediana de antelación es de siete días en ambos baselines y debe interpretarse junto con el volumen de alertas.

Los resultados globales y por dominio están en [summary.csv](reports/peak_baselines/summary.csv); las predicciones de ambos periodos, los resultados por artículo y el registro de episodios están en `reports/peak_baselines/`. [selection.json](reports/peak_baselines/selection.json) registra frecuencias, umbrales, fórmula y hashes de las entradas. El [HTML](reports/resultats.html) incorpora una sección comparativa con filtros por dominio y mantiene separadas validación y test.

Pasaron las 19 pruebas acumuladas. Las nuevas pruebas comprueban los límites exactos de la ventana, ausencia de visitas futuras, días ausentes y frecuencias por artículo. Se corrigieron dos comprobaciones anteriores de probabilidades para tolerar errores numéricos de hasta `1e-14` por sumas paralelas de árboles; no se modificaron modelos ni sus predicciones. Contrasté claves, frecuencias, umbrales fijos, AP y F1 de los CSV y comprobé la ejecución del HTML y su filtro de dominio. Para reconstruir decisiones exactamente desde CSV, deben leerse los números con precisión de ida y vuelta (`float_precision="round_trip"` en pandas).

```bash
python scripts/evaluate_peak_baselines.py
python scripts/build_results_html.py
python -m unittest discover -s tests -v
```

## Experimento de proximidad al umbral de visitas

**Completado en validación.** Añadí dos predictores al experimento de Random Forest global. Para cada artículo y fecha de emisión `t`, reutilicé los umbrales diarios de `peak_days.csv`, calculados con las visitas de los 30 días anteriores a cada fecha.

- `views_to_threshold` es el cociente entre las visitas de `t` y el umbral de visitas de `t`. Un valor de 0,92 indica que las visitas alcanzaron el 92 % del umbral.
- `views_to_threshold_change_2d` resta al cociente de `t` el cociente de `t-2`, usando el umbral propio de cada fecha. Un valor de 0,20 indica que el cociente aumentó 20 puntos porcentuales.

Si falta una observación requerida o su umbral es cero, el predictor queda ausente. Las dos variables estuvieron completas en las **14.400 filas de entrenamiento** y las **7.000 filas de validación**. La prueba comprueba los desfases exactos, el aislamiento entre artículos y que modificar visitas posteriores no cambia los predictores.

Reentrené ambas variantes con la configuración global seleccionada en el paso 7, sin calendario y con semilla 42. Usé el mismo entorno para ambos ajustes (Python 3.14.8, scikit-learn 1.9.1, pandas 3.0.6 y NumPy 2.5.3). Para la precisión, el recall y el F1 de la tabla, elegí el umbral que maximiza F1 de validación en cada variante.

| Variante | AUC-ROC | AP | Precisión | Recall | F1 | Recall máximo con precisión ≥ 28,085 % |
|---|---:|---:|---:|---:|---:|---:|
| Variables originales | 0,6962 | 0,2767 | 28,09 % | 46,37 % | 0,3498 | 46,37 % |
| Con los dos predictores | 0,7067 | 0,2813 | 27,63 % | 50,99 % | 0,3584 | 48,57 % |

El AUC-ROC subió **0,0105** y la AP **0,0046**. En ciencia y tecnología, la AP pasó de 0,1194 a 0,1278 y, en deporte, de 0,3360 a 0,3380. Con el mismo mínimo de precisión que alcanza la variante original al maximizar F1, las nuevas variables recuperan **2,20 puntos porcentuales más de recall**. La mejora es pequeña y corresponde a un análisis exploratorio sobre la validación ya utilizada para seleccionar el modelo original. La evaluación de test y los modelos guardados siguen siendo los del piloto original.

El [script de comparación](scripts/compare_peak_threshold_features.py) reproduce el experimento y muestra las métricas desglosadas por dominio.

```bash
python scripts/compare_peak_threshold_features.py
python -m unittest discover -s tests -v
```

## Entrenamiento con las etiquetas de 2023 y 2024

**Completado.** La opción `--include-2023` amplía el entrenamiento para incluir los horizontes completos entre enero de 2023 y diciembre de 2024. Se incorporaron **13.120 filas**, de las cuales **1.694 son positivas**. Incluyen las 240 predicciones del 25 al 30 de diciembre de 2023 cuyos horizontes cruzan a 2024, ya que ambos años forman un solo bloque de entrenamiento. La primera fecha de emisión utilizable es el 6 de febrero de 2023, cuando ya hay 37 días de historial. El conjunto ampliado suma **27.520 filas**, con **3.434 positivas**. Verifiqué que contiene las 14.400 filas originales con los mismos valores, que las claves son únicas y que todos los horizontes terminan en 2024 o antes.

Para aislar el efecto del historial, reentrené el Random Forest global original con el mismo entorno, semilla, hiperparámetros y variables en ambas variantes. Ambas usaron las **7.000 filas de validación de enero a junio de 2025**. Cada variante tiene su propio umbral que maximiza F1 en esa validación.

| Periodo de entrenamiento | AUC-ROC | AP | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Solo 2024 | 0,6962 | 0,2767 | 28,09 % | 46,37 % | 0,3498 |
| 2023 y 2024 | 0,7038 | 0,2780 | 27,49 % | 52,31 % | 0,3604 |

Con la configuración fija, añadir 2023 aumentó el AUC-ROC **0,0076** y la AP **0,0012**. El recall subió **5,95 puntos porcentuales** al umbral de máximo F1 y la precisión bajó **0,60 puntos porcentuales**. En ciencia y tecnología la AP subió de 0,1194 a 0,1312, mientras que en deporte bajó de 0,3360 a 0,3273.

También repetí la rejilla completa de 16 configuraciones sobre el entrenamiento ampliado. El Random Forest global seleccionado por AP en validación usó un mínimo de 20 muestras por hoja. Los modelos de esta ampliación se evaluaron en validación.

| Modelo seleccionado por AP | AUC-ROC | AP | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest global | 0,7046 | 0,2814 | 0,2899 | 0,4626 | 0,3564 |
| Random Forest local | 0,6950 | 0,2627 | 0,2733 | 0,5077 | 0,3553 |
| HistGradientBoosting global | 0,7042 | 0,2670 | 0,2992 | 0,4703 | 0,3657 |
| HistGradientBoosting local | 0,7009 | 0,2717 | 0,3010 | 0,3998 | 0,3434 |

El AUC-ROC de las cuatro configuraciones seleccionadas se recuperó de las puntuaciones guardadas. [Predicciones](reports/peak_validation_2023_2024/predictions.csv)

El [dataset ampliado](data/processed/peak_train_2023_2024.csv), el [manifiesto de los cuatro modelos](models/peak_2023_2024/selection.json) y los [resultados de validación](reports/peak_validation_2023_2024/selected.csv) se guardaron con nombres propios. El experimento se ejecutó con Python 3.14.8 y scikit-learn 1.9.1. Pasaron las 21 pruebas, incluida la nueva comprobación de los límites temporales.

```bash
python scripts/train_peak_models.py --include-2023
```

## Visitas de 2022 y variables de contexto

El [historial de 2022](data/raw/pageviews_2022.csv) contiene **14.600 observaciones diarias**, 365 para cada uno de los 40 artículos. La descarga usa la [API de Wikimedia](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html) con los mismos parámetros del piloto (`en.wikipedia.org`, `all-access`, agente `user` y granularidad diaria). El [dataset con contexto](data/processed/peak_prediction_dataset_2022_2025.csv) combina las visitas de 2022–2025, con **58.440 filas** y 27 columnas. Al recalcular el historial y las etiquetas sobre la serie continua, se completan 1.161 etiquetas de principios de 2023. La evaluación publicada corresponde al dataset original.

- `scheduled_event_next_7d` vale `1` cuando hay un evento previsto entre mañana y siete días después y su anuncio constaba al cierre de la fecha de emisión. Los 43 eventos verificados del catálogo activan **268 filas**. El resto queda vacío porque la cobertura del calendario es parcial. [Catálogo de eventos](reports/peak_scheduled_events.csv)
- `peak_same_week_previous_year` toma la etiqueta de siete días del mismo artículo **52 semanas antes**, lo que mantiene los días de la semana. Vale `1` si hubo al menos un inicio de pico, `0` si se conocen los siete días y no hubo ninguno, y queda vacío si falta parte del historial. Hay **42.719 filas** con valor conocido. La variable queda vacía durante 2022 por falta de historial anterior suficiente.

Comprobé la cobertura diaria de 2022, las claves únicas y las dos variables en todas las filas. Las etiquetas ya conocidas coinciden con las del piloto. Los predictores comunes coinciden con diferencias de redondeo de hasta 3,6 × 10⁻¹⁵. Pasaron las 23 pruebas automatizadas.

```bash
python scripts/download_pageviews_2022.py
python scripts/build_peak_context_dataset.py
```

## Entrenamiento del piloto con variables de contexto

**Completado en validación.** Repetí la rejilla de 16 configuraciones de Random Forest e HistGradientBoosting, globales y locales, con las dos variables nuevas. El entrenamiento usa horizontes de 2023–2024 y suma **29.000 filas**, de las cuales **3.575 son positivas**. El historial de 2022 permitió recuperar **1.480 filas** con respecto al entrenamiento anterior. Verifiqué que las claves y las etiquetas de las **7.000 filas de validación** de enero a junio de 2025 coinciden con las del piloto. La variable de eventos vale `1` en 188 filas de entrenamiento y 71 de validación. El preprocesamiento representa los valores desconocidos de ambas variables con `-1` y conserva el `0` como un valor conocido.

| Modelo seleccionado por AP | AP | AUC-ROC | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest global | 0,3204 | 0,7163 | 27,75 % | 54,19 % | 0,3670 |
| Random Forest local | 0,2958 | 0,7021 | 28,08 % | 46,48 % | 0,3501 |
| HistGradientBoosting global | **0,3300** | **0,7220** | 29,27 % | 49,45 % | 0,3677 |
| HistGradientBoosting local | 0,3191 | 0,7133 | 29,02 % | 50,88 % | 0,3696 |

Para medir el aporte de las nuevas variables, repetí el mismo Random Forest global sin calendario, con 160 árboles y un mínimo de 20 muestras por hoja, usando las mismas filas de entrenamiento y validación en las cuatro variantes. Los umbrales de aviso maximizan el F1 en validación.

| Variables añadidas | AP | AUC-ROC | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Ninguna | 0,2868 | 0,7078 | 0,2722 | 0,5264 | 0,3589 |
| Eventos anunciados | 0,2951 | 0,7093 | 0,2757 | 0,5143 | 0,3590 |
| Pico en la semana equivalente del año anterior | 0,3158 | 0,7148 | 0,2812 | 0,5066 | 0,3616 |
| Ambas | **0,3204** | **0,7163** | 0,2775 | 0,5419 | 0,3670 |

El historial de la semana equivalente aportó la mayor mejora en AP. Al añadir ambas variables, la AP pasó de 0,3395 a 0,3905 en deporte y de 0,1311 a 0,1319 en ciencia y tecnología. Los resultados son exploratorios y corresponden a validación. El calendario se recopiló retrospectivamente y solo cubre los eventos documentados. Los resultados de test disponibles corresponden al piloto original. [Comparación de variables por dominio](reports/peak_validation_context/context_comparison.csv)

Guardé los modelos, el [manifiesto](models/peak_context/selection.json) y los [resultados](reports/peak_validation_context/selected.csv) separados de los experimentos anteriores. Verifiqué los hashes y que los cuatro modelos guardados reproducen las predicciones de validación. Ejecuté el trabajo con Python 3.14.8 y scikit-learn 1.9.1. Pasaron las 24 pruebas.

```bash
python scripts/train_peak_models.py --with-context
python scripts/compare_peak_context.py
```

## Mejora del AUC-ROC del piloto

**Completado.** Entrené las 15 configuraciones con las mismas **29.000 filas** de 2023–2024 y las comparé en las mismas **7.000 filas** de enero a junio de 2025. La referencia es el HistGradientBoosting global con las dos variables de contexto del experimento anterior. Seleccioné la nueva configuración por AUC-ROC de validación. Fijé el umbral de cada modelo por F1 en ese mismo periodo.

Probé tres grupos de predictores históricos:

- **Estado del tráfico.** Dividí las visitas por el umbral de pico de ese día, que se calcula con los 30 días anteriores. Añadí el cambio del cociente desde hace dos días, su máximo en siete días, el número de días altos de esa semana, las visitas de hoy respecto a las cuatro últimas observaciones del mismo día de la semana y la mediana de la última semana frente a la referencia de 30 días.
- **Recurrencia.** Medí cuántos días han pasado desde el último inicio de pico y la frecuencia de inicios de los últimos 30, 90 y 365 días. También usé el número de inicios y la máxima intensidad relativa de la semana equivalente 52 semanas atrás, tanto en los siete días equivalentes como ampliando siete días a cada lado. Las ventanas históricas solo usan observaciones disponibles al cierre de la fecha de emisión.
- **Tráfico de otros artículos.** Probé el tráfico relativo de las otras páginas del mismo tema y dominio, excluyendo el artículo que se predice. Estos predictores quedaron fuera de la configuración seleccionada.

Con la configuración regularizada de siete hojas como comparación común, el AUC-ROC de validación fue **0,7261** con las variables previas, **0,7376** al añadir el estado del tráfico, **0,7296** al añadir la recurrencia y **0,7445** al añadir ambos grupos. Al limitar los árboles a cuatro hojas y usar 320 iteraciones con una tasa de aprendizaje de 0,05, los dos grupos juntos alcanzaron el AUC-ROC seleccionado de **0,7459**. [Resultados de las 15 configuraciones](reports/peak_risk/validation.csv)

Evalué las dos configuraciones ya fijadas sobre las **7.120 filas** de julio a diciembre de 2025 del test histórico del piloto. Ambas usaron las mismas claves y etiquetas, y cada una conservó su umbral de validación. Ese semestre ya se había usado en evaluaciones anteriores del proyecto. [Comparación en el segundo semestre](reports/peak_risk/late_2025.csv)

| Métrica | Referencia en validación | Nuevo en validación | Referencia en julio–diciembre | Nuevo en julio–diciembre |
|---|---:|---:|---:|---:|
| AUC-ROC | 0,7220 | **0,7459** | 0,7536 | **0,8017** |
| AP | 0,3300 | **0,3653** | 0,3286 | **0,4045** |
| Precisión de las alertas | 29,27 % | **36,12 %** | 28,17 % | **38,04 %** |
| Recall por ventana | 49,45 % | 43,83 % | 50,91 % | 45,31 % |
| F1 | 0,3677 | **0,3960** | 0,3627 | **0,4136** |

En julio–diciembre, el AUC-ROC aumentó de **0,7503 a 0,7922** en deporte y de **0,6177 a 0,7147** en ciencia y tecnología. El modelo elegido emitió **978 alertas**, 506 menos que la referencia, y acertó 372 ventanas positivas frente a 418. El valor de 0,8017 corresponde al conjunto de los 40 artículos en ese semestre. La incertidumbre debida a las ventanas solapadas y la generalización a periodos o artículos nuevos quedan pendientes de evaluación.

El [manifiesto](models/peak_risk/selection.json) registra los predictores, los hiperparámetros y los hashes de los datos. Ejecuté el experimento con Python 3.14.8 y scikit-learn 1.9.1. Pasaron las 26 pruebas.

```bash
python scripts/train_peak_risk.py
python scripts/train_peak_risk.py --evaluate-late-2025
```

## Resumen de los cambios medidos

Cada fila compara la referencia con la variante en el periodo indicado. Los aumentos son diferencias absolutas calculadas antes del redondeo. La incorporación de 2022 se mide con el Random Forest global de 20 muestras por hoja y las variables originales. Las dos filas sobre las variables nuevas comparan modelos entrenados en el mismo periodo y sobre las mismas filas dentro de cada experimento. La selección final por AUC-ROC combina cambios de predictores y de hiperparámetros.

| Cambio | Evaluación | AUC-ROC antes → después | Δ AUC-ROC | AP antes → después | Δ AP |
|---|---|---:|---:|---:|---:|
| Distancia al umbral de visitas | Validación | 0,6962 → 0,7067 | +0,0105 | 0,2767 → 0,2813 | +0,0046 |
| Añadir etiquetas de 2023 | Validación | 0,6962 → 0,7038 | +0,0076 | 0,2767 → 0,2780 | +0,0012 |
| Usar 2022 como historial para recuperar 1.480 filas | Validación | 0,7046 → 0,7078 | +0,0032 | 0,2814 → 0,2868 | +0,0054 |
| Añadir eventos anunciados al Random Forest | Validación | 0,7078 → 0,7093 | +0,0015 | 0,2868 → 0,2951 | +0,0083 |
| Añadir pico del año anterior al Random Forest | Validación | 0,7078 → 0,7148 | +0,0070 | 0,2868 → 0,3158 | +0,0289 |
| Añadir ambas variables de contexto al Random Forest | Validación | 0,7078 → 0,7163 | +0,0085 | 0,2868 → 0,3204 | +0,0336 |
| Añadir estado del tráfico y recurrencia, y seleccionar por AUC-ROC | Validación | 0,7220 → 0,7459 | +0,0239 | 0,3300 → 0,3653 | +0,0354 |
| Evaluar el modelo anterior y el nuevo con configuración fijada | Test histórico | 0,7536 → 0,8017 | +0,0481 | 0,3286 → 0,4045 | +0,0759 |

## Explorador de visitas e importancia de variables

- [Visitas y picos](reports/visitas_y_picos.html) muestra las **58.440 observaciones diarias** de los 40 artículos entre 2022 y 2025. Incluye visitas, umbral diario, días altos e inicios de pico, con filtros por dominio y año, escala lineal o logarítmica y zoom desde la tabla de episodios. Se detectaron **1.084 inicios** al aplicar la regla del piloto a los cuatro años de forma continua.
- [Importancia de las variables](reports/importancia_variables.html) mide la pérdida de AUC-ROC y AP al desordenar las **32 variables** o sus **cinco grupos** en el HistGradientBoosting seleccionado. Usa las mismas **7.120 ventanas** de julio a diciembre de 2025 y diez permutaciones de bloques de hasta siete días por entrada. El modelo fijo reproduce **0,8017 de AUC-ROC** y **0,4045 de AP**. La mayor caída individual en AUC-ROC corresponde a la frecuencia de picos en 365 días (**0,0417**), seguida de la intensidad máxima en la semana equivalente del año anterior (**0,0397**). La importancia por permutación mide la sensibilidad del modelo entrenado. Las mejoras por entrenamiento quedan recogidas en la tabla anterior.

Este cambio añade visualización y diagnóstico. La referencia de predicción sigue siendo el modelo seleccionado en el experimento anterior, con **0,8017 de AUC-ROC**, **0,4045 de AP**, **38,04 % de precisión**, **45,31 % de recall** y **0,4136 de F1** en el test histórico.

Verifiqué las 58.440 observaciones y los 42.640 umbrales comparables con el piloto. Comprobé los filtros, el zoom, la navegación por teclado y el cambio de métrica en Chromium. Pasaron las 26 pruebas automatizadas.

```bash
python scripts/build_results_html.py --analyses
```

### Avisos del modelo en las gráficas de visitas

El [explorador de visitas y picos](reports/visitas_y_picos.html) añade marcas verdes en las fechas de emisión de los avisos del HistGradientBoosting seleccionado por AUC-ROC. El detalle de cada marca muestra la puntuación y resalta los siete días siguientes sobre la gráfica de visitas. Los puntos rojos indican los inicios de pico observados. Los días sin una predicción guardada se identifican en el detalle de fecha.

Incorporé **14.120 predicciones**, con **1.102 avisos en validación** y **978 en el test histórico**, usando el umbral fijado en validación de **0,21947131403982925**. Verifiqué cada fecha, puntuación y aviso contra los CSV. El cambio es de visualización. Las métricas siguen en **0,7459 de AUC-ROC** y **0,3653 de AP** en validación, y **0,8017 de AUC-ROC**, **0,4045 de AP**, **38,04 % de precisión**, **45,31 % de recall** y **0,4136 de F1** en el test histórico. [Predicciones de validación](reports/peak_risk/validation_predictions.csv) · [Predicciones de test](reports/peak_risk/late_2025_predictions.csv)

```bash
python scripts/build_results_html.py --history
```

## Ablación progresiva de variables en una rama experimental

**Completada en `experiment/reduccio-variables`.** El script [ablate_peak_risk.py](scripts/ablate_peak_risk.py) compara el HistGradientBoosting global completo con siete reducciones progresivas. Conserva las 29.000 filas de entrenamiento y las 7.000 de validación, la semilla 42 y los hiperparámetros del modelo seleccionado: 320 iteraciones, aprendizaje 0,05, cuatro hojas, mínimo 60 muestras por hoja y L2 de 5. Cada variante se vuelve a entrenar sin las columnas retiradas en el transformador; los CSV originales se conservan para reproducir todas las variantes.

El modelo completo también se reentrena con el mismo entorno local que los reducidos (Python 3.12.4, scikit-learn 1.4.2, NumPy 1.26.4). Así no se confunde la reducción de variables con la incompatibilidad del modelo anterior, guardado con scikit-learn 1.9.1. El completo obtiene AUC 0,746225 y AP 0,363813, frente a 0,745896 y 0,365319 publicados en el entorno anterior. Las comparaciones de esta sección usan exclusivamente la nueva referencia completa. [Dependencias](requirements-ablation.txt)

### Cómo se decide el orden de retirada

Se calcula la importancia del modelo completo únicamente en validación: seis permutaciones de bloques de siete días por variable, ordenando por caída media de AUC-ROC ascendente y nombre de variable en caso de empate. Los bloques se intercambian entre artículos y fechas, conservando su orden interno y longitud; el resultado mide dependencia marginal del predictor, incluidas las diferencias entre artículos. No es una prueba causal ni de significación estadística. La desviación entre permutaciones tampoco es un intervalo de confianza de la mejora del modelo.

El orden queda fijo y se retiran 0, 4, 8, 12, 16, 20, 24 y 28 de las 32 columnas originales. No se vuelve a elegir el orden a partir de cada resultado. En cada variante se selecciona el umbral por F1 de validación. Se elige por AUC-ROC de validación, manteniendo el criterio del último experimento. El test histórico no se puntúa ni se utiliza para elegir variables en esta ejecución. La selección sigue siendo exploratoria porque el mismo periodo de validación sirve para ordenar, comparar y seleccionar, y porque el test histórico ya había sido observado anteriormente.

| Variante | Variables | AUC-ROC | AP | Precisión | Recall | F1 | Falsas alertas | Episodios cubiertos / 135 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Completo | 32 | 0,746225 | 0,363813 | 0,3558 | 0,4526 | 0,3984 | 744 | 98 |
| Retirar 4 | 28 | 0,745924 | 0,363475 | 0,3600 | 0,4460 | 0,3984 | 720 | 98 |
| Retirar 8 | 24 | **0,746905** | 0,364301 | 0,3712 | 0,4427 | 0,4038 | 681 | 97 |
| Retirar 12 | 20 | 0,746028 | 0,363005 | 0,3610 | 0,4449 | 0,3986 | 715 | 97 |
| Retirar 16 | 16 | 0,744054 | 0,364120 | 0,3682 | 0,4339 | 0,3984 | 676 | 93 |
| Retirar 20 | 12 | 0,744468 | 0,366175 | 0,3690 | 0,4328 | 0,3984 | 672 | 94 |
| Retirar 24 | 8 | 0,743803 | **0,368258** | 0,3699 | 0,4526 | **0,4071** | 700 | 96 |
| Retirar 28 | 4 | 0,732288 | 0,343385 | 0,3510 | 0,4383 | 0,3898 | 736 | 98 |

El candidato seleccionado por AUC es el de **24 variables**: retira `trend_30`, `lag_1`, `lag_5`, `lag_4`, `lag_7`, `lag_6`, `lag_3` y `high_days_7d`. La mejora de AUC es de solo 0,000680; no se presenta como significativa. `lag_2` se conserva en esa variante porque varias columnas tienen importancia cero y el desempate se hace por nombre, no porque esté demostrado que sea esencial.

El candidato de **8 variables** es especialmente interesante por sencillez: conserva `peak_intensity_7`, `views_to_peak_threshold`, `weekday_traffic_ratio`, `recent_baseline_ratio`, `peak_start_rate_365d`, `prior_year_target_max_threshold_ratio`, `scheduled_event_next_7d` y `topic_type`. Reduce las columnas un 75 %, pierde 0,002422 de AUC y mejora 0,004445 de AP respecto del completo. Tiene mayor AP y F1 que las otras variantes, pero no sustituye automáticamente al seleccionado por AUC. En ciencia y tecnología su AP sube de 0,1510 a 0,1710; en deporte pasa de 0,4442 a 0,4465. Estos resultados requieren confirmación con un periodo reservado antes de decidir qué modelo usar definitivamente.

La reducción a cuatro variables perjudica más claramente AUC y AP. No hay evidencia de que conservar más variables mejore siempre el modelo, ni de que quitarlas mejore todas las métricas. Retirar columnas de entrada tampoco elimina necesariamente su dependencia de las visitas originales: muchos predictores restantes siguen calculándose con el historial de tráfico.

### Entregables y verificación

- [Informe de ablación](reports/ablacio_variables.html): comparación, cobertura, tiempos orientativos, ránquing y listas completas de variables retiradas/conservadas, con resultados por dominio.
- [summary.csv](reports/peak_ablation/summary.csv): ocho variantes por tres ámbitos (24 filas); las métricas por episodio de este informe corresponden al conjunto de validación completo.
- [importance.csv](reports/peak_ablation/importance.csv): las 32 importancias calculadas en validación.
- [validation_predictions.csv](reports/peak_ablation/validation_predictions.csv): 7.000 filas con puntuaciones y alertas de cada variante.
- `models/peak_ablation/`: los ocho modelos, copia del seleccionado en `selected.joblib` y [manifiesto](models/peak_ablation/selection.json) con columnas, hiperparámetros, umbrales, versiones y hashes de las entradas.

Pasaron las 28 pruebas acumuladas. Las nuevas comprueban que las columnas retiradas desaparecen de los transformadores y que las permutaciones mantienen filas y orden interno de los bloques. Recargué los ocho modelos y verifiqué sus columnas, las probabilidades guardadas, alertas, umbrales, AUC, AP y los 135 episodios evaluables en validación. El HTML contiene todas las variantes y cinco tablas; no se ha realizado inspección visual en navegador. Los tiempos de entrenamiento corresponden a una sola ejecución y no son un benchmark estable.

```bash
python scripts/ablate_peak_risk.py
python -m unittest discover -s tests -q
```

Se ejecutó con `C:\Users\joans\anaconda3\python.exe`. Los archivos del experimento están creados en la rama experimental, pendientes de commit y push.

## Punto de continuación

El piloto de 40 artículos queda completado hasta el **paso 9**. El **paso 10** se documenta en el [experimento completo de 150 artículos](#experimento-completo-de-150-artículos).

## Nuevas variables de dinámica del tráfico y feature importance

Se ha ejecutado un experimento exploratorio adicional sobre los mismos 40 artículos, las 29.000 filas de entrenamiento y las 7.000 de validación. [Informe](reports/noves_variables.html) · [Comparación CSV](reports/peak_momentum/summary.csv) · [Importancias CSV](reports/peak_momentum/importance.csv) · [Manifiesto](models/peak_momentum/selection.json).

El script `scripts/momentum_features.py` calcula nueve predictores usando únicamente visitas disponibles hasta el cierre del día de emisión:

- **Aceleración:** `log_growth_1d`, `log_growth_3d`, `growth_acceleration_3d`. Cambios de log(1+visitas) a uno y tres días, y diferencia entre el crecimiento de tres días reciente y el de los tres días anteriores.
- **Persistencia:** `rising_days_7d`, `rising_streak`, `positive_growth_share_7d`. Número de días de subida, racha consecutiva y fracción de variación absoluta que corresponde a subidas.
- **Sorpresa:** `weekday_log_surprise`, `log_surprise_z30`, `drawdown_from_max_7d`. Desviación respecto del mismo día de las cuatro semanas anteriores, desviación estandarizada con los 30 días anteriores y distancia logarítmica al máximo de siete días. Una historia sin varianza deja el z-score como desconocido.

Se compararon los tres grupos y sus combinaciones: ocho variantes incluida la referencia completa reentrenada. Se mantuvieron hiperparámetros y semilla de la arquitectura anterior; el umbral de cada variante maximiza F1 de validación. La elección usa AUC-ROC, con menor número de variables en empates exactos. El test histórico no se ha evaluado ni usado para elegir.

| Variante | Variables | AUC-ROC | AP | Accuracy | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referencia completa | 32 | 0,746225 | 0,363813 | 0,822714 | 0,355844 | 0,452643 | 0,398449 |
| Aceleración, seleccionada | 35 | 0,748988 | 0,368892 | 0,822429 | 0,355229 | 0,452643 | 0,398063 |
| Persistencia | 35 | 0,746433 | 0,365343 | 0,824000 | 0,357394 | 0,447137 | 0,397260 |
| Los tres grupos | 41 | 0,745434 | 0,360874 | 0,790714 | 0,312962 | 0,513216 | 0,388819 |

La aceleración mejora AUC en 0,002763 y AP en 0,005079, pero no mejora accuracy ni F1 al umbral elegido. La mayor accuracy entre las variantes corresponde a persistencia. Predecir siempre ausencia de pico daría accuracy de 0,870286 con recall cero, por lo que accuracy no se usa como criterio de selección. El candidato seleccionado cubre 97 de 135 episodios evaluables. Se guarda como candidato independiente en `models/peak_momentum/selected.joblib`; no reemplaza los modelos de experimentos anteriores.

Después de seleccionar, se calcula importancia por permutación en validación para sus 35 variables y conjuntamente para el grupo de aceleración: seis repeticiones de bloques de siete días, intercambiados entre artículos y fechas. Las principales caídas medias de AUC son `peak_start_rate_365d` (0,021151), `prior_year_target_max_threshold_ratio` (0,016016), `peak_intensity_7` (0,015990) y `views_to_peak_threshold` (0,014368). El grupo nuevo completo tiene caída de 0,001236. La sensibilidad por permutación no es una contribución causal; las variables correlacionadas pueden sustituirse. La desviación entre repeticiones no es un intervalo de confianza.

La comparación es exploratoria porque reutiliza validación para seleccionar y explicar. No se afirma significación estadística ni mejora confirmada fuera de ese periodo. Los resultados se comparan con una referencia reentrenada en el mismo entorno, no con el modelo antiguo de otra versión de scikit-learn.

Se ejecutó con `C:\Users\joans\anaconda3\python.exe`, Python 3.12.4, scikit-learn 1.4.2, pandas 2.2.2 y NumPy 1.26.4. Pasaron las **30 pruebas**. Se verificaron todas las métricas guardadas de las ocho variantes, las 7.000 predicciones sin duplicados, los umbrales y avisos, las 35 importancias individuales y la del grupo. La recarga del candidato reproduce las puntuaciones guardadas. Para comparar puntuaciones CSV con umbrales exactos se utilizó `float_precision='round_trip'`. El informe HTML se ha comprobado estructuralmente; no se ha realizado inspección visual en navegador.

```powershell
& C:/Users/joans/anaconda3/python.exe scripts/experiment_momentum.py
& C:/Users/joans/anaconda3/python.exe -m unittest discover -s tests -q
```

## Auditoría de errores y sensibilidad de la definición de pico

Se revisaron las 7.000 ventanas de validación del candidato de 35 variables, sin reentrenar ni modificar datos, etiquetas o modelos originales. Todos los diagnósticos terminan en junio de 2025; no se ha usado el test histórico. [Informe con 22 gráficas](reports/errors_i_definicio_pic.html) · [Auditoría por ventana](reports/peak_definition_audit/window_audit.csv) · [Sensibilidad](reports/peak_definition_audit/definition_sensitivity.csv) · [Episodios por dominio](reports/peak_definition_audit/episodes_by_domain.csv) · [Manifiesto](reports/peak_definition_audit/audit.json).

La regla actual exige visitas estrictamente superiores a `max(2 × mediana_30, mediana_30 + 3 × IQR_30)`, calculando la referencia con los 30 días anteriores. La etiqueta predice un **inicio nuevo** entre mañana y siete días después, no cualquier tráfico alto dentro de ese horizonte.

### Errores actuales, con la definición y modelo originales

El candidato conserva AUC-ROC **0,748988**, AP **0,368892**, accuracy **82,2429 %**, precisión **35,5229 %**, recall por ventana **45,2643 %** y F1 **0,398063**. Hay 411 verdaderos positivos, 746 falsos positivos, 497 falsos negativos y 5.346 verdaderos negativos.

- De los 746 avisos falsos, 85 se emiten en un día ya alto. Otros 80 tienen un inicio en los últimos tres días, aunque el día de emisión ya no sea alto. Son categorías excluyentes: 165 ventanas, el 22,12 % de los falsos avisos. No son 165 eventos independientes ni implica que todos sean avisos útiles.
- En 201 ventanas adicionales, alguna definición alternativa produce un inicio dentro del horizonte. Otras 76 tienen un inicio en los días 8–14 y nueve se acercan al umbral (80–100 %) sin entrar en las categorías anteriores. Quedan 295 sin esos indicadores cercanos. Las categorías se asignan con prioridad documentada; las banderas detalladas se solapan y se guardan por separado. Los días 8–14 desconocidos al final de junio se conservan como desconocidos.
- Se anticipan 97 de 135 episodios evaluables (71,85 %), pero con gran diferencia por dominio: **86/94 en deporte (91,49 %)** y **11/41 en ciencia y tecnología (26,83 %)**. De los 38 episodios no anticipados, 30 son de ciencia y tecnología. Ejemplos no anticipados incluyen Alan Turing el 23 de junio, Albert Einstein el 14 de marzo y Apple Inc. el 9 de enero.

### Definiciones alternativas: diagnóstico, no nuevos resultados de entrenamiento

Se comparan las mismas puntuaciones y el mismo umbral de aviso, 0,21390151771232202, contra etiquetas alternativas. El número de inicios corresponde al semestre completo; solo 135 de los 143 originales cuentan con los siete días previos de predicciones requeridos para la cobertura.

| Definición | Inicios | Ventanas positivas | AUC-ROC | AP | Accuracy | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Actual: mínimo 2 × mediana y 3 IQR | 143 | 908 | 0,748988 | 0,368892 | 0,822429 | 0,355229 | 0,452643 | 0,398063 |
| Mínimo 1,5 × mediana y 3 IQR | 216 | 1.338 | 0,708008 | 0,394125 | 0,786143 | 0,431288 | 0,372945 | 0,400000 |
| Mínimo 2 × mediana y 2 IQR | 167 | 1.040 | 0,762250 | 0,411686 | 0,821571 | 0,409680 | 0,455769 | 0,431497 |
| Mínimo 1,5 × mediana y 2 IQR | 288 | 1.719 | 0,721208 | 0,469440 | 0,766000 | 0,535004 | 0,360093 | 0,430459 |
| Umbral actual, agrupando pausas de hasta 2 días | 133 | 870 | 0,743745 | 0,332905 | 0,821286 | 0,335350 | 0,445977 | 0,382832 |

La variante de **2 IQR manteniendo el doble de la mediana** es la candidata más razonable para revisar: conserva una exigencia de subida fuerte y añade menos episodios que reducir el mínimo a 1,5. Añade 34 fechas de inicio y elimina diez (desplaza o une episodios), con saldo neto de 24. Cambia 166 etiquetas de ventana: 149 pasan a positivas y 17 a negativas. Entre los avisos emitidos, 80 falsos positivos pasan a positivos y 17 verdaderos positivos pasan a negativos; no es una ganancia de predicción, sino un cambio de objetivo.

Hay evidencia visual de exclusiones discutibles: **UEFA Champions League, 12 de marzo de 2025**, registra 80.708 visitas frente a mediana 13.452 (6 veces), umbral actual 82.452,75 y umbral con 2 IQR 59.452,5. **Lewis Hamilton, 22 de marzo**, registra 43.456 frente a mediana 13.583,5, umbral actual 49.744,75 y alternativo 37.691. Son candidatos a revisión, no etiquetas humanas verificadas ni atribuciones a eventos externos.

**Conclusión:** mantener la definición actual como referencia y estudiar 2 IQR como alternativa, sin reemplazo automático. La validez debe juzgarse por los episodios que representa, no por aumentar AUC. AP cambia también por el aumento de prevalencia. La variante de 2 IQR no añade verdaderos positivos entre los avisos de ciencia y tecnología; cambiar la definición no resuelve la principal debilidad del modelo. Si se adopta otra regla, habrá que regenerar etiquetas y predictores dependientes de picos, reentrenar referencias y confirmar resultados en datos reservados.

Pasaron **33 pruebas**. Se verificó la coincidencia exacta de las 7.000 etiquetas originales recalculadas con las guardadas, las 15 filas de métricas (cinco definiciones y tres ámbitos), los errores, las coberturas y los límites del horizonte. Se inspeccionaron visualmente cuatro gráficas representativas: Le Mans, Alan Turing, Champions League y Lewis Hamilton. El informe y los CSV conservan la trazabilidad; no se han modificado los modelos.

```powershell
& C:/Users/joans/anaconda3/python.exe scripts/audit_peak_definition.py
& C:/Users/joans/anaconda3/python.exe -m unittest discover -s tests -q
```

Preferencia de seguimiento: en cada experimento posterior, mostrar las métricas antes y después, e identificar explícitamente validación, test o cambio de etiquetas.

## Variables dirigidas a los errores observados

Se revisaron los errores anteriores y se probaron cinco variables nuevas con la definición original de pico. El diagnóstico principal sigue siendo 30 de 38 episodios no anticipados en ciencia y tecnología, y 165 de 746 falsas alertas emitidas en días ya altos o con un inicio en los tres días anteriores (categorías excluyentes). Son ventanas, no eventos independientes.

`scripts/experiment_error_features.py` compara cuatro configuraciones con idénticos hiperparámetros, entrenamiento 2023–2024 y validación enero–junio 2025: referencia de 35 variables, estado del episodio, calendario anual y ambos grupos. Estado añade día actualmente alto, edad de la racha alta e inicio en los últimos tres días. Calendario añade máximo de intensidad y número de días altos en los siete días equivalentes del año natural anterior, para probar fechas fijas frente al desplazamiento existente de 52 semanas. Solo usa información anterior o disponible al cierre del día de emisión.

| Variante | AUC-ROC | AP | Accuracy | Precisión | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Referencia | 0,748988 | 0,368892 | 0,822429 | 0,355229 | 0,452643 | 0,398063 | 746 | 497 |
| Estado del episodio | 0,748357 | 0,367688 | 0,825429 | 0,360071 | 0,444934 | 0,398030 | 718 | 504 |
| Calendario anual | 0,747558 | 0,368926 | 0,819286 | 0,349621 | 0,457048 | 0,396181 | 772 | 493 |
| Ambos | 0,748531 | 0,367586 | 0,820429 | 0,351742 | 0,455947 | 0,397122 | 763 | 494 |

**Resultado: se conserva la referencia de 35 variables.** Ninguna variante mejora AUC. El estado reduce 28 falsos avisos, pero pierde siete ventanas positivas detectadas; no representa una mejora general. El calendario anual recupera cuatro ventanas positivas, a costa de 26 falsas alertas más. Cada umbral se elige por F1 de validación; parte del cambio de avisos también depende del umbral.

El déficit por dominio persiste: la referencia tiene recall por ventana de 12,24 % en ciencia y tecnología frente a 61,07 % en deporte. Estas variables no resuelven ese desequilibrio. No se puede atribuir causalidad a los errores solo con estas pruebas; información específica de eventos o un objetivo de alertas distinto son hipótesis futuras, no mejoras demostradas.

[Informe](reports/variables_por_errores.html) · [Métricas por dominio](reports/peak_error_features/summary.csv) · [Predicciones](reports/peak_error_features/validation_predictions.csv) · [Manifiesto y selección](models/peak_error_features/selection.json). Se conservan los modelos anteriores. No se ha utilizado el test. La selección es exploratoria porque la validación también orientó las hipótesis.

Pasaron 34 pruebas, incluida alineación por año natural, duración del episodio y ausencia de dependencia de visitas futuras. Se verificaron métricas y avisos de las cuatro variantes y reproducción de las puntuaciones de referencia anteriores con tolerancia 1e-14. Reproducción: `C:/Users/joans/anaconda3/python.exe scripts/experiment_error_features.py`.

## Calendario explícito de aniversarios científicos y eventos anunciados

Se probaron cuatro configuraciones manteniendo definición original, arquitectura, entrenamiento 2023–2024 y validación enero–junio 2025: referencia de 35 variables, dos variables de aniversarios, dos de cuenta atrás de eventos científicos y ambas parejas. [Informe](reports/contexto_cientifico.html) · [Métricas por dominio](reports/peak_science_context/summary.csv) · [Comparación de episodios](reports/peak_science_context/episode_comparison.csv) · [Manifiesto](models/peak_science_context/selection.json).

El [catálogo de aniversarios](data/raw/scientist_anniversaries.csv) incluye nacimientos de los cuatro científicos de la muestra y fallecimientos de los tres fallecidos, sin seleccionar solo fechas que coincidan con errores. Son siete fechas históricas anteriores al entrenamiento, verificadas retrospectivamente el 1 de diciembre de 2026 con fuentes enlazadas en el CSV: NPS para Einstein, Marie Curie para Curie, el biógrafo Andrew Hodges para Turing y la Academia Pontificia de Ciencias para Doudna. No equivale a disponer de una captura archivada de esas páginas en 2023. Las variables son aniversario en próximos siete días y distancia al siguiente aniversario; el día actual se excluye del horizonte.

Los eventos usan el catálogo existente `reports/peak_scheduled_events.csv`, restringido a ciencia y tecnología y registros verificados: días hasta el siguiente evento (máximo 30; 31 significa ninguno registrado próximo) y número de eventos en los próximos siete días. Se exige que el anuncio sea anterior al día de emisión para evitar asumir horas de publicación desconocidas. El catálogo es incompleto; no se interpreta ausencia de registro como ausencia real de eventos. No se han añadido lanzamientos retrospectivamente por coincidir con picos.

| Variante | AUC-ROC | AP | Accuracy | Precisión | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Referencia de 35 variables | 0,748988 | 0,368892 | 0,822429 | 0,355229 | 0,452643 | 0,398063 | 746 | 497 |
| Aniversarios, 37 variables | 0,756144 | 0,378755 | 0,826000 | 0,364747 | 0,460352 | 0,407011 | 728 | 490 |
| Cuenta atrás de eventos | 0,746184 | 0,365799 | 0,819143 | 0,350334 | 0,461454 | 0,398289 | 777 | 489 |
| Ambas parejas | 0,755650 | 0,378107 | 0,807429 | 0,337758 | 0,504405 | 0,404594 | 898 | 450 |

Se selecciona **aniversarios** por AUC de validación: +0,007156 AUC, +0,009863 AP, +0,3571 puntos porcentuales de accuracy, 18 falsas alertas menos y siete ventanas positivas detectadas más. Cada variante elige su umbral por F1 de validación: referencia 0,2139015; aniversarios 0,2131127. Se guarda como candidato independiente de 37 variables en `models/peak_science_context/selected.joblib`.

En ciencia y tecnología, AUC pasa de 0,671610 a 0,690414; AP de 0,157147 a 0,202432; accuracy de 88,8857 % a 89,6000 %; precisión de 21,5569 % a 28,1250 %; recall por ventana de 12,2449 % a 15,3061 %; F1 de 0,156182 a 0,198238. Hay nueve ventanas positivas acertadas más y 16 falsas alertas menos. En deporte, AUC baja ligeramente de 0,769908 a 0,769657 y se pierden dos ventanas positivas detectadas.

La cobertura global sube de 97/135 a 98/135 episodios: en ciencia permanece en **11/41** (recupera Alan Turing el 23 de junio y pierde CRISPR el 8 de abril); en deporte pasa de 86/94 a 87/94 al recuperar Ferrari el 21 de enero. El reentrenamiento global puede cambiar predicciones también fuera de los artículos con nuevos metadatos. La mejora por ventana no implica una ampliación de la cobertura científica; Einstein el 14 de marzo sigue sin anticiparse.

**Conclusión:** los aniversarios aportan señal útil en esta validación, pero no resuelven la baja cobertura científica. Las hipótesis se formularon tras observar errores de validación y las fuentes se verificaron retrospectivamente. Se requiere confirmación temporal independiente; no se presenta significación estadística ni mejora en test. Los eventos más detallados del catálogo actual no mejoran el resultado por sí solos.

Pasaron **35 pruebas**. Se verificaron límites de horizonte, cambio de año, exclusión del día actual y disponibilidad tras anuncio. Las puntuaciones de referencia coinciden con el experimento anterior (tolerancia 1e-14), las cuatro variantes reproducen sus métricas/avisos y el modelo seleccionado recargado reproduce sus predicciones. Se comprobaron los 135 episodios comunes. Reproducción: `C:/Users/joans/anaconda3/python.exe scripts/experiment_science_context.py`. El experimento reutiliza el corredor parametrizado de `experiment_error_features.py`; los experimentos anteriores conservan sus rutas y valores por defecto.

## Comparación actualizada: global frente a locales con 37 variables

Se ha repetido la comparación global/local con la configuración más reciente, incluyendo aceleración y aniversarios. [Informe con tablas y gráfico](reports/global_vs_local.html) · [CSV completo](reports/peak_global_local/summary.csv) · [Predicciones](reports/peak_global_local/validation_predictions.csv) · [Manifiesto](models/peak_global_local/comparison.json).

- **Global:** un HistGradientBoosting entrenado con 40 artículos y 29.000 filas.
- **Locales por dominio:** dos HistGradientBoosting independientes, uno para 20 artículos de deporte y otro para 20 de ciencia y tecnología, 14.500 filas cada uno. No son modelos por artículo.
- Mismas 37 columnas, definición original, semilla 42 e hiperparámetros: 320 iteraciones, aprendizaje 0,05, cuatro hojas, mínimo 60 muestras por hoja, L2 de 5, sin early stopping. Dominio es constante en cada local; las variables de aniversarios también son constantes en deporte.
- Entrenamiento 2023–2024 y validación enero–junio 2025, con las mismas 7.000 ventanas. No se usa test ni se ajustan hiperparámetros por dominio. Esta es una comparación controlada de partición del aprendizaje, no una búsqueda del mejor local posible.

### Un umbral común por estrategia, elegido por F1 de validación

El AUC-PR se calcula por integración trapezoidal de la curva precisión-recall de las predicciones de validación. La AP pondera la precisión por el incremento de recall en cada umbral. La referencia aleatoria del AUC-PR es aproximadamente la tasa de positivos: 12,97 % en el conjunto (908/7.000), 8,40 % en ciencia y tecnología (294/3.500) y 17,54 % en deporte (614/3.500).

| Modelo | AUC-ROC | AUC-PR | AP | Accuracy | Precisión | Recall | F1 | FP | Episodios cubiertos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | 0,756144 | 0,378327 | 0,378755 | 0,826000 | 0,364747 | 0,460352 | 0,407011 | 728 | 98/135 |
| Locales combinados | 0,738927 | 0,369026 | 0,369461 | 0,764000 | 0,291480 | 0,572687 | 0,386330 | 1.264 | 106/135 |

| Dominio | Modelo | AUC-ROC | AUC-PR | AP | Accuracy | Precisión | Recall | F1 | FP | Episodios cubiertos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ciencia y tecnología | Global | 0,690414 | 0,200988 | 0,202432 | 0,896000 | 0,281250 | 0,153061 | 0,198238 | 115 | 11/41 |
| Ciencia y tecnología | Local | 0,657000 | 0,162417 | 0,163665 | 0,847143 | 0,169863 | 0,210884 | 0,188164 | 303 | 20/41 |
| Deporte | Global | 0,769657 | 0,447635 | 0,448220 | 0,756000 | 0,378296 | 0,607492 | 0,466250 | 613 | 87/94 |
| Deporte | Local | 0,763416 | 0,451771 | 0,452374 | 0,680857 | 0,322763 | 0,745928 | 0,450566 | 961 | 86/94 |

| Modelo | Avisos | Verdaderos positivos | Falsos positivos | Verdaderos negativos | Falsos negativos | Antelación mediana (días) | Avisos por semana |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global | 1.146 | 418 | 728 | 5.364 | 490 | 7 | 45,84 |
| Local de ciencia y tecnología | 365 | 62 | 303 | 2.903 | 232 | 3,5 | 14,60 |
| Local de deporte | 1.419 | 458 | 961 | 1.925 | 156 | 7 | 56,76 |

El global obtiene mayor AUC-ROC en el conjunto y en ambos dominios. En deporte, el local obtiene un AUC-PR y una AP ligeramente superiores. El mayor recall de los locales combinados se acompaña de 536 falsos avisos adicionales. Los umbrales comunes son 0,2131127 para el global y 0,1666864 para los locales.

### Separar aprendizaje local de umbral por dominio

Sin reentrenar se optimizó F1 por dominio para ambas estrategias. El AUC-ROC, el AUC-PR y la AP permanecen iguales porque las puntuaciones son las mismas. El global baja el umbral científico a 0,1268732 y mantiene el de deporte en 0,2131127. Los locales usan 0,1083279 para ciencia y 0,2252148 para deporte.

| Modelo con umbrales por dominio | Accuracy | Precisión | Recall | F1 | FP | Episodios cubiertos |
|---|---:|---:|---:|---:|---:|---:|
| Global | 0,785143 | 0,310433 | 0,537445 | 0,393548 | 1.084 | 115/135 |
| Locales combinados | 0,764286 | 0,282787 | 0,531938 | 0,369266 | 1.225 | 112/135 |
| Local de ciencia y tecnología | 0,762857 | 0,159033 | 0,425170 | 0,231481 | 661 | 29/41 |
| Local de deporte | 0,765714 | 0,388286 | 0,583062 | 0,466146 | 564 | 83/94 |

Con el global, ciencia pasa de 11/41 a 28/41 episodios anticipados, pero de 115 a 471 falsas alertas; precisión 28,13 % → 19,62 % y recall por ventana 15,31 % → 39,12 %. No constituye una mejora automática: cambia el equilibrio entre cobertura y ruido. Maximizar F1 por separado no garantiza maximizar F1 agregado.

**Conclusión:** conservar el global de 37 variables como referencia. Los locales con esta configuración no mejoran el resultado general; para aumentar cobertura científica puede evaluarse una política de umbrales por dominio según el coste de falsas alertas. El AUC total de los locales compara puntuaciones de dos modelos potencialmente en escalas distintas, por lo que también se presentan métricas dentro de cada dominio y su media simple. Cualquier ajuste adicional debe confirmarse temporalmente: la validación ya se ha reutilizado para elegir variables e hipótesis.

Pasaron **36 pruebas**, incluida una prueba independiente que verifica aislamiento de filas de entrenamiento y enrutamiento de predicciones locales. Se verificaron las 12 filas de métricas, avisos de ambas políticas, las 37 columnas de cada modelo y las puntuaciones tras recargar los tres modelos (tolerancia 1e-14). El global reproduce exactamente la referencia anterior. Se inspeccionó visualmente el gráfico AUC/AP. Se conservan ambos sistemas en `models/peak_global_local/`; no se sustituyen los experimentos anteriores.

Reproducción: `C:/Users/joans/anaconda3/python.exe scripts/compare_global_local.py`.

## Experimento completo de 150 artículos

El experimento completo incorpora **110 artículos nuevos** y conserva los 40 del piloto. Deporte, ciencia y tecnología, cine y televisión, música y política aportan **30 artículos cada uno**. Como el plan solo fijaba cuotas por dominio, se asignaron cuotas por subtema antes de descargar las visitas. En los tres dominios nuevos se eligieron cinco subtemas de seis artículos. En deporte y ciencia y tecnología se ampliaron los subtemas del piloto. El sorteo usa semilla 42 sobre un catálogo manual de candidatos y pasa al siguiente candidato del estrato cuando falla la comprobación de elegibilidad o cobertura. [Candidatos y cuotas](data/raw/full/candidates.csv) · [Auditoría del sorteo](data/raw/full/sampling_audit.csv) · [Lista definitiva](data/raw/full/articles.csv)

La API de MediaWiki confirmó los títulos canónicos, los `page_id`, los QID, la ausencia de desambiguaciones y una primera revisión anterior a 2022 para los artículos nuevos. Se descartó *Ranked-choice voting* por dos días sin datos. El CSV final contiene **219.150 observaciones** de 2022 a 2025, con 1.461 fechas por artículo, sin duplicados ni días ausentes. Se usaron visitas de la Wikipedia inglesa con el agente `user`, acceso `all-access` y granularidad diaria. En ASML y Coachella, los intervalos con títulos históricos se verificaron y corrigieron antes de entrenar. Coachella se asigna al título predominante en el día UTC del traslado. El historial de traslados se revisó para esas dos series a partir de discontinuidades detectadas en los recuentos. [API de MediaWiki](https://www.mediawiki.org/wiki/API:Query) · [API de Wikimedia Pageviews](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html) · [Visitas](data/raw/full/pageviews.csv) · [Títulos históricos](data/raw/full/title_history.csv)

Se mantuvo la definición de pico del piloto y el horizonte de siete días. El historial de 2022 sirve de contexto para entrenar con 2023–2024, como en la última fase del piloto. La validación comprende enero–junio de 2025 y el test julio–diciembre de 2025. En cada fila el horizonte completo pertenece a un único periodo. [Recuentos y exclusiones](reports/peak_full/data_summary.json)

| Periodo objetivo | Filas | Ventanas positivas |
|---|---:|---:|
| Entrenamiento, 2023–2024 | 108.750 | 9.342 |
| Validación, enero–junio de 2025 | 26.250 | 2.307 |
| Test, julio–diciembre de 2025 | 26.700 | 2.165 |

Se compararon **22 configuraciones** de Random Forest e HistGradientBoosting, globales y locales, además de las referencias de frecuencia histórica y subida reciente. La rejilla incluyó los predictores temporales estándar con y sin calendario y tres variantes HistGradientBoosting derivadas de la ablación del piloto. Se usaron variables de tráfico y metadatos aplicables a toda la muestra. El calendario de eventos y el catálogo de aniversarios del piloto tenían cobertura desigual entre dominios y se dejaron fuera. La selección usa AP de validación y el umbral que maximiza F1 en validación. Cada estrategia local aplica un único umbral a las predicciones combinadas de sus cinco clasificadores. [Comparación en validación](reports/peak_full/validation_candidates.csv) · [Manifiesto y versiones](models/peak_full/selection.json)

Los modelos y los umbrales se congelan antes de puntuar el segundo semestre. El informe separa los 110 artículos nuevos de los 40 del piloto porque el segundo semestre de estos últimos ya se había examinado en el proyecto. El grupo nuevo evalúa fechas posteriores para artículos presentes en el entrenamiento. [Métricas de test](reports/peak_full/test_summary.csv) · [Predicciones y alertas](reports/peak_full/test_predictions.csv) · [Episodios de test](reports/peak_full/test_episodes.csv) · [Auditoría de test](reports/peak_full/test_audit.json)

### Resultados del modelo completo

Se seleccionó como referencia principal **HistGradientBoosting global con siete variables**. Obtuvo AP de **0,2783** en validación frente a **0,2780** de los cinco HistGradientBoosting locales combinados. Las siete variables son intensidad reciente, visitas respecto al umbral, tráfico relativo del día de la semana, nivel reciente frente a su referencia, tasa anual de inicios, máximo relativo en la semana equivalente del año anterior y tipo de entidad. El umbral global fijado en validación es **0,16697**. [Modelo global](models/peak_full/hist_gradient_boosting_global.joblib) · [Cinco modelos locales](models/peak_full/hist_gradient_boosting_local.joblib)

| Modelo | AP de test | AUC-ROC | Precisión | F1 | Episodios anticipados |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting global | **0,2868** | **0,7401** | 27,1 % | 0,3164 | 187/307 |
| HistGradientBoosting locales | 0,2731 | 0,7219 | 28,6 % | **0,3213** | 163/307 |
| Random Forest global | 0,1937 | 0,6757 | 19,0 % | 0,2541 | 158/307 |
| Random Forest locales | 0,1550 | 0,6473 | 16,3 % | 0,2260 | 160/307 |
| Frecuencia histórica | 0,1690 | 0,6881 | 17,0 % | 0,2525 | 150/307 |
| Subida reciente | 0,1268 | 0,6142 | 14,4 % | 0,2076 | 198/307 |

| Grupo evaluado con el HistGradientBoosting global | AP de test | Episodios anticipados |
|---|---:|---:|
| Deporte | 0,4714 | 106/123 |
| Ciencia y tecnología | 0,1521 | 19/42 |
| Cine y televisión | 0,1282 | 12/40 |
| Música | 0,1668 | 20/52 |
| Política | 0,1512 | 30/50 |
| 40 artículos del piloto | 0,4033 | 94/117 |
| 110 artículos añadidos | 0,2094 | 93/190 |

El global anticipó el 60,9 % de los episodios evaluables con una antelación mediana de siete días y emitió 2.219 falsas alertas por ventana. En los artículos añadidos, la precisión bajó al 23,1 % y la antelación mediana fue de seis días. La ventaja del global en AP agregada convive con una ventaja ligera de los locales en F1 al aplicar los umbrales seleccionados.

Pasaron las 36 pruebas del repositorio. También se verificaron las cuotas, la cobertura de fechas, los cortes temporales, los hashes y la reproducción de las puntuaciones y alertas al recargar los modelos guardados.

Los CSV descargados ya están guardados en `data/raw/full/`. Para volver a descargarlos se puede ejecutar `python -m scripts.download_full_peak_data`. Para reconstruir el dataset, entrenar y evaluar con los datos guardados se usa `python -m scripts.train_full_peak_models`. La ejecución se hizo con Python 3.14.8, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0 y threadpoolctl 3.7.0.

## Presentación para clase · 9 de diciembre de 2026

Se preparó una presentación en catalán de 19 diapositivas, con navegación por teclado, pantalla completa, modo lectura y guion de exposición. El archivo [WIKIFAME_PRESENTACIO.html](presentacio/WIKIFAME_PRESENTACIO.html) integra fuentes e imágenes para abrirlo sin conexión y sin PowerPoint. [Paquete con guion e instrucciones](presentacio/WIKIFAME_PRESENTACIO.zip).

Se incorporaron los tres gráficos originales de `shap_values` (acierto, falsa alarma y falso negativo por ventana), las métricas del experimento completo y la simulación del medio digital con coste de 100 euros por artículo. Se distinguieron cobertura de episodios y precisión por ventana, puntuación y probabilidad calibrada, e ingresos supuestos y picos observados. El caso McLaren se describe como una ventana no detectada, sin afirmar que todas las ventanas del episodio fallaran.

El diseño toma como referencia las tipografías Source Serif e Inter, el fondo claro y los acentos azules de la web QAOA/TSP indicada por el usuario. No se modificaron modelos, datos, umbrales ni predicciones, y no se recalculó SHAP. No procede una comparación de nuevas métricas. Se comprobó sintaxis JavaScript, 19 diapositivas y todas las referencias locales; no se pudo inspeccionar visualmente en navegador porque el servicio de acceso no estaba disponible. La publicación externa quedó bloqueada por revisión automática de permisos; se entrega la versión local.
