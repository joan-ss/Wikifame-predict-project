# Resultados de The Dynamics of Fame

## 1. Predicción de picos de visitas

El proyecto estima cada día si un artículo de Wikipedia en inglés iniciará un pico de visitas en los siete días siguientes. El experimento completo reúne **150 artículos** y **219.150 observaciones diarias** de 2022 a 2025. Incluye los 40 artículos del piloto y 110 incorporados después, con 30 artículos en cada uno de los cinco temas. Los modelos se entrenaron con datos de 2023–2024, utilizando las visitas de 2022 como historial. Las configuraciones y los umbrales se eligieron con datos del primer semestre de 2025 y se aplicaron en el segundo semestre. [Diseño del experimento](PROGRESO.md#experimento-completo-de-150-artículos)

### Modelo global y modelos especializados

La referencia principal fue un **HistGradientBoosting global con siete variables**, entrenado conjuntamente con los 150 artículos. La estrategia especializada entrenó un HistGradientBoosting por tema y aplicó un umbral común a las puntuaciones de los cinco modelos. AP significa precisión promedio y resume la capacidad de ordenar las ventanas diarias según su riesgo de pico. Un episodio se cuenta como anticipado si tuvo al menos una alerta en los siete días anteriores a su inicio.

| Ámbito de evaluación | AP del global | AP de los especializados | Picos anticipados por el global | Picos anticipados por los especializados |
|---|---:|---:|---:|---:|
| **Total · 150 artículos** | **0,2868** | 0,2731 | **187/307 (60,9 %)** | 163/307 (53,1 %) |
| Deporte | **0,4714** | 0,4625 | 106/123 | **110/123** |
| Ciencia y tecnología | **0,1521** | 0,1384 | **19/42** | 13/42 |
| Cine y televisión | **0,1282** | 0,1203 | **12/40** | 4/40 |
| Música | **0,1668** | 0,1666 | **20/52** | 16/52 |
| Política | **0,1512** | 0,1096 | **30/50** | 20/50 |

En la primera fila, las métricas de los especializados se calculan sobre sus predicciones combinadas. Los denominadores de la cobertura incluyen los episodios evaluables. [Métricas por modelo y tema](reports/peak_full/test_summary.csv) · [Evaluación por episodio](reports/peak_full/test_episodes.csv)

### Comparación con Random Forest y reglas sencillas

| Modelo o regla | AP | AUC-ROC | Precisión por alerta | F1 | Falsas alertas | Picos anticipados |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting global | **0,2868** | **0,7401** | 27,1 % | 0,3164 | 2.219 | 187/307 |
| HistGradientBoosting especializados | 0,2731 | 0,7219 | **28,6 %** | **0,3213** | **1.978** | 163/307 |
| Random Forest global | 0,1937 | 0,6757 | 19,0 % | 0,2541 | 3.571 | 158/307 |
| Random Forest especializados | 0,1550 | 0,6473 | 16,3 % | 0,2260 | 4.098 | 160/307 |
| Frecuencia histórica de picos | 0,1690 | 0,6881 | 17,0 % | 0,2525 | 5.170 | 150/307 |
| Subida reciente de visitas | 0,1268 | 0,6142 | 14,4 % | 0,2076 | 4.735 | **198/307** |

La precisión por alerta y el F1 se calculan por ventana diaria. Varias alertas pueden anticipar el mismo episodio. Entre los episodios anticipados por el HistGradientBoosting global, la antelación mediana fue de **7 días**. [Métricas de prueba](reports/peak_full/test_summary.csv)

### Resultados en los artículos incorporados después del piloto

| Grupo | Artículos | AP del global | Precisión por alerta | Picos anticipados | Antelación mediana |
|---|---:|---:|---:|---:|---:|
| Piloto | 40 | 0,4033 | 31,0 % | 94/117 (80,3 %) | 7 días |
| Incorporados después | 110 | 0,2094 | 23,1 % | 93/190 (48,9 %) | 6 días |

El segundo semestre de los 40 artículos del piloto ya se había examinado en fases anteriores. Los 110 artículos incorporados después permiten evaluar fechas posteriores para artículos con historial de entrenamiento. [Desglose y protocolo de prueba](PROGRESO.md#experimento-completo-de-150-artículos)

## 2. Simulación editorial

La simulación aplicó las puntuaciones del HistGradientBoosting global a los **110 artículos incorporados después del piloto**. Cada semana, un medio podía preparar artículos sobre temas que superaran un umbral de puntuación, con un coste supuesto de **100 € por artículo**, un presupuesto semanal y una espera mínima de siete días entre acciones sobre el mismo tema. Se asignaba un ingreso fijo si el tema iniciaba un pico en los siete días siguientes. El umbral que maximizaba el saldo se eligió en validación y se aplicó al periodo de prueba de 26 semanas. [Método de simulación](resultados_simulacion1.md#cómo-se-hizo)

| Resultado en prueba | Medio pequeño | Medio grande |
|---|---:|---:|
| Presupuesto semanal | 300 € | 2.400 € |
| Ingreso supuesto por acierto | 300 € | 600 € |
| Umbral elegido en validación | 0,39 | 0,25 |
| Artículos preparados | 51 | 182 |
| Aciertos | 23 (45,1 %) | 52 (28,6 %) |
| Acciones sin pico | 28 | 130 |
| Gasto total | 5.100 € | 18.200 € |
| Ingreso simulado | 6.900 € | 31.200 € |
| **Saldo simulado** | **+1.800 €** | **+13.000 €** |
| Peor semana observada | −300 € | −500 € |
| Semanas con pérdidas | 3 de 26 | 4 de 26 |

### Comparación de reglas de decisión

| Regla | Medio pequeño | Medio grande |
|---|---:|---:|
| HistGradientBoosting con umbral elegido por saldo | **+1.800 €** | **+13.000 €** |
| Frecuencia histórica de picos | 0 € | −1.400 € |
| Subida reciente de visitas | 0 € | 0 € |
| No preparar artículos | 0 € | 0 € |

### Interpretación

- **Ambos medios superaron la tasa de acierto necesaria para cubrir sus costes.** Con los ingresos supuestos, el medio pequeño necesitaba acertar en el 33,3 % de sus acciones y alcanzó el 45,1 %. El grande necesitaba el 16,7 % y alcanzó el 28,6 %.
- **El presupuesto y el ingreso por acierto influyeron por separado.** Con el ingreso fijo en 300 €, subir el presupuesto semanal de 300 € a 2.400 € aumentó los aciertos de 23 a 33 y el saldo de 1.800 € a 2.600 €. Con el presupuesto de 2.400 €, subir el ingreso por acierto a 600 € favoreció bajar el umbral de 0,37 a 0,25.
- **El saldo acumulado positivo coexistió con pérdidas semanales.** Los picos se observaron en Wikipedia y los costes e ingresos son supuestos de la simulación. Las cifras estiman el resultado de cada política en este histórico bajo esos supuestos. [Resultados y sensibilidad a los supuestos](resultados_simulacion1.md)

## 3. Conclusiones

1. **El modelo global fue la referencia para priorizar temas.** Obtuvo la mayor AP y el mayor AUC-ROC de la comparación. Frente a los especializados, anticipó 24 episodios adicionales. Los especializados lograron una precisión por alerta y un F1 ligeramente mayores con sus umbrales de validación. La regla de subida reciente detectó 11 episodios más que el global a costa de 2.516 falsas alertas adicionales.
2. **El rendimiento varió por tema y grupo de artículos.** El global anticipó el 86,2 % de los picos evaluables en deporte y el 30,0 % en cine y televisión. Deporte fue el único tema donde el especializado anticipó más episodios. La cobertura del global bajó del 80,3 % en el piloto al 48,9 % en los artículos incorporados después, lo que condiciona la interpretación del 60,9 % agregado.
3. **La decisión editorial depende del coste de actuar y del valor de acertar.** El umbral elegido para maximizar el saldo en validación dio un saldo positivo en prueba en los dos escenarios. La rentabilidad observada depende del presupuesto, del ingreso supuesto por acierto y de los picos de Wikipedia en el periodo evaluado.
