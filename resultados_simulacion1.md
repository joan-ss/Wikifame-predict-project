# Resultados de la simulación 1

La simulación estima qué habría pasado si dos medios hubieran usado el mismo modelo para decidir qué artículos preparar con un presupuesto semanal. Al elegir el umbral que daba el mejor saldo en validación, el **medio pequeño obtuvo +1.800 €** y el **medio grande +13.000 €** en el periodo de prueba. Los picos se observaron en Wikipedia y los importes son supuestos del ejercicio.

## Qué significa cada umbral

- **Umbral de visitas.** Se calcula para cada artículo y día con las visitas de los 30 días anteriores. Si las visitas reales superan ese límite y el día anterior fue normal, el dataset registra el inicio de un pico. [Definición de los picos](PROGRESO.md#paso-3-días-altos-e-inicios-de-episodios)
- **Umbral de predicción.** Es la puntuación mínima del modelo para considerar preparar un artículo. Por ejemplo, con un corte de 0,39, una puntuación de 0,42 permite actuar si queda presupuesto. Bajar este corte permite considerar más temas y mantiene la misma definición de pico del dataset.

## Costes, recompensas y presupuesto

Preparar un artículo cuesta **100 €**. La acción cuenta como acierto si empieza al menos un pico en su tema durante los siete días siguientes. Se asigna un ingreso fijo por acierto, con independencia del tamaño del pico. Una acción fallida deja un saldo de **−100 €** y dejar pasar un tema suma **0 €**.

| Supuesto | Medio pequeño | Medio grande |
|---|---:|---:|
| Presupuesto semanal | 300 € | 2.400 € |
| Máximo de artículos por semana | 3 | 24 |
| Ingreso por acierto | 300 € | 600 € |
| Saldo de un acierto tras pagar el artículo | +200 € | +500 € |

Los ingresos de 300 € y 600 € representan dos escenarios para comprobar cómo cambia la decisión cuando acertar vale más. Con 300 € se cubren los costes con un acierto de cada tres acciones. Con 600 € basta uno de cada seis.

## Cómo se hizo

1. Se reutilizaron las puntuaciones de HistGradientBoosting global para **110 artículos de Wikipedia** que ya estaban presentes en el entrenamiento. La validación tuvo **19.250 predicciones**, emitidas del 31 de diciembre de 2024 al 23 de junio de 2025. La prueba tuvo **19.580**, emitidas del 30 de junio al 24 de diciembre de 2025. Cada predicción dispone de siete días completos para comprobar el resultado.
2. Se recorrió cada periodo día a día. Primero se consideraron los temas con mayor puntuación. Se preparó un artículo si alcanzaba el corte, quedaba presupuesto semanal y habían pasado al menos siete días desde la última acción sobre el mismo tema. El presupuesto se reinició cada lunes y el saldo se anotó en la semana de la decisión.
3. En validación se probaron cortes de 0 a 1 en pasos de 0,01 y la opción de no actuar. Se eligió el corte con mayor saldo para cada combinación de presupuesto e ingreso. En caso de empate, se eligió el corte más alto.
4. Se aplicaron los cortes elegidos al periodo posterior y se calcularon el saldo total, la peor semana y el número de semanas con pérdidas. [Predicciones de validación](reports/peak_full/validation_predictions.csv) · [Predicciones de prueba](reports/peak_full/test_predictions.csv) · [Código de la simulación](SIMULACION_UMBRAL_Y_RIESGO.md#cómo-repetir-los-cálculos)

## Resultados en el periodo de prueba

| Resultado | Medio pequeño | Medio grande |
|---|---:|---:|
| Umbral elegido en validación | 0,39 | 0,25 |
| Artículos preparados | 51 | 182 |
| Aciertos | 23 | 52 |
| Acciones sin pico | 28 | 130 |
| Gasto total | 5.100 € | 18.200 € |
| Ingreso simulado | 6.900 € | 31.200 € |
| **Saldo simulado** | **+1.800 €** | **+13.000 €** |
| Peor semana observada | −300 € | −500 € |
| Semanas con pérdidas | 3 de 26 | 4 de 26 |
| Pérdida máxima semanal si se agota el presupuesto y fallan todos los artículos | 300 € | 2.400 € |

### Comparación con otras formas de elegir temas

| Regla de decisión | Medio pequeño | Medio grande |
|---|---:|---:|
| Modelo con umbral elegido por saldo | +1.800 € | +13.000 € |
| Modelo con el umbral original elegido por F1 | −300 € | +6.900 € |
| Frecuencia histórica de picos | 0 € | −1.400 € |
| Subida reciente de visitas | 0 € | 0 € |
| No preparar artículos | 0 € | 0 € |

Con el umbral original de F1, el medio pequeño consiguió dos aciertos adicionales, pero preparó 27 artículos más. Los dos aciertos sumaron 600 € de ingreso y los artículos adicionales costaron 2.700 €. Las reglas sencillas también podían elegir no actuar en validación, lo que explica sus saldos de 0 €.

### Efecto del presupuesto y del ingreso por acierto

| Presupuesto semanal | Ingreso por acierto | Umbral | Aciertos | Saldo simulado |
|---:|---:|---:|---:|---:|
| 300 € | 300 € | 0,39 | 23 | +1.800 € |
| 2.400 € | 300 € | 0,37 | 33 | +2.600 € |
| 300 € | 600 € | 0,39 | 23 | +8.700 € |
| 2.400 € | 600 € | 0,25 | 52 | +13.000 € |

Con un ingreso fijo de 300 € por acierto, aumentar el presupuesto permitió aprovechar 10 picos más en este histórico. Con el presupuesto de 2.400 €, subir el ingreso a 600 € favoreció un umbral más bajo. Los resultados describen este histórico y dependen de los costes e ingresos supuestos.
