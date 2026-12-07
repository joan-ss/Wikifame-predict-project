# ¿En qué temas invertirías con los avisos del modelo?

Imagina que diriges un periódico digital. **Preparar un artículo te cuesta 100 €** y quieres elegir temas que van a despertar interés pronto. El modelo te da cada día una puntuación para cada tema. Cuanto mayor sea la puntuación, más arriba queda el tema en tu lista de candidatos.

La simulación plantea una pregunta: **si hubieras seguido los avisos del modelo con tu presupuesto, ¿habrías elegido mejor dónde gastar?**

## Un día de ejemplo

Te sitúas en un día del pasado. En ese momento tienes las puntuaciones de la segunda columna. Decides en qué temas invertir y luego compruebas qué pasó en los siete días siguientes. La última columna solo se usa para evaluar tus decisiones.

| Tema | Puntuación del modelo ese día | ¿Empezó un pico en los 7 días siguientes? |
|---|---:|---|
| Fórmula 1 | 0,42 | Sí |
| Una película | 0,31 | No |
| Un cantante | 0,27 | Sí |

- **El medio pequeño actúa a partir de 0,39.** Solo prepara el artículo de Fórmula 1. Gasta 100 € y, como hubo un pico, le asignamos 300 € de ingreso en la simulación. Le quedan **200 € de saldo**. El pico del cantante se le escapa.
- **El medio grande actúa a partir de 0,25.** Prepara los tres artículos. Gasta 300 € y le asignamos 600 € por cada uno de los dos aciertos. Le quedan **900 € de saldo**. Dentro de ese cálculo, los 100 € dedicados a la película se pierden.

El **umbral de decisión** es ese corte a partir del cual el medio considera gastar. Por ejemplo, 0,42 supera el umbral 0,39. Son puntuaciones del modelo. El proyecto aplica aparte una regla a las visitas observadas para decidir si realmente empezó un pico. [Cómo se definen los picos en el proyecto](PROGRESO.md#paso-3-días-altos-e-inicios-de-episodios)

## Cómo pasamos del ejemplo a seis meses

Usamos las puntuaciones guardadas y los picos que se observaron en **110 artículos de Wikipedia** añadidos después del piloto. Los artículos ya estaban presentes en el entrenamiento. Lo que cambia entre la selección del umbral y la prueba son las fechas. [Predicciones del primer semestre](reports/peak_full/validation_predictions.csv) · [Predicciones del segundo semestre](reports/peak_full/test_predictions.csv)

Por cada día del histórico hacemos lo mismo:

1. **Miramos las puntuaciones de ese día.** Empezamos por la más alta. Si dos temas empatan, usamos su identificador de artículo para ordenar.
2. **Elegimos dónde gastar.** Un tema puede recibir una inversión si alcanza el umbral y queda presupuesto esa semana. Después de invertir en un tema, esperamos siete días antes de volver a hacerlo. Así, dos acciones sobre el mismo tema cubren periodos distintos y un mismo pico solo puede justificar una acción.
3. **Comprobamos qué pasó.** Si empezó al menos un pico en los siete días después de la acción, la contamos como un acierto. Si no empezó ninguno, se pierden los 100 € de preparación. Si dejamos pasar un tema, esa decisión suma cero euros.
4. **Sumamos ingresos y restamos costes.** Para el cálculo semanal, anotamos el ingreso y el coste en la semana en que se decidió preparar el artículo.

Usamos **enero a junio de 2025** para probar distintos cortes y quedarnos con el que deja más saldo para cada perfil. Después aplicamos esos cortes **de julio a diciembre de 2025**. El resultado del segundo semestre nos permite comprobar qué tal funcionó la decisión en fechas posteriores a las que usamos para elegirla.

## Qué cambia entre el medio pequeño y el grande

Estos son los importes que suponemos para el ejercicio. En los dos perfiles, preparar un artículo cuesta 100 €.

| Supuesto | Medio pequeño | Medio grande |
|---|---:|---:|
| Presupuesto semanal | 300 € | 2.400 € |
| Máximo de artículos que puede preparar por semana | 3 | 24 |
| Ingreso por cada acierto | 300 € | 600 € |
| Pérdida por cada acción sin pico | 100 € | 100 € |

El medio pequeño necesita **un acierto de cada tres acciones** para cubrir sus costes. En el grande, un acierto paga seis acciones porque le hemos asignado un ingreso mayor por cada pico. Además, su presupuesto le permite probar más temas. El tamaño describe a los dos medios del ejemplo. Para un cliente concreto, usaríamos su presupuesto y el ingreso que espera obtener cuando acierta.

## Qué pasó en el segundo semestre

| Resultado | Medio pequeño | Medio grande |
|---|---:|---:|
| Umbral elegido en el primer semestre | 0,39 | 0,25 |
| Artículos preparados | 51 | 182 |
| Acciones con pico posterior | 23 | 52 |
| Acciones sin pico posterior | 28 | 130 |
| Gasto total | 5.100 € | 18.200 € |
| Ingreso simulado | 6.900 € | 31.200 € |
| **Saldo simulado** | **+1.800 €** | **+13.000 €** |
| Peor semana observada | −300 € | −500 € |
| Semanas con pérdidas | 3 de 26 | 4 de 26 |

El medio grande aprovechó más picos y pagó por más artículos que quedaron sin pico. El pequeño acertó en **23 de 51** acciones, alrededor del 45 %. El grande acertó en **52 de 182**, alrededor del 29 %. Las dos estrategias salieron a cuenta con los ingresos que les asignamos.

El tope semanal también sirve para responder **cuánto podría perder el cliente en una semana mala**. Si agota su presupuesto y falla en todos los temas, el pequeño puede perder hasta 300 € y el grande hasta 2.400 €. La tabla muestra cuánto perdieron en su peor semana en este histórico.

## ¿Fue útil el modelo?

Para saberlo, hicimos la misma simulación con otras formas de elegir temas. Cada opción tuvo el mismo presupuesto y los mismos costes e ingresos dentro de cada perfil.

| Cómo elegimos los temas | Saldo del medio pequeño | Saldo del medio grande |
|---|---:|---:|
| **Modelo con umbral elegido por saldo** | **+1.800 €** | **+13.000 €** |
| Modelo con el umbral original de F1 | −300 € | +6.900 € |
| Priorizar temas que solían tener más picos | 0 € | −1.400 € |
| Priorizar temas cuyas visitas ya estaban subiendo | 0 € | 0 € |
| No preparar artículos | 0 € | 0 € |

El corte original del proyecto se eligió con **F1**, una métrica que combina cuántos avisos aciertan y cuántas ventanas con pico se detectan. Con ese corte, el medio pequeño acierta dos veces más, pero prepara **27 artículos adicionales**. Esos dos aciertos aportan 600 € y preparar esos 27 artículos cuesta 2.700 €. El ejemplo muestra por qué vale la pena elegir el umbral pensando también en cuánto cuesta actuar. Las reglas sencillas podían elegir quedarse sin actuar en el primer semestre. Por eso algunas filas tienen saldo cero. [Reglas de referencia](scripts/evaluate_peak_baselines.py) · [Resultados y umbrales del experimento original](reports/peak_full/test_summary.csv)

## ¿Qué pasa si cambiamos solo el presupuesto?

Los dos perfiles iniciales tienen presupuestos diferentes y también ganan cantidades distintas por acierto. Para ver qué aporta cada supuesto, probamos las cuatro combinaciones con el mismo modelo. En cada caso elegimos el corte en el primer semestre y calculamos el saldo en el segundo.

| Presupuesto semanal | Ingreso por acierto | Umbral | Aciertos | Saldo simulado |
|---:|---:|---:|---:|---:|
| 300 € | 300 € | 0,39 | 23 | +1.800 € |
| 2.400 € | 300 € | 0,37 | 33 | +2.600 € |
| 300 € | 600 € | 0,39 | 23 | +8.700 € |
| 2.400 € | 600 € | 0,25 | 52 | +13.000 € |

Si cada acierto vale **300 €**, subir el presupuesto permite aprovechar **10 picos más** en este histórico. Si mantenemos el presupuesto alto y duplicamos el ingreso por acierto, compensa bajar más el umbral y preparar más artículos. Cuando el presupuesto se queda en 300 €, cambiar el ingreso por acierto deja iguales el umbral y las acciones elegidas en este experimento.

## Cómo contarlo en la defensa

> Nos pusimos en el lugar de un medio que tiene que decidir cada día qué artículos preparar. Usamos el mismo modelo para los dos clientes. Elegimos un umbral para cada presupuesto con el primer semestre y lo probamos con el segundo. En los dos ejemplos, ajustar el umbral a lo que cuesta actuar y a lo que vale acertar dejó mejor saldo que usar el umbral original.

Para acompañarlo bastaría con mostrar **el ejemplo de los tres temas** y **el saldo acumulado semana a semana** de cada perfil. Al lado de la gráfica pondría la peor semana y el gasto máximo permitido. Así se ve cuánto habría rendido cada política y cuánto dinero exponía el medio.

Los picos se observaron en Wikipedia. **Los euros son supuestos.** La simulación muestra qué habría ocurrido con estas reglas y estos importes. Para estimar lo que ganaría un medio real, necesitamos sus propios costes e ingresos y una prueba en fechas posteriores. El segundo semestre ya aparecía en informes previos del proyecto, así que este ejercicio sirve como prueba retrospectiva. [Resultados originales por grupo](reports/peak_full/test_summary.csv)

## Cómo repetir los cálculos

El código prueba cortes de 0 a 1 en pasos de 0,01. Para la regla de subida reciente, cuya puntuación usa otra escala, prueba de 0 a 4. En caso de empate de saldo, elige el corte mayor. También prueba la opción de no actuar, representada por `inf`. El presupuesto se reinicia cada lunes.

El ejemplo de Fórmula 1 es ilustrativo. Las tablas de resultados salen de los **19.250 casos** del primer semestre y los **19.580** del segundo. En cada fila se observa una fecha y un artículo, con siete días completos para comprobar si hubo pico. El saldo del segundo semestre abarca 26 semanas con predicciones, algunas parciales.

<details>
<summary>Código de la simulación en Python</summary>

Cópialo y ejecútalo desde la raíz del proyecto. Cada resultado muestra aciertos, acciones sin pico, saldo, peor semana y semanas con pérdidas, en ese orden. Los importes se expresan en euros.

```python
import csv
from collections import defaultdict
from datetime import date
from math import inf
from pathlib import Path

reports = Path("reports/peak_full")
model = "hist_gradient_boosting_global"


def read_predictions(split, cohort=None):
    rows = defaultdict(list)
    suffix = "score" if split == "test" else "probability"
    with (reports / f"{split}_predictions.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            article = int(row["page_id"])
            if split == "test" and row["cohort"] != "new":
                continue
            if cohort is not None and article not in cohort:
                continue
            day = date.fromisoformat(row["date"])
            rows[day].append((
                article, int(row["peak_next_7d"]),
                float(row[f"{model}_{suffix}"]), float(row["recent_rise_score"]),
                float(row["historical_frequency_score"]),
            ))
    return rows


def order_by_score(rows, score_column):
    return [
        (day, sorted(rows[day], key=lambda row: (-row[score_column], row[0])))
        for day in sorted(rows)
    ]


def simulate(ordered_rows, score_column, threshold, max_actions, gross):
    last_action = {}
    weekly_actions = defaultdict(int)
    weekly_net = defaultdict(int)
    hits = misses = 0

    for day, rows in ordered_rows:
        week = day.isocalendar()[:2]
        weekly_net[week] += 0
        for row in rows:
            if weekly_actions[week] >= max_actions or row[score_column] < threshold:
                break
            article, positive = row[:2]
            today = day.toordinal()
            if today - last_action.get(article, today - 7) < 7:
                continue
            last_action[article] = today
            weekly_actions[week] += 1
            hits += positive
            misses += 1 - positive
            weekly_net[week] += gross * positive - 100

    return hits, misses, sum(weekly_net.values()), min(weekly_net.values()), sum(
        net < 0 for net in weekly_net.values()
    )


test = read_predictions("test")
cohort = {row[0] for rows in test.values() for row in rows}
validation = read_predictions("validation", cohort)
for score_column, name, grid_max in ((2, "modelo", 1), (3, "subida reciente", 4), (4, "frecuencia histórica", 1)):
    full_validation = order_by_score(validation, score_column)
    full_test = order_by_score(test, score_column)
    grid = [i / 100 for i in range(grid_max * 100 + 1)] + [inf]
    for max_actions, gross in ((3, 300), (24, 600), (24, 300), (3, 600)):
        threshold = max(
            grid,
            key=lambda t: (
                simulate(full_validation, score_column, t, max_actions, gross)[2], t
            ),
        )
        print(name, max_actions, gross, threshold,
              simulate(full_validation, score_column, threshold, max_actions, gross),
              simulate(full_test, score_column, threshold, max_actions, gross))

print(len(cohort), min(validation), max(validation), sum(map(len, validation.values())),
      min(test), max(test), sum(map(len, test.values())))

for max_actions, gross in ((3, 300), (24, 600)):
    print("modelo F1", max_actions, gross,
          simulate(order_by_score(test, 2), 2, 0.16697136627988438, max_actions, gross))
```

</details>
