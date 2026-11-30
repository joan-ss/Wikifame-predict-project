"""Build a standalone, offline report from existing validation results."""

import csv
import json
import math
from argparse import ArgumentParser
from datetime import date, timedelta
from html import escape
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def case_plots(articles, predictions, daily):
    output = []
    keys = {(r["page_id"], r["date"]): r for r in predictions}
    for page_id in ("1401596", "5024887", "2150841", "37837437"):
        rows = [r for r in daily if r["page_id"] == page_id and "2025-06-30" <= r["date"] <= "2025-12-31"]
        maximum = max(math.log1p(max(float(r["views"]), float(r["threshold"] or 0))) for r in rows)
        def x(i):
            return 45 + i * 810 / (len(rows)-1)
        def y(value):
            return 220 - math.log1p(float(value)) / maximum * 190
        svg = '<svg viewBox="0 0 880 280" role="img" aria-label="Visites, llindar, inicis i alertes" style="width:100%;min-width:540px">'
        for field, color, dash in [("views", "#245bd6", ""), ("threshold", "#b66818", 'stroke-dasharray="5 4"')]:
            points = " ".join(f'{x(i):.1f},{y(r[field]):.1f}' for i, r in enumerate(rows) if r[field])
            svg += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.6" {dash}/>'
        for i, row in enumerate(rows):
            if row["peak_start"] == "1":
                svg += f'<circle cx="{x(i):.1f}" cy="{y(row["views"]):.1f}" r="4" fill="#a52c4b"><title>Inici {row["date"]}: {row["views"]} visites</title></circle>'
            prediction = keys.get((page_id, row["date"]))
            if prediction and prediction["random_forest_global_alert"] == "1":
                svg += f'<path d="M{x(i):.1f} 237v10" stroke="#087f80" stroke-width="2"><title>Alerta emesa {row["date"]}</title></path>'
            if row["date"].endswith("-01"):
                svg += f'<text x="{x(i):.1f}" y="270" text-anchor="middle" font-size="13">{row["date"][5:7]}/2025</text>'
        svg += '</svg>'
        output.append(f'<div class="card" style="margin-top:16px"><h3>{escape(articles[page_id]["title"])}</h3><div class="scroll">{svg}</div></div>')
    return "".join(output)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def history_predictions():
    selection = json.loads((ROOT / "models/peak_risk/selection.json").read_text(encoding="utf-8"))
    threshold = selection["selected"]["validation"]["threshold"]
    reports = ROOT / "reports/peak_risk"
    predictions = {}
    for filename, period in (("validation_predictions.csv", "Validación"),
                             ("late_2025_predictions.csv", "Test histórico")):
        for row in read_csv(reports / filename):
            key = row["page_id"], row["date"]
            day = date.fromisoformat(row["date"])
            if (key in predictions or row["target_start"] != str(day + timedelta(days=1))
                    or row["target_end"] != str(day + timedelta(days=7))):
                raise ValueError(f"Duplicate prediction or invalid horizon: {key}")
            score = float(row["selected_score"])
            predictions[key] = [score, score >= threshold, period]
    return predictions


def article_history():
    try:
        from .build_peak_context_dataset import daily_states_from_pageviews, load_history
        from .build_peak_episodes import collect_episodes
        from .build_peak_prediction_dataset import read_articles
    except ImportError:
        from build_peak_context_dataset import daily_states_from_pageviews, load_history
        from build_peak_episodes import collect_episodes
        from build_peak_prediction_dataset import read_articles

    raw = ROOT / "data/raw"
    articles = read_articles(raw / "articles.csv")
    series = load_history(raw, articles)
    states = list(daily_states_from_pageviews(series))
    predictions = history_predictions()
    days, episodes = defaultdict(list), defaultdict(list)
    for page_id, day, views, threshold, high, start in states:
        day = str(day)
        days[page_id].append([day, views, threshold, high, start, predictions.pop((page_id, day), None)])
    if predictions:
        raise ValueError("Some predictions lack an observed article and issue date")
    for page_id, start, end in collect_episodes(states):
        episodes[page_id].append([str(start), str(end)])
    return [dict(page_id=page_id, title=article["title"], domain=article["domain"],
                 topic=article["topic"], days=days[page_id], episodes=episodes[page_id])
            for page_id, article in articles.items()]


def block_permutations(frame, rng, repeats, days=7):
    import numpy as np

    by_length = defaultdict(list)
    for positions in frame.groupby("page_id", sort=False).indices.values():
        for offset in range(0, len(positions), days):
            block = positions[offset:offset + days]
            by_length[len(block)].append(block)
    for _ in range(repeats):
        permutation = np.arange(len(frame))
        for blocks in by_length.values():
            intervals = np.asarray(blocks)
            permutation[intervals] = intervals[rng.permutation(len(intervals))]
        yield permutation


def feature_importance(repeats=10):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    from threadpoolctl import threadpool_limits

    try:
        from .peak_risk_features import FEATURE_GROUPS
        from .train_peak_risk import MODEL_DIR, PROCESSED, REPORT_DIR, input_hash, load_late_2025
    except ImportError:
        from peak_risk_features import FEATURE_GROUPS
        from train_peak_risk import MODEL_DIR, PROCESSED, REPORT_DIR, input_hash, load_late_2025

    manifest = json.loads((MODEL_DIR / "selection.json").read_text(encoding="utf-8"))
    for name, digest in manifest["inputs"].items():
        if input_hash(PROCESSED / name) != digest:
            raise ValueError(f"Model selection input has changed: {name}")
    model = joblib.load(MODEL_DIR / "selected.joblib")
    frame = load_late_2025().reset_index(drop=True)
    reference = pd.read_csv(REPORT_DIR / "late_2025_predictions.csv",
                            dtype={"page_id": str}, float_precision="round_trip")
    pd.testing.assert_frame_equal(frame[["page_id", "date"]], reference[["page_id", "date"]])
    y = frame["peak_next_7d"].to_numpy()
    metrics = {"auc": roc_auc_score, "ap": average_precision_score}

    preprocessing = model.named_steps["preprocessing"]
    columns = {name: list(fields) for name, _, fields in preprocessing.transformers_ if name != "remainder"}
    added = manifest["selected"]["predictors_added"]
    groups = {
        "Historial original": [field for field in columns["numeric"] if field not in added],
        "Metadatos": columns["categorical"],
        "Contexto": columns.get("context", []),
        "Estado del tráfico": [field for field in FEATURE_GROUPS["traffic"] if field in added],
        "Recurrencia": [field for field in FEATURE_GROUPS["recurrence"] if field in added],
    }
    individuals = [(field, [field], group) for group, fields in groups.items() for field in fields]
    if {name for name, _, _ in individuals} != {field for fields in columns.values() for field in fields}:
        raise ValueError("The report must cover every predictor used by the model")
    tasks = {"variables": individuals,
             "groups": [(group, fields, group) for group, fields in groups.items() if fields]}
    permutations = list(block_permutations(frame, np.random.default_rng(42), repeats))
    data = {}
    with threadpool_limits(limits=2):
        original = model.predict_proba(frame)[:, 1]
        np.testing.assert_allclose(original, reference["selected_score"], rtol=0, atol=1e-14)
        benchmark = {name: float(metric(y, original)) for name, metric in metrics.items()}
        for level, items in tasks.items():
            rows = []
            for label, fields, group in items:
                drops = {name: [] for name in metrics}
                modified = frame.copy()
                for indices in permutations:
                    modified[fields] = frame[fields].iloc[indices].set_axis(frame.index)
                    scores = model.predict_proba(modified)[:, 1]
                    for name, metric in metrics.items():
                        drops[name].append(benchmark[name] - metric(y, scores))
                rows.append(dict(label=label, group=group, fields=fields, metrics={
                    name: dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
                    for name, values in drops.items()
                }))
            data[level] = rows
    return dict(**data, baseline=benchmark, rows=len(frame), repeats=repeats,
                candidate=manifest["selected"]["name"])


ANALYSIS_STYLE = """
:root {
  color-scheme: light;
  --background: #f0f4f8; --paper: #fff; --ink: #17283e;
  --muted: #4c6179; --line: #dbe4ed; --blue: #2057ad;
  --red: #af3155; --amber: #8a5400; --soft: #eaf1fa;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--background); color: var(--ink); font: 16px/1.55 system-ui, sans-serif; }
main { max-width: 1200px; margin: auto; padding: 32px 24px 60px; }
header { background: #172e4b; color: white; }
header > div { max-width: 1200px; padding: 40px 24px 34px; margin: auto; }
header p { color: #c9dbef; max-width: 760px; margin-bottom: 0; }
h1 { font-size: clamp(30px, 5vw, 50px); margin: 0; letter-spacing: -.04em; line-height: 1.1; }
h2 { margin: 0 0 10px; font-size: 23px; letter-spacing: -.02em; }
p { margin: 8px 0 16px; }
.card { background: var(--paper); border: 1px solid var(--line); border-radius: 15px; padding: 20px; margin-bottom: 18px; }
.controls, .legend { display: flex; flex-wrap: wrap; gap: 12px 18px; align-items: end; }
.controls { margin-bottom: 18px; }
label { display: grid; gap: 5px; font-size: 14px; font-weight: 650; }
select, input, button { font: inherit; color: inherit; border: 1px solid #a8b9cd; border-radius: 7px; min-height: 42px; padding: 7px 10px; background: white; }
select, button { cursor: pointer; }
:focus-visible { outline: 3px solid var(--blue); outline-offset: 3px; }
.legend { color: var(--muted); font-size: 14px; margin-bottom: 12px; }
.legend i { display: inline-block; margin-right: 5px; width: 16px; height: 9px; vertical-align: middle; border-radius: 2px; }
.stats { display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 4px 0 16px; }
.stats div { background: var(--soft); padding: 8px 15px; border-radius: 8px; min-width: 130px; }
.stats strong { display: block; font-size: 24px; line-height: 1.2; }
.muted, .stats small { color: var(--muted); }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--line); padding: 9px 12px; text-align: right; white-space: nowrap; }
th { background: var(--soft); color: #334962; font-size: 14px; }
th:first-child, td:first-child { text-align: left; }
button.link { min-height: 0; padding: 2px 6px; border: 0; background: var(--soft); color: #174788; text-decoration: underline; }
code { font-size: 13px; color: #374e69; }
@media(max-width: 650px) {
  main { padding: 20px 12px 45px; }
  .card { padding: 14px; }
  th, td { padding: 7px 8px; }
}
"""


HISTORY_BODY = r"""
<main>
  <div class="controls">
    <label>Dominio<select id="domain"><option value="">Todos</option><option value="deporte">Deporte</option><option value="ciencia_tecnologia">Ciencia y tecnología</option></select></label>
    <label>Artículo<select id="article"></select></label>
    <label>Periodo<select id="period"><option value="">2022–2025</option><option>2022</option><option>2023</option><option>2024</option><option>2025</option></select></label>
    <label>Escala de visitas<select id="scale"><option value="log">Logarítmica</option><option value="linear">Lineal</option></select></label>
    <label style="display:flex;align-items:center;min-height:42px">
      <input id="showAlerts" type="checkbox" checked style="min-height:0"> Mostrar avisos del modelo
    </label>
    <button id="reset" type="button" hidden>Volver al periodo</button>
  </div>
  <section class="card" aria-labelledby="articleTitle">
    <h2 id="articleTitle"></h2>
    <div id="stats" class="stats"></div>
    <div class="legend">
      <span><i style="background:#2057ad"></i>Visitas</span>
      <span><i style="background:#ab680e"></i>Umbral diario</span>
      <span><i style="background:#f7dce5"></i>Días altos</span>
      <span><i style="background:#af3155;border-radius:50%;width:9px"></i>Inicio confirmado</span>
      <span id="modelLegend"><i style="background:#087a70"></i>Aviso del modelo</span>
    </div>
    <div class="scroll">
      <svg id="chart" viewBox="0 0 1040 402" style="width:100%;min-width:620px;display:block;touch-action:pan-y" role="img" tabindex="0" aria-label="Visitas, umbral, inicios observados y avisos del modelo. Usa las flechas para recorrer la gráfica."></svg>
    </div>
    <p id="dayDetail" class="muted" style="min-height:2em;margin-bottom:0"></p>
    <p id="forecastDetail" class="muted" style="min-height:2em;margin-bottom:0"></p>
  </section>
  <section class="card" aria-labelledby="episodesTitle">
    <h2 id="episodesTitle">Episodios de pico</h2>
    <p class="muted">Selecciona una fecha de inicio para ampliar ese episodio en la gráfica.</p>
    <div class="scroll"><table><thead><tr><th scope="col">Inicio</th><th scope="col">Último día observado</th><th scope="col">Días altos</th><th scope="col">Visitas máximas</th></tr></thead><tbody id="episodes"></tbody></table></div>
  </section>
  <section class="card">
    <h2>Cómo se marca un pico</h2>
    <p>Para cada fecha usamos los 30 días anteriores. El umbral es el máximo entre el doble de la mediana y la mediana más tres veces el rango intercuartílico. Las visitas deben superar estrictamente el umbral. Los días altos consecutivos forman un episodio cuyo inicio se confirma cuando el día anterior se conoce y fue normal. La serie 2022–2025 se calcula de forma continua.</p>
    <h2>Qué significa un aviso del modelo</h2>
    <p>Las marcas verdes indican cuándo el HistGradientBoosting global anticipó que empezaría al menos un pico entre el día siguiente y siete días después. Selecciona una marca para ver esa ventana. La gráfica usa las predicciones guardadas de validación y del test histórico de 2025.</p>
  </section>
</main>
"""


HISTORY_SCRIPT = r"""
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const fmt = new Intl.NumberFormat("es-ES");
const scoreFormat = new Intl.NumberFormat("es-ES", {minimumFractionDigits:4, maximumFractionDigits:4});
const compact = new Intl.NumberFormat("es-ES", {notation:"compact", maximumFractionDigits:1});
const dayFormat = new Intl.DateTimeFormat("es-ES", {year:"numeric", month:"short", day:"numeric", timeZone:"UTC"});
const dateLabel = date => dayFormat.format(new Date(date + "T00:00:00Z"));
const chart = $("chart");
const X0 = 72, X1 = 1020, Y0 = 18, Y1 = 330;
const utcDay = iso => Date.parse(iso + "T00:00:00Z") / 86400000;
const asISO = offset => new Date(offset * 86400000).toISOString().slice(0, 10);
let zoom = null;
let visible = [], currentDay = 0;
let projectX, projectY;

function populateArticles(requested) {
  const domain = $("domain").value;
  const articles = data.filter(item => !domain || item.domain === domain)
                       .sort((a,b) => a.title.localeCompare(b.title));
  $("article").replaceChildren(...articles.map(item => new Option(item.title, item.page_id)));
  if (articles.some(item => item.page_id === requested)) $("article").value = requested;
}

function linePath(column) {
  let path = "", drawing = false;
  visible.forEach((day, index) => {
    if (day[column] === null) { drawing = false; return; }
    path += (drawing ? "L" : "M") + projectX(index).toFixed(2) + " " + projectY(day[column]).toFixed(2);
    drawing = true;
  });
  return path;
}

function showDay(index) {
  currentDay = Math.max(0, Math.min(visible.length - 1, index));
  const [date, visits, threshold, high, start, prediction] = visible[currentDay];
  const status = start === 1 ? "Inicio de pico" : high === 1 && start === 0 ? "Continuación del pico" :
                 high === 1 ? "Día alto con inicio desconocido" : high === 0 ? "Día normal" : "Umbral desconocido";
  $("cursor").setAttribute("transform", "translate(" + projectX(currentDay) + " 0)");
  $("cursorDot").setAttribute("cy", projectY(visits));
  $("dayDetail").textContent = dateLabel(date) + " · " + fmt.format(visits) + " visitas · " +
    (threshold === null ? status : "Umbral " + fmt.format(threshold) + " · " + status);

  const forecastWindow = $("forecastWindow");
  forecastWindow.setAttribute("visibility", "hidden");
  $("forecastDetail").textContent = "";
  if (!$("showAlerts").checked) return;
  if (prediction === null) {
    $("forecastDetail").textContent = "Sin predicción guardada en esta fecha.";
    return;
  }
  const [score, alert, period] = prediction;
  const from = dateLabel(asISO(utcDay(date) + 1));
  const to = dateLabel(asISO(utcDay(date) + 7));
  $("forecastDetail").textContent = (alert ? "Aviso del modelo" : "Predicción sin aviso") +
    " · " + from + " – " + to + " · Puntuación " + scoreFormat.format(score) + " · " + period;
  if (alert && currentDay < visible.length - 1) {
    const step = projectX(1) - projectX(0);
    const left = projectX(currentDay + 1) - step / 2;
    const right = Math.min(X1, projectX(Math.min(visible.length - 1, currentDay + 7)) + step / 2);
    forecastWindow.setAttribute("x", left);
    forecastWindow.setAttribute("width", right - left);
    forecastWindow.setAttribute("visibility", "visible");
  }
}

function render() {
  const entry = data.find(item => item.page_id === $("article").value);
  const period = $("period").value;
  visible = entry.days.filter(day => zoom ? zoom[0] <= day[0] && day[0] <= zoom[1] : !period || day[0].startsWith(period));
  const first = visible[0][0], last = visible.at(-1)[0];
  $("articleTitle").textContent = entry.title;
  $("reset").hidden = !zoom;
  const showAlerts = $("showAlerts").checked;
  $("modelLegend").hidden = !showAlerts;
  $("forecastDetail").hidden = !showAlerts;
  const scored = visible.filter(day => day[5] !== null);
  const alerts = scored.filter(day => day[5][1]);
  const selectedEpisodes = entry.episodes.filter(([start, end]) => end >= first && start <= last);
  const stats = [
    ["Días del periodo", visible.length],
    ["Días altos", visible.filter(day => day[3] === 1).length],
    ["Inicios de pico", visible.filter(day => day[4] === 1).length],
  ];
  if (showAlerts) stats.push(["Avisos del modelo", scored.length ? alerts.length : null]);
  $("stats").innerHTML = stats.map(([label, value]) =>
    "<div><strong>" + (value === null ? "—" : fmt.format(value)) + "</strong><small>" + label + "</small></div>").join("");
  const values = visible.flatMap(day => day.slice(1,3).filter(value => value !== null));
  const log = $("scale").value === "log";
  const transform = log ? Math.log1p : value => value;
  const reverse = log ? Math.expm1 : value => value;
  const maximum = transform(Math.max(...values));
  const minimum = log ? transform(Math.min(...values)) : 0;
  const upper = maximum + Math.max((maximum - minimum) * .07, .1);
  projectX = index => X0 + index * (X1 - X0) / Math.max(visible.length - 1, 1);
  projectY = value => Y1 - (transform(value) - minimum) * (Y1 - Y0) / (upper - minimum);
  const yTicks = Array.from({length: 6}, (_, i) => {
    const y = Y1 - (Y1 - Y0) * i / 5;
    const value = reverse(minimum + (upper - minimum) * i / 5);
    return `<path d="M ${X0} ${y} H ${X1}" stroke="#dbe4ed"/><text x="${X0-9}" y="${y+4}" text-anchor="end">${compact.format(value)}</text>`;
  });
  const tickCount = Math.min(7, visible.length);
  const xTicks = Array.from({length: tickCount}, (_, i) => {
    const index = Math.round(i * (visible.length - 1) / Math.max(tickCount - 1, 1));
    const anchor = i === 0 ? "start" : i === tickCount - 1 ? "end" : "middle";
    return `<text x="${projectX(index)}" y="${Y1 + (showAlerts ? 56 : 24)}" text-anchor="${anchor}">${dateLabel(visible[index][0])}</text>`;
  });
  const width = Math.max(0.75, (X1 - X0) / Math.max(visible.length - 1, 1));
  const bands = visible.map((day, index) => day[3] === 1
    ? `<rect x="${Math.max(X0, projectX(index)-width/2)}" y="${Y0}" width="${Math.min(width, X1-Math.max(X0, projectX(index)-width/2))}" height="${Y1-Y0}" fill="#f7dce5"/>` : "");
  const peaks = visible.map((day, index) => day[4] === 1
    ? `<circle cx="${projectX(index)}" cy="${projectY(day[1])}" r="4" fill="#af3155" stroke="white" stroke-width="1"/>` : "");
  const markers = showAlerts ? visible.map((day, index) => day[5]?.[1]
    ? `<path data-alert-index="${index}" d="M${projectX(index)} ${Y1 + 14}v19" stroke="#087a70" stroke-width="3"><title>Aviso del ${dateLabel(day[0])}</title></path>` : "").join("") : "";
  const alertTrack = showAlerts ? `<g fill="#4c6179" font-family="system-ui" font-size="13">
    <text x="${X0-9}" y="${Y1+27}" text-anchor="end">Avisos</text>
    <path d="M ${X0} ${Y1+24} H ${X1}" stroke="#dbe4ed"/>${markers}</g>` : "";
  chart.setAttribute("viewBox", "0 0 1040 " + (showAlerts ? 402 : 378));
  chart.innerHTML = `<g fill="#4c6179" font-family="system-ui" font-size="13">${yTicks.join("")}${xTicks.join("")}</g>
    ${bands.join("")}
    <rect id="forecastWindow" y="${Y0}" height="${Y1-Y0}" fill="#a8ded6" fill-opacity=".55" visibility="hidden"/>
    <path d="${linePath(2)}" fill="none" stroke="#ab680e" stroke-width="1.7" stroke-dasharray="6 4"/>
    <path d="${linePath(1)}" fill="none" stroke="#2057ad" stroke-width="1.5"/>
    ${peaks.join("")}
    ${alertTrack}
    <g id="cursor" pointer-events="none"><path d="M0 ${Y0} V${Y1}" stroke="#5a718d" stroke-dasharray="3 4"/>
    <circle id="cursorDot" r="4" fill="#2057ad" stroke="white" stroke-width="1"/></g>`;
  showDay(visible.length - 1);
  const tbody = $("episodes");
  tbody.replaceChildren();
  for (const [start, end] of selectedEpisodes) {
    const tr = tbody.insertRow();
    const open = document.createElement("button");
    open.type = "button";
    open.className = "link";
    open.textContent = dateLabel(start);
    open.addEventListener("click", () => {
      zoom = [asISO(utcDay(start)-14), asISO(utcDay(end)+14)];
      render();
      chart.focus();
      showDay(visible.findIndex(day => day[0] === start));
    });
    tr.insertCell().append(open);
    tr.insertCell().textContent = dateLabel(end);
    tr.insertCell().textContent = fmt.format(utcDay(end) - utcDay(start) + 1);
    const maximum = Math.max(...entry.days.filter(day => start <= day[0] && day[0] <= end).map(day => day[1]));
    tr.insertCell().textContent = fmt.format(maximum);
  }
  if (!selectedEpisodes.length) {
    const td = tbody.insertRow().insertCell();
    td.colSpan = 4;
    td.textContent = "No hay episodios confirmados en este periodo.";
  }
}

function inspectPointer(event) {
  const alertIndex = event.target.closest("[data-alert-index]")?.dataset.alertIndex;
  if (alertIndex !== undefined) {
    showDay(Number(alertIndex));
    return;
  }
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(chart.getScreenCTM().inverse());
  showDay(Math.round((point.x - X0) / (X1 - X0) * (visible.length - 1)));
}
chart.addEventListener("pointermove", inspectPointer);
chart.addEventListener("click", inspectPointer);
chart.addEventListener("keydown", event => {
  if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  showDay(currentDay + (event.key === "ArrowLeft" ? -1 : 1));
});
$("domain").addEventListener("change", () => { populateArticles($("article").value); zoom = null; render(); });
for (const id of ["article", "period"]) $(id).addEventListener("change", () => { zoom = null; render(); });
$("scale").addEventListener("change", render);
$("showAlerts").addEventListener("change", render);
$("reset").addEventListener("click", () => { zoom = null; render(); });
populateArticles("5024887");
render();
"""


IMPORTANCE_BODY = r"""
<main>
  <section class="card" aria-labelledby="metricTitle">
    <h2 id="metricTitle">Cuánto pierde el modelo al desordenar una entrada</h2>
    <div class="stats" id="benchmark"></div>
    <div class="controls">
      <label>Métrica<select id="metric"><option value="auc">AUC-ROC</option><option value="ap">Average Precision (AP)</option></select></label>
      <label>Vista<select id="level"><option value="variables">Variables individuales</option><option value="groups">Grupos de variables</option></select></label>
      <label>Buscar<input type="search" id="query" placeholder="Ej. último pico" autocomplete="off"></label>
    </div>
    <p class="muted" id="orderSummary"></p>
    <div class="scroll">
      <table style="min-width:670px">
        <thead><tr><th scope="col">Entrada del modelo</th><th scope="col" style="width:35%;text-align:center">Caída de la métrica</th><th scope="col">Media</th><th scope="col">Desv. típica</th></tr></thead>
        <tbody id="importance"></tbody>
      </table>
    </div>
  </section>
  <section class="card">
    <h2>Cómo interpretarlo</h2>
    <p>La importancia es la métrica original menos la métrica al desordenar una entrada. Por ejemplo, una caída de 0,03 en AUC-ROC indica que el ranking pierde tres centésimas en esta prueba. La desviación típica refleja cuánto varía la caída entre permutaciones.</p>
    <p>Formamos bloques de hasta siete días consecutivos para cada artículo. Cada repetición intercambia bloques de la misma longitud entre fechas y artículos, conservando el orden dentro de cada bloque. En la vista por grupos, sus variables se mueven juntas. El modelo se mantiene fijo y se compara sobre las mismas filas históricas.</p>
    <p class="muted">Los predictores correlacionados pueden sustituirse entre sí. Una caída pequeña o negativa puede depender de esa redundancia y del periodo. Los valores miden sensibilidad del modelo a esta perturbación. El efecto de añadir variables al entrenamiento se recoge en el historial de experimentos.</p>
  </section>
</main>
"""


IMPORTANCE_SCRIPT = r"""
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const fmt = new Intl.NumberFormat("es-ES");
const dec = new Intl.NumberFormat("es-ES", {minimumFractionDigits:4, maximumFractionDigits:4});
const signed = new Intl.NumberFormat("es-ES", {signDisplay:"exceptZero", minimumFractionDigits:4, maximumFractionDigits:4});
const labels = {
  mean_3:"Media de visitas de 3 días", mean_7:"Media de visitas de 7 días", mean_30:"Media de visitas de 30 días",
  trend_30:"Tendencia de visitas en 30 días", volatility_iqr_30:"Variación de visitas en 30 días",
  peak_intensity_7:"Intensidad máxima reciente", domain:"Dominio", topic:"Tema", topic_type:"Tipo de artículo",
  scheduled_event_next_7d:"Evento anunciado en los próximos 7 días",
  peak_same_week_previous_year:"Pico en la semana equivalente del año anterior",
  views_to_peak_threshold:"Visitas de hoy respecto al umbral",
  threshold_ratio_change_2d:"Cambio en cercanía al umbral en 2 días",
  max_threshold_ratio_7d:"Máxima cercanía al umbral en 7 días", high_days_7d:"Días altos en los últimos 7 días",
  weekday_traffic_ratio:"Visitas respecto al mismo día de la semana",
  recent_baseline_ratio:"Mediana reciente respecto al tráfico habitual", days_since_peak:"Días desde el último pico",
  peak_start_rate_30d:"Frecuencia de inicios de pico en 30 días", peak_start_rate_90d:"Frecuencia de inicios de pico en 90 días",
  peak_start_rate_365d:"Frecuencia de inicios de pico en 365 días",
  prior_year_target_peak_count:"Inicios en la semana equivalente del año anterior",
  prior_year_nearby_peak_count:"Inicios cerca de la semana equivalente del año anterior",
  prior_year_target_max_threshold_ratio:"Máxima intensidad en la semana equivalente del año anterior",
  prior_year_nearby_max_threshold_ratio:"Máxima intensidad cerca de la semana equivalente del año anterior",
};
for (let i = 1; i <= 7; i++) labels["lag_" + i] = i === 1 ? "Visitas de hoy" : "Visitas de hace " + (i-1) + (i === 2 ? " día" : " días");

function render() {
  const metric = $("metric").value, level = $("level").value;
  const query = $("query").value.trim().toLocaleLowerCase("es");
  const rows = data[level].filter(row => (row.label + " " + (labels[row.label] || "") + " " + row.group)
                              .toLocaleLowerCase("es").includes(query))
                         .sort((a,b) => b.metrics[metric].mean - a.metrics[metric].mean);
  const scale = Math.max(.001, ...data[level].map(row => Math.abs(row.metrics[metric].mean)));
  $("orderSummary").textContent = "Ordenado por caída media de " + (metric === "auc" ? "AUC-ROC" : "AP") +
                                  " · " + rows.length + " de " + data[level].length + " entradas";
  const tbody = $("importance");
  tbody.replaceChildren();
  for (const row of rows) {
    const {mean, sd} = row.metrics[metric];
    const tr = tbody.insertRow();
    const label = tr.insertCell();
    const title = document.createElement("strong");
    title.textContent = labels[row.label] || row.label;
    const detail = document.createElement(level === "groups" ? "small" : "code");
    detail.style.display = "block";
    detail.textContent = level === "groups" ? row.fields.length + " variables" : row.label + " · " + row.group;
    if (level === "groups") title.title = row.fields.map(field => labels[field] || field).join(", ");
    label.append(title, detail);
    const bar = tr.insertCell();
    bar.innerHTML = `<div style="height:14px;position:relative;background:#f0f4f8;border-radius:3px">
      <span style="position:absolute;left:50%;top:0;bottom:0;border-left:1px solid #9cb0c8"></span>
      <span style="position:absolute;top:1px;bottom:1px;${mean >= 0 ? "left" : "right"}:50%;width:${46*Math.abs(mean)/scale}%;background:${mean >= 0 ? "#2057ad" : "#af3155"};border-radius:3px"></span></div>`;
    bar.setAttribute("aria-hidden", "true");
    tr.insertCell().textContent = signed.format(mean);
    tr.insertCell().textContent = dec.format(sd);
  }
  if (!rows.length) {
    const td = tbody.insertRow().insertCell();
    td.colSpan = 4;
    td.textContent = "No hay coincidencias para esta búsqueda.";
  }
}

const stats = [
  ["AUC-ROC original", dec.format(data.baseline.auc)], ["AP original", dec.format(data.baseline.ap)],
  ["Ventanas evaluadas", fmt.format(data.rows)], ["Repeticiones", fmt.format(data.repeats)],
];
$("benchmark").innerHTML = stats.map(([label, value]) => "<div><strong>" + value + "</strong><small>" + label + "</small></div>").join("");
$("metric").addEventListener("change", render);
$("level").addEventListener("change", () => { $("query").value = ""; render(); });
$("query").addEventListener("input", render);
render();
"""


def write_analysis(filename, title, description, body, script, data):
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    report = (
        '<!doctype html><html lang="es"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)} · Wikifame</title><style>{ANALYSIS_STYLE}</style>"
        f"<header><div><h1>{escape(title)}</h1><p>{escape(description)}</p></div></header>"
        f'{body}<script type="application/json" id="data">{payload}</script>'
        f"<script>{script}</script></html>"
    )
    output = ROOT / "reports" / filename
    output.write_text(report, encoding="utf-8")
    print(output, flush=True)


def write_history_report():
    write_analysis(
        "visitas_y_picos.html", "Visitas y picos de Wikipedia",
        "Explora las series diarias y los episodios detectados en los 40 artículos del piloto, de 2022 a 2025.",
        HISTORY_BODY, HISTORY_SCRIPT, article_history(),
    )


def write_importance_report(data):
    write_analysis(
        "importancia_variables.html", "Importancia de las variables",
        "HistGradientBoosting global seleccionado por AUC-ROC · test histórico de julio a diciembre de 2025.",
        IMPORTANCE_BODY, IMPORTANCE_SCRIPT, data,
    )


def main():
    reports = ROOT / "reports"
    validation = reports / "peak_validation"
    selection = json.loads((ROOT / "models/peak/selection.json").read_text(encoding="utf-8"))
    articles = {r["page_id"]: r for r in read_csv(ROOT / "data/raw/articles.csv")}
    grouped = defaultdict(list)
    for row in read_csv(validation / "predictions.csv"):
        grouped[row["page_id"]].append(row)
    article_results = []
    for page_id, rows in grouped.items():
        for strategy, model in selection["winners"].items():
            positives = sum(r["peak_next_7d"] == "1" for r in rows)
            alerts = sum(r[model + "_alert"] == "1" for r in rows)
            tp = sum(r["peak_next_7d"] == "1" and r[model + "_alert"] == "1" for r in rows)
            article_results.append(dict(**articles[page_id], strategy=strategy, rows=len(rows),
                                        positive_rows=positives, alerts=alerts, tp=tp,
                                        fp=alerts-tp, fn=positives-tp,
                                        precision=tp/alerts if alerts else None,
                                        recall=tp/positives if positives else None))
    test_report = reports / "peak_test"
    data = dict(baselines=read_csv(reports / "peak_baselines/summary.csv"),
                test=read_csv(test_report / "summary.csv"),
                test_articles=read_csv(test_report / "by_article.csv"),
                selected=read_csv(validation / "selected.csv"),
                candidates=read_csv(validation / "candidates.csv"),
                splits=read_csv(reports / "peak_splits/summary.csv"),
                selection=selection, articles=article_results)
    template = (ROOT / "scripts/templates/results.html").read_text(encoding="utf-8")
    cases = case_plots(articles, read_csv(ROOT / "data/processed/test_predictions.csv"),
                       read_csv(ROOT / "data/processed/peak_days.csv"))
    template = template.replace("__TEST_CASES__", cases)
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    output = reports / "resultats.html"
    output.write_text(template.replace("__RESULTS_DATA__", payload), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--analyses", action="store_true",
                        help="Build the standalone visit history and feature importance reports.")
    output.add_argument("--history", action="store_true", help="Build only the visit history report.")
    args = parser.parse_args()
    if args.history:
        write_history_report()
    elif args.analyses:
        write_history_report()
        write_importance_report(feature_importance())
    else:
        main()
