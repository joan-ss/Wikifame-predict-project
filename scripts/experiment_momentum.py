"""Compare predefined traffic dynamics groups, then explain the validation winner."""

import hashlib
import html
import itertools
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from train_peak_risk import (ROOT, DATASET, TRAIN_PATH, VALIDATION_PATH, TRAIN_PERIOD,
                             PERIODS, CONTEXT_FIELDS, enrich_frames, grouped_metrics)
from train_peak_models import build_pipeline, load_data, best_threshold, write_csv
from ablate_peak_risk import temporal_permutations, episode_metrics
from momentum_features import GROUPS, momentum_table


def main():
    report = ROOT / 'reports/peak_momentum'
    models = ROOT / 'models/peak_momentum'
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'models/peak_risk/selection.json'
    previous = json.loads(source.read_text(encoding='utf-8'))
    for name, digest in previous['inputs'].items():
        if hashlib.sha256((ROOT / 'data/processed' / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed input: {name}')
    config = previous['selected']
    train = load_data(TRAIN_PATH, *TRAIN_PERIOD, context_features=CONTEXT_FIELDS)
    val = load_data(VALIDATION_PATH, *PERIODS['validation'], context_features=CONTEXT_FIELDS)
    train, val = enrich_frames(train, val)
    history = pd.read_csv(DATASET, usecols=['date', 'page_id', 'lag_1'],
                          dtype={'page_id': str}, parse_dates=['date'])
    history = history.loc[history.date <= pd.to_datetime(val.date).max()]
    table = momentum_table(history)
    for frame in (train, val):
        keys = pd.MultiIndex.from_arrays([pd.to_datetime(frame.date), frame.page_id])
        for field in table:
            frame[field] = table[field].reindex(keys).to_numpy()
    y = val.peak_next_7d.to_numpy()
    rows, bundles = [], {}
    predictions = val[['page_id', 'date', 'target_start', 'target_end', 'domain', 'peak_next_7d']].copy()
    with threadpool_limits(limits=2):
        for count in range(4):
            for groups in itertools.combinations(GROUPS, count):
                name = '_'.join(groups) or 'baseline'
                added = [field for group in groups for field in GROUPS[group]]
                model = build_pipeline('hist_gradient_boosting', config['params'], False, 'global',
                                       extra_numeric_features=config['predictors_added'] + added,
                                       context_features=CONTEXT_FIELDS)
                model.fit(train, train.peak_next_7d)
                scores = model.predict_proba(val)[:, 1]
                threshold = best_threshold(y, scores)
                results = list(grouped_metrics(val, scores, threshold))
                for row in results:
                    row['accuracy'] = (row['tp'] + row['tn']) / row['rows']
                    rows.append(dict(variant=name, added_features='; '.join(added), **row))
                features = [f for _, _, fields in model.named_steps['preprocessing'].transformers for f in fields]
                bundles[name] = dict(model=model, features=features, added=added,
                                     threshold=threshold, validation=results[0],
                                     episodes=episode_metrics(val, scores, threshold))
                predictions[name + '_score'] = scores
                predictions[name + '_alert'] = (scores >= threshold).astype(int)
                print(f'{name}: AUC={results[0]["roc_auc"]:.6f} AP={results[0]["average_precision"]:.6f} accuracy={results[0]["accuracy"]:.6f}', flush=True)
        selected = max(bundles, key=lambda n: (bundles[n]['validation']['roc_auc'], -len(bundles[n]['features'])))
        winner = bundles[selected]
        auc = winner['validation']['roc_auc']
        ap = winner['validation']['average_precision']
        permutations = list(temporal_permutations(val, repeats=6))
        importance = []
        entries = [(f, [f], 'individual') for f in winner['features']]
        entries += [(g, fields, 'group') for g, fields in GROUPS.items() if set(fields) <= set(winner['features'])]
        for name, fields, kind in entries:
            drops, ap_drops = [], []
            for indices in permutations:
                changed = val.copy()
                changed[fields] = val[fields].to_numpy()[indices]
                scores = winner['model'].predict_proba(changed)[:, 1]
                drops.append(auc - roc_auc_score(y, scores))
                ap_drops.append(ap - average_precision_score(y, scores))
            importance.append(dict(feature=name, kind=kind, auc_drop=float(np.mean(drops)),
                                   auc_sd=float(np.std(drops, ddof=1)), ap_drop=float(np.mean(ap_drops))))
            print(f'Importance {name}: {np.mean(drops):.6f}', flush=True)
    importance.sort(key=lambda r: r['auc_drop'], reverse=True)
    joblib.dump(dict(**winner, sklearn_version=sklearn.__version__), models / 'selected.joblib', compress=3)
    manifest = dict(selected=selected, selection_metric='validation roc_auc; fewer features on exact ties',
                    threshold_metric='validation F1', params=config['params'], seed=42,
                    train_rows=len(train), validation_rows=len(val), test_used=False, exploratory=True,
                    groups=GROUPS, importance=dict(repeats=6, block_days=7, seed=42),
                    versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                  pandas=pd.__version__, numpy=np.__version__, scipy=scipy.__version__,
                                  joblib=joblib.__version__),
                    inputs={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (DATASET, TRAIN_PATH, VALIDATION_PATH, source)},
                    variants={n: {k: v for k, v in b.items() if k != 'model'} for n, b in bundles.items()})
    (models / 'selection.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for name, values in [('summary', rows), ('importance', importance)]:
        write_csv(report / f'{name}.csv', list(values[0]), values)
    write_csv(report / 'validation_predictions.csv', list(predictions), predictions.to_dict('records'))
    overall = pd.DataFrame([r for r in rows if r['domain'] == 'all'])
    fields = ['variant', 'roc_auc', 'accuracy', 'average_precision', 'precision', 'recall', 'f1', 'fp']
    content = '''<!doctype html><html lang="ca"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Noves variables i importància</title>
<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:40px auto;padding:20px;color:#18304a;background:#f4f7fb}section{background:white;padding:22px;margin:20px 0;overflow:auto}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}h1{font-size:34px}</style>
<h1>Noves variables de trànsit</h1><p>40 articles · entrenament 2023–2024 · validació gener–juny 2025 · mateixos hiperparàmetres.</p>
<p>Experiment exploratori: la validació es reutilitza per comparar i seleccionar. No s'ha avaluat el test. El llindar maximitza F1 de validació; no accuracy. Les visites del dia d'emissió es consideren disponibles en acabar el dia.</p>'''
    content += '<section><h2>Comparació</h2><p>Candidat seleccionat per AUC-ROC: <b>' + html.escape(selected) + '</b>. Accuracy de predir sempre absència de pic: ' + f'{1-y.mean():.2%}' + '.</p>'
    content += overall[fields].to_html(index=False, float_format=lambda x: f'{x:.6f}') + '</section>'
    content += '<section><h2>Definició de variables</h2><p>Acceleració: canvi de log(1+visites) en 1 i 3 dies, i diferència entre el creixement dels últims 3 dies i els 3 anteriors. Persistència: dies de pujada en 7 dies, ratxa consecutiva i proporció de variació positiva. Sorpresa: desviació logarítmica respecte del mateix dia de les 4 setmanes anteriors, desviació estandarditzada respecte dels 30 dies anteriors i distància al màxim dels últims 7 dies. Les desviacions sense variància es deixen com a desconegudes.</p></section>'
    content += '<section><h2>Feature importance del candidat seleccionat</h2><p>Caiguda d’AUC-ROC i AP en sis permutacions de blocs de set dies entre articles i dates. Els grups es permuten conjuntament. La desviació entre repeticions no és un interval de confiança. La importància mesura dependència del model; variables correlacionades poden substituir-se i els valors negatius no demostren perjudici causal.</p>'
    content += pd.DataFrame(importance).to_html(index=False, float_format=lambda x: f'{x:.6f}') + '</section>'
    for domain in sorted(val.domain.unique()):
        content += '<section><h2>' + html.escape(domain) + '</h2>' + pd.DataFrame([r for r in rows if r['domain'] == domain])[fields].to_html(index=False, float_format=lambda x: f'{x:.6f}') + '</section>'
    content += '<p>Reproducció: <code>python scripts/experiment_momentum.py</code>. CSV, prediccions i manifest: reports/peak_momentum i models/peak_momentum.</p></html>'
    (ROOT / 'reports/noves_variables.html').write_text(content, encoding='utf-8')
    print('Selected:', selected, flush=True)


if __name__ == '__main__':
    main()
