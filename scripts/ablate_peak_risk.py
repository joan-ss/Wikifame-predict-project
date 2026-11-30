"""Validation-only progressive feature ablation of the selected risk architecture."""

import hashlib
import html
import json
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

try:
    from .train_peak_risk import (ROOT, DATASET, TRAIN_PATH, VALIDATION_PATH, TRAIN_PERIOD,
                                 PERIODS, CONTEXT_FIELDS, enrich_frames, grouped_metrics)
    from .train_peak_models import build_pipeline, predictor_columns, load_data, best_threshold
    from .split_peak_dataset import write_csv
except ImportError:
    from train_peak_risk import (ROOT, DATASET, TRAIN_PATH, VALIDATION_PATH, TRAIN_PERIOD,
                                PERIODS, CONTEXT_FIELDS, enrich_frames, grouped_metrics)
    from train_peak_models import build_pipeline, predictor_columns, load_data, best_threshold
    from split_peak_dataset import write_csv


REPORT = ROOT / "reports/peak_ablation"
MODELS = ROOT / "models/peak_ablation"
REPEATS = 6
SEED = 42


def reduced_pipeline(config, removed):
    model = build_pipeline("hist_gradient_boosting", config["params"], False, "global",
                           extra_numeric_features=config["predictors_added"],
                           context_features=CONTEXT_FIELDS)
    transformers = model.named_steps["preprocessing"].transformers
    available = {field for _, _, fields in transformers for field in fields}
    if not set(removed) <= available or set(removed) == available:
        raise ValueError("Unknown feature or empty feature set")
    model.named_steps["preprocessing"].transformers = [
        (name, transformer, [field for field in fields if field not in removed])
        for name, transformer, fields in transformers
        if any(field not in removed for field in fields)
    ]
    return model


def temporal_permutations(frame, repeats=REPEATS):
    """Shuffle seven-day blocks between article/time positions, by equal length.

    This measures marginal model reliance, including article differences, rather
    than a within-article or causal effect. Categorical metadata can change too.
    """
    rng = np.random.default_rng(SEED)
    groups = {}
    for positions in frame.groupby("page_id", sort=False).indices.values():
        for offset in range(0, len(positions), 7):
            block = positions[offset:offset+7]
            groups.setdefault(len(block), []).append(block)
    for _ in range(repeats):
        indices = np.arange(len(frame))
        for blocks in groups.values():
            blocks = np.array(blocks)
            indices[blocks] = blocks[rng.permutation(len(blocks))]
        yield indices


def episode_metrics(frame, scores, threshold):
    """Validation episodes: confirmed starts and seven admissible prior issue days."""
    daily = pd.read_csv(ROOT / "data/processed/peak_days.csv", dtype={"page_id": str})
    starts = daily.loc[daily.peak_start.eq(1) & daily.date.between("2025-01-01", "2025-06-30")]
    alerts = {(r.page_id, pd.Timestamp(r.date)): score >= threshold
              for r, score in zip(frame.itertuples(index=False), scores)}
    eligible, leads = 0, []
    for row in starts.itertuples(index=False):
        day = pd.Timestamp(row.date)
        prior = [(row.page_id, day-pd.Timedelta(days=i)) for i in range(1, 8)]
        if all(key in alerts for key in prior):
            eligible += 1
            hits = [i for i, key in enumerate(prior, 1) if alerts[key]]
            if hits:
                leads.append(max(hits))
    return dict(evaluable_episodes=eligible, covered_episodes=len(leads),
                episode_coverage=len(leads)/eligible if eligible else None,
                median_lead_days=float(np.median(leads)) if leads else None,
                alerts_per_week=int(np.sum(scores >= threshold))/(frame.date.nunique()/7))


def render_report(summary, importance, manifest):
    def table(rows, fields):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in fields)+'</tr></thead><tbody>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(f'{row[key]:.4f}' if isinstance(row[key],float) else str(row[key]))+'</td>' for key,_ in fields)+'</tr>' for row in rows)+'</tbody></table></div>'
    overall = [r for r in summary if r["domain"] == "all"]
    content = '<!doctype html><html lang="ca"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ablació de variables · Wikifame</title><style>body{font:16px/1.6 system-ui;background:#f2f5fa;color:#18304a;max-width:1240px;margin:auto;padding:30px}section{background:white;padding:24px;margin:22px 0;border-radius:12px;border:1px solid #d5deea}h1{font-size:36px}th,td{text-align:left;padding:10px;border-bottom:1px solid #d5deea;font-size:14px}th{background:#eaf1fa}.scroll{overflow:auto}code{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:600}.note{border-left:4px solid #245bd6;padding:16px;background:#e8efff}.bar{background:#245bd6;height:15px}small{color:#4b6078}</style>'
    content += '<h1>Quantes variables podem retirar?</h1><p>Experiment de reducció progressiva · HistGradientBoosting global · només validació</p><div class="note">29.000 files d’entrenament (2023–2024) i 7.000 de validació (gener–juny de 2025). Mateixos hiperparàmetres i semilla per a totes les variants. El test no s’avalua en aquest experiment. La selecció és exploratòria: reutilitza validació i necessita confirmació en dades reservades.</div>'
    content += '<section><h2>Comparació de variants</h2><p>Referència seleccionada: <strong>'+manifest['selected']+'</strong>. Selecció per AUC-ROC; AP i la resta de mètriques es mostren per detectar possibles compromisos. El llindar es torna a seleccionar per F1 de validació en cada variant.</p>'
    content += table(overall,[("variant","Variant"),("feature_count","Variables"),("roc_auc","AUC-ROC"),("delta_auc","Δ AUC"),("average_precision","AP"),("delta_ap","Δ AP"),("precision","Precisió"),("recall","Recall"),("f1","F1"),("fp","Falses alertes"),("fit_seconds","Entrenament (s)")])
    content += '<p>Temps d’una sola execució, orientatius. «Variable» compta les columnes originals abans de codificar categories.</p></section><section><h2>Cobertura d’episodis en validació</h2>'
    content += table(overall,[("variant","Variant"),("covered_episodes","Coberts"),("evaluable_episodes","Avaluables"),("episode_coverage","Cobertura"),("median_lead_days","Antelació mediana"),("alerts_per_week","Alertes/setmana")])+'</section>'
    content += '<section><h2>Variables retirades en cada variant</h2>'
    for row in overall:
        content += '<details><summary>'+row['variant']+' · '+str(row['feature_count'])+' variables</summary><p><b>Retirades:</b> '+html.escape(row['removed'] or 'Cap')+'</p><p><b>Conservades:</b> '+html.escape(row['kept'])+'</p></details>'
    content += '</section><section><h2>Rànquing de retirada</h2><p>Importància calculada només amb el model complet sobre validació: caiguda mitjana d’AUC-ROC en sis permutacions de blocs de set dies. S’intercanvien blocs entre dates i articles. Una caiguda baixa o negativa indica baixa dependència marginal, no significació estadística. Les variables correlacionades poden substituir-se. Ordre fix per a tota l’ablació.</p>'
    content += table(importance,[("feature","Variable"),("auc_drop","Caiguda AUC"),("auc_sd","Desviació"),("ap_drop","Caiguda AP")])+'</section>'
    for domain in ['deporte','ciencia_tecnologia']:
        content += '<section><h2>'+html.escape(domain)+'</h2>'+table([r for r in summary if r['domain']==domain],[("variant","Variant"),("roc_auc","AUC-ROC"),("average_precision","AP"),("precision","Precisió"),("recall","Recall"),("f1","F1")])+'</section>'
    content += '<section><h2>Reproducció</h2><p><code>python scripts/ablate_peak_risk.py</code></p><p>Models, prediccions, rànquing i manifest guardats en carpetes peak_ablation. El model complet s’ha reentrenat amb scikit-learn '+sklearn.__version__+'; no és una recàrrega del model antic de la versió 1.9.1. Cap diferència observada es presenta com a estadísticament significativa.</p></section></html>'
    (ROOT / 'reports/ablacio_variables.html').write_text(content, encoding='utf-8')


def main():
    source = ROOT / 'models/peak_risk/selection.json'
    previous = json.loads(source.read_text(encoding='utf-8'))
    for name, digest in previous['inputs'].items():
        if hashlib.sha256((ROOT/'data/processed'/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed input: {name}')
    config = previous['selected']
    train = load_data(TRAIN_PATH, *TRAIN_PERIOD, context_features=CONTEXT_FIELDS)
    validation = load_data(VALIDATION_PATH, *PERIODS['validation'], context_features=CONTEXT_FIELDS)
    train, validation = enrich_frames(train, validation)
    numeric, categorical = predictor_columns(False, 'global')
    features = numeric + config['predictors_added'] + CONTEXT_FIELDS + categorical
    y = validation.peak_next_7d.to_numpy()
    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    summary, importance, variants = [], [], {}
    predictions = validation[['page_id','date','target_start','target_end','domain','peak_next_7d']].copy()
    with threadpool_limits(limits=2):
        start = perf_counter()
        full = reduced_pipeline(config, [])
        full.fit(train, train.peak_next_7d)
        full_time = perf_counter()-start
        original = full.predict_proba(validation)[:,1]
        auc, ap = roc_auc_score(y, original), average_precision_score(y, original)
        print(f'Full {len(features)} features: AUC={auc:.6f}, AP={ap:.6f}', flush=True)
        permutations = list(temporal_permutations(validation))
        for field in features:
            drops, ap_drops = [], []
            for indices in permutations:
                changed = validation.copy()
                changed[field] = validation[field].to_numpy()[indices]
                scores = full.predict_proba(changed)[:,1]
                drops.append(auc-roc_auc_score(y,scores))
                ap_drops.append(ap-average_precision_score(y,scores))
            importance.append(dict(feature=field, auc_drop=float(np.mean(drops)),
                                   auc_sd=float(np.std(drops,ddof=1)), ap_drop=float(np.mean(ap_drops))))
            print(f'Importance: {field} {np.mean(drops):.6f}', flush=True)
        importance.sort(key=lambda r:(r['auc_drop'],r['feature']))
        order = [r['feature'] for r in importance]
        counts = [0,4,8,12,16,20,24,28]
        for count in counts:
            removed = order[:count]
            name = 'full' if count == 0 else f'remove_{count:02d}'
            model = full if not count else reduced_pipeline(config, removed)
            elapsed = full_time
            if count:
                start = perf_counter()
                model.fit(train, train.peak_next_7d)
                elapsed = perf_counter()-start
            scores = model.predict_proba(validation)[:,1]
            threshold = best_threshold(y,scores)
            predictions[name+'_score'] = scores
            predictions[name+'_alert'] = (scores>=threshold).astype(int)
            ep = episode_metrics(validation,scores,threshold)
            results = list(grouped_metrics(validation,scores,threshold))
            kept = [f for f in features if f not in removed]
            for row in results:
                summary.append(dict(variant=name,feature_count=len(kept),removed='; '.join(removed),
                                    kept='; '.join(kept),fit_seconds=elapsed,**row,
                                    delta_auc=row['roc_auc']-auc if row['domain']=='all' else None,
                                    delta_ap=row['average_precision']-ap if row['domain']=='all' else None,
                                    **(ep if row['domain']=='all' else dict.fromkeys(ep))))
            bundle=dict(model=model,removed=removed,kept=kept,params=config['params'],threshold=threshold,
                        validation=results[0],sklearn_version=sklearn.__version__)
            joblib.dump(bundle,MODELS/f'{name}.joblib',compress=3)
            variants[name]={k:v for k,v in bundle.items() if k!='model'}
            print(f'{name}: {len(kept)} features AUC={results[0]["roc_auc"]:.6f} AP={results[0]["average_precision"]:.6f}',flush=True)
    selected=max(variants,key=lambda k:(variants[k]['validation']['roc_auc'],-len(variants[k]['kept'])))
    joblib.dump(joblib.load(MODELS/f'{selected}.joblib'),MODELS/'selected.joblib',compress=3)
    manifest=dict(selected=selected,selection_metric='validation roc_auc; fewer features on exact ties',
                  feature_ranking='full-model validation permutation AUC drop ascending; fixed order',
                  permutations=REPEATS,block_days=7,seed=SEED,counts_removed=counts,
                  test_used=False,exploratory=True,train_rows=len(train),validation_rows=len(validation),
                  versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
                                pandas=pd.__version__,joblib=joblib.__version__),
                  inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [TRAIN_PATH,VALIDATION_PATH,DATASET,source]},variants=variants)
    (MODELS/'selection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for name,rows in [('summary',summary),('importance',importance)]:
        write_csv(REPORT/f'{name}.csv',list(rows[0]),rows)
    write_csv(REPORT/'validation_predictions.csv',list(predictions),predictions.to_dict('records'))
    render_report(summary,importance,manifest)
    print('Selected:',selected,flush=True)


if __name__ == '__main__':
    main()
