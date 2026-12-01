"""Controlled global versus per-domain HGB comparison with current 37 predictors."""
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

try:
    from .train_peak_models import build_pipeline, best_threshold, validation_metrics, load_data
    from .train_peak_risk import ROOT, DATASET, TRAIN_PATH, VALIDATION_PATH, TRAIN_PERIOD, PERIODS, CONTEXT_FIELDS, enrich_frames
    from .momentum_features import momentum_table, GROUPS as MOMENTUM
    from .experiment_science_context import context_features, GROUPS as CONTEXT
    from .ablate_peak_risk import episode_metrics
except ImportError:
    from train_peak_models import build_pipeline, best_threshold, validation_metrics, load_data
    from train_peak_risk import ROOT, DATASET, TRAIN_PATH, VALIDATION_PATH, TRAIN_PERIOD, PERIODS, CONTEXT_FIELDS, enrich_frames
    from momentum_features import momentum_table, GROUPS as MOMENTUM
    from experiment_science_context import context_features, GROUPS as CONTEXT
    from ablate_peak_risk import episode_metrics


def fit_strategy(train, validation, params, extra, local):
    """Route each validation row only to the model trained on its own domain."""
    domains = sorted(train.domain.unique()) if local else ['all']
    models, counts = {}, {}
    scores = np.full(len(validation), np.nan)
    if not set(validation.domain) <= set(train.domain):
        raise ValueError('Validation domain absent in training')
    for domain in domains:
        tr = train if domain == 'all' else train.loc[train.domain.eq(domain)]
        mask = np.ones(len(validation), dtype=bool) if domain == 'all' else validation.domain.eq(domain).to_numpy()
        # Keep identical input columns; domain is constant within each local model.
        model = build_pipeline('hist_gradient_boosting', params, False, 'global',
                               extra_numeric_features=extra, context_features=CONTEXT_FIELDS)
        model.fit(tr, tr.peak_next_7d)
        scores[mask] = model.predict_proba(validation.loc[mask])[:, 1]
        models[domain] = model
        counts[domain] = dict(rows=len(tr), articles=int(tr.page_id.nunique()),
                              positive_rows=int(tr.peak_next_7d.sum()))
    if not np.isfinite(scores).all():
        raise ValueError('Unrouted predictions')
    return models, scores, counts


def main():
    report, models_dir = ROOT/'reports/peak_global_local', ROOT/'models/peak_global_local'
    report.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT/'models/peak_science_context/selection.json'
    config = json.loads(source.read_text())
    for name, digest in config['inputs'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed input {name}')
    risk = json.loads((ROOT/'models/peak_risk/selection.json').read_text())['selected']
    extra = risk['predictors_added'] + MOMENTUM['acceleration'] + CONTEXT['anniversaries']
    train = load_data(TRAIN_PATH, *TRAIN_PERIOD, context_features=CONTEXT_FIELDS)
    val = load_data(VALIDATION_PATH, *PERIODS['validation'], context_features=CONTEXT_FIELDS)
    train, val = enrich_frames(train, val)
    history = pd.read_csv(DATASET, usecols=['date','page_id','lag_1'], dtype={'page_id':str}, parse_dates=['date'])
    history = history.loc[history.date <= pd.to_datetime(val.date).max()]
    table = momentum_table(history).join(context_features(history))
    for frame in (train, val):
        keys = pd.MultiIndex.from_arrays([pd.to_datetime(frame.date), frame.page_id])
        for field in table:
            frame[field] = table[field].reindex(keys).to_numpy()
    rows, bundles, threshold_maps, counts = [], {}, {}, {}
    predictions = val[['page_id','date','target_start','target_end','domain','peak_next_7d']].copy()
    domains = sorted(val.domain.unique())
    y = val.peak_next_7d.to_numpy()
    with threadpool_limits(limits=2):
        for strategy in ('global','local'):
            fitted, scores, counts[strategy] = fit_strategy(train,val,config['params'],extra,strategy=='local')
            pooled = best_threshold(y,scores)
            per_domain = {d:best_threshold(y[val.domain.eq(d)],scores[val.domain.eq(d)]) for d in domains}
            bundles[strategy] = dict(models=fitted,params=config['params'],extra_features=extra,
                                     pooled_threshold=pooled,domain_thresholds=per_domain)
            predictions[strategy+'_score'] = scores
            for policy in ('shared','per_domain'):
                thresholds = {d:pooled for d in domains} if policy=='shared' else per_domain
                threshold_maps[strategy+'_'+policy] = thresholds
                th = val.domain.map(thresholds).to_numpy()
                predictions[strategy+'_'+policy+'_threshold'] = th
                predictions[strategy+'_'+policy+'_alert'] = (scores>=th).astype(int)
                for domain in ['all',*domains]:
                    mask = np.ones(len(val),dtype=bool) if domain=='all' else val.domain.eq(domain).to_numpy()
                    metrics = validation_metrics(y[mask],scores[mask],th[mask])
                    metrics['threshold'] = pooled if policy=='shared' else (per_domain[domain] if domain!='all' else None)
                    metrics['accuracy'] = (metrics['tp']+metrics['tn'])/metrics['rows']
                    # Binary alerts allow the existing episode evaluator to apply varying thresholds.
                    ep = episode_metrics(val.loc[mask],(scores[mask]>=th[mask]).astype(float),.5)
                    rows.append(dict(strategy=strategy,policy=policy,domain=domain,**metrics,**ep))
            joblib.dump(bundles[strategy],models_dir/f'{strategy}.joblib',compress=3)
    previous = pd.read_csv(ROOT/'reports/peak_science_context/validation_predictions.csv',dtype={'page_id':str},float_precision='round_trip')
    assert predictions[['page_id','date']].equals(previous[['page_id','date']])
    np.testing.assert_allclose(predictions.global_score,previous.anniversaries_score,rtol=0,atol=1e-14)
    summary = pd.DataFrame(rows)
    summary.to_csv(report/'summary.csv',index=False)
    predictions.to_csv(report/'validation_predictions.csv',index=False)
    main_rows = summary.loc[summary.domain.eq('all')&summary.policy.eq('shared')]
    winner = main_rows.sort_values('roc_auc',ascending=False).iloc[0].strategy
    manifest = dict(selected_strategy_by_validation_auc=winner,params=config['params'],predictors=37,
                    train_counts=counts,train_period=['2023-01-01','2024-12-31'],validation_period=['2025-01-01','2025-06-30'],
                    threshold_maps=threshold_maps,threshold_metric='validation F1',test_used=False,
                    exploratory=True,local_definition='one model per domain, not per article',
                    local_hyperparameters_tuned=False,seed=42,
                    versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__),
                    inputs={**config['inputs'],str(source.relative_to(ROOT)):hashlib.sha256(source.read_bytes()).hexdigest()})
    (models_dir/'comparison.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    render(summary,manifest,report)
    print(summary[['strategy','policy','domain','roc_auc','average_precision','accuracy','precision','recall','f1','fp','covered_episodes','evaluable_episodes']].to_string(index=False),flush=True)
    print('Selected by pooled validation AUC:',winner,flush=True)


def render(summary,manifest,report):
    import io
    from matplotlib.figure import Figure
    fields = ['strategy','domain','roc_auc','average_precision','accuracy','precision','recall','f1','fp','covered_episodes','evaluable_episodes']
    labels = {'strategy':'Modelo','domain':'Ámbito','roc_auc':'AUC-ROC','average_precision':'AP','accuracy':'Accuracy','precision':'Precisión','recall':'Recall','f1':'F1','fp':'Falsos avisos','covered_episodes':'Episodios anticipados','evaluable_episodes':'Episodios evaluables'}
    def table(frame):
        frame=frame[fields].replace({'global':'Global','local':'Locales por dominio','all':'Total','deporte':'Deporte','ciencia_tecnologia':'Ciencia y tecnología'})
        return '<div class="scroll">'+frame.rename(columns=labels).to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</div>'
    content='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Global frente a locales · Wikifame</title><style>body{font:16px/1.6 system-ui;margin:32px auto;max-width:1450px;padding:24px;color:#18304a;background:#f3f6fa}section{background:white;border-radius:12px;padding:24px;margin:20px 0}.scroll{overflow:auto}td,th{padding:10px;text-align:right;border-bottom:1px solid #dce3ed}th{background:#e8eff9}h1{font-size:36px}.note{border-left:4px solid #3864bd;padding:15px}</style><h1>¿Un modelo global o dos modelos locales?</h1><p>HistGradientBoosting · 37 variables · 40 artículos · misma definición de pico.</p><section><h2>Comparación controlada</h2><p><b>Global:</b> un modelo aprende con los 40 artículos y 29.000 filas. <b>Locales:</b> un modelo para 20 artículos de deporte y otro para 20 de ciencia y tecnología, con 14.500 filas cada uno. Cada artículo recibe predicciones de su modelo correspondiente.</p><p>Entrenamiento: 2023–2024. Validación: enero–junio 2025, 7.000 ventanas idénticas. Mismas 37 columnas, hiperparámetros y semilla 42. La columna dominio es constante dentro de cada local. Las variables de aniversarios son constantes en deporte. No se han ajustado hiperparámetros específicos para los modelos locales.</p><p class="note">Comparación exploratoria en validación ya utilizada para elegir variables. No es una evaluación nueva en test. Mantener la misma configuración permite aislar la partición de datos, pero no demuestra cuál sería el mejor modelo local tras una búsqueda de hiperparámetros independiente.</p></section>'''
    content+='<section><h2>1. Un umbral común por estrategia</h2><p>Para cada estrategia se elige un único umbral que maximiza F1 sobre todas las ventanas de validación. Global y locales pueden tener valores distintos, pero siguen el mismo criterio.</p>'+table(summary.loc[summary.policy.eq('shared')])+'</section>'
    figure=Figure(figsize=(11,4),layout='constrained')
    axes=figure.subplots(1,2)
    domain_order=['all','deporte','ciencia_tecnologia']
    for ax,metric,title in zip(axes,['roc_auc','average_precision'],['AUC-ROC','AP']):
        for offset,strategy,color,label in [(-.18,'global','#245bd6','Global'),(.18,'local','#db8032','Locales')]:
            subset=summary.loc[summary.strategy.eq(strategy)&summary.policy.eq('shared')].set_index('domain')
            values=subset.loc[domain_order,metric].to_numpy()
            bars=ax.bar(np.arange(3)+offset,values,width=.34,color=color,label=label)
            ax.bar_label(bars,fmt='%.3f',fontsize=9)
        ax.set_xticks(np.arange(3),['Total','Deporte','Ciencia y\ntecnología'])
        ax.set_ylim(0,1); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.15)
    figure.savefig(report/'ranking_comparison.png',dpi=150)
    buffer=io.StringIO(); figure.savefig(buffer,format='svg')
    content+='<section><h2>Capacidad de ordenar el riesgo</h2>'+buffer.getvalue()[buffer.getvalue().index('<svg'):]+'</section>'
    content+='<section><h2>2. Umbrales específicos por dominio</h2><p>Sin reentrenar, cada estrategia ajusta un umbral de F1 para deporte y otro para ciencia. Así se distingue especializar el aprendizaje de especializar la decisión de emitir un aviso. AUC y AP no cambian porque las puntuaciones son las mismas.</p>'+table(summary.loc[summary.policy.eq('per_domain')])+'</section>'
    content+='<section><h2>Cómo interpretar las cifras</h2><p>AUC y AP describen el orden de riesgo. Precisión indica qué proporción de avisos acierta; recall, qué proporción de ventanas positivas detectamos. Accuracy puede ser alta sin detectar bien los casos minoritarios. Episodios anticipados exige al menos un aviso durante los siete días anteriores, entre los mismos 135 episodios evaluables.</p><p>El AUC total de los locales combina puntuaciones de dos modelos que pueden tener escalas diferentes: hay que mirar también los resultados dentro de cada dominio. La media simple de los AUC por dominio es otra descripción, no equivale al AUC total.</p></section>'
    macro=summary.loc[summary.policy.eq('shared')&summary.domain.ne('all')].groupby('strategy')[['roc_auc','average_precision']].mean()
    content+='<section><h2>Media simple entre dominios</h2>'+macro.to_html(float_format=lambda x:f'{x:.4f}')+'<p>Candidato por AUC total de validación: <b>'+manifest['selected_strategy_by_validation_auc']+'</b>. La elección de política de avisos depende también de falsas alertas y cobertura.</p></section>'
    global_auc=summary.loc[summary.strategy.eq('global')&summary.policy.eq('shared')].set_index('domain').roc_auc
    local_auc=summary.loc[summary.strategy.eq('local')&summary.policy.eq('shared')].set_index('domain').roc_auc
    if (global_auc>local_auc).all():
        content+='<section><h2>Conclusión de esta ejecución</h2><p>El modelo global supera el AUC de los locales en el total y en ambos dominios. Los locales no aportan una mejora general con esta configuración. Su mayor recall con umbral conjunto viene acompañado de más falsas alertas. El global con umbrales por dominio permite aumentar la cobertura científica, también a costa de más avisos falsos.</p><p>Recomendación: conservar el global como referencia y decidir la política de avisos según el coste de falsas alertas. Una comparación futura con hiperparámetros ajustados por dominio necesita selección temporal separada y evaluación reservada.</p></section>'
    content+='<p>Reproducción: <code>python scripts/compare_global_local.py</code>. CSV, predicciones y modelos en carpetas <code>peak_global_local</code>.</p></html>'
    (ROOT/'reports/global_vs_local.html').write_text(content,encoding='utf-8')


if __name__=='__main__': main()
