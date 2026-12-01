"""Error-driven features, fixed labels and architecture, validation-only comparison."""
import json
import hashlib
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
try:
    from .momentum_features import momentum_table, GROUPS as MOMENTUM
    from .audit_peak_definition import classify, future_max
except ImportError:
    from momentum_features import momentum_table, GROUPS as MOMENTUM
    from audit_peak_definition import classify, future_max

GROUPS = {
    'episode_state': ['active_peak', 'active_peak_age', 'recent_start_3d'],
    'annual_calendar': ['calendar_year_max_ratio', 'calendar_year_high_days'],
}

def error_features(history):
    views = history.pivot(index='date',columns='page_id',values='lag_1').sort_index().asfreq('D')
    state = classify(views)
    high, starts = state['high'], state['starts']
    elapsed = pd.DataFrame(np.broadcast_to(np.arange(len(views))[:,None],views.shape),index=views.index,columns=views.columns)
    age = (elapsed-elapsed.where(high.ne(1)).ffill()).where(high.notna())
    ratio = views/state['threshold']
    # Calendar-year anniversaries, rather than the existing 52-week alignment.
    # Every mapped target observation is at least 358 days before issue time.
    fields = {'active_peak':high,'active_peak_age':age,'recent_start_3d':starts.rolling(4).max()}
    for name,wide in [('calendar_year_max_ratio',future_max(ratio)),
                      ('calendar_year_high_days',sum(high.shift(-i) for i in range(1,8)))]:
        prior = views.index-pd.DateOffset(years=1)
        aligned = wide.reindex(prior)
        aligned.index = views.index
        fields[name] = aligned
    keys = pd.MultiIndex.from_product([views.index,views.columns],names=['date','page_id'])
    return pd.DataFrame({k:v.to_numpy().ravel() for k,v in fields.items()},index=keys)

def main(feature_builder=error_features, groups=GROUPS, experiment='peak_error_features',
         report_file='variables_por_errores.html', description=None, extra_inputs=()):
    from train_peak_risk import ROOT,DATASET,TRAIN_PATH,VALIDATION_PATH,TRAIN_PERIOD,PERIODS,CONTEXT_FIELDS,enrich_frames,grouped_metrics
    from train_peak_models import load_data,build_pipeline,best_threshold
    from ablate_peak_risk import episode_metrics
    report=ROOT/'reports'/experiment; report.mkdir(parents=True,exist_ok=True)
    models=ROOT/'models'/experiment; models.mkdir(parents=True,exist_ok=True)
    source=ROOT/'models/peak_risk/selection.json'
    config=json.loads(source.read_text())['selected']
    train=load_data(TRAIN_PATH,*TRAIN_PERIOD,context_features=CONTEXT_FIELDS)
    val=load_data(VALIDATION_PATH,*PERIODS['validation'],context_features=CONTEXT_FIELDS)
    train,val=enrich_frames(train,val)
    history=pd.read_csv(DATASET,usecols=['date','page_id','lag_1'],dtype={'page_id':str},parse_dates=['date'])
    history=history.loc[history.date<=pd.to_datetime(val.date).max()]
    table=momentum_table(history).join(feature_builder(history))
    for frame in (train,val):
        keys=pd.MultiIndex.from_arrays([pd.to_datetime(frame.date),frame.page_id])
        for field in table: frame[field]=table[field].reindex(keys).to_numpy()
    rows=[]; bundles={}; predictions=val[['page_id','date','domain','peak_next_7d']].copy()
    trials={'baseline':[],**groups,'both':sum(groups.values(),[])}
    with threadpool_limits(limits=2):
        for name,added in trials.items():
            features=config['predictors_added']+MOMENTUM['acceleration']+added
            model=build_pipeline('hist_gradient_boosting',config['params'],False,'global',extra_numeric_features=features,context_features=CONTEXT_FIELDS)
            model.fit(train,train.peak_next_7d)
            scores=model.predict_proba(val)[:,1]; threshold=best_threshold(val.peak_next_7d,scores)
            metrics=list(grouped_metrics(val,scores,threshold))
            for row in metrics:
                row['accuracy']=(row['tn']+row['tp'])/row['rows']
                rows.append(dict(variant=name,**row))
            bundles[name]=dict(model=model,added=added,threshold=threshold,validation=metrics[0],episodes=episode_metrics(val,scores,threshold))
            predictions[name+'_score']=scores; predictions[name+'_alert']=(scores>=threshold).astype(int)
            print(name,metrics[0],flush=True)
    selected=max(bundles,key=lambda n:(bundles[n]['validation']['roc_auc'],-len(bundles[n]['added'])))
    joblib.dump(bundles[selected],models/'selected.joblib',compress=3)
    summary=pd.DataFrame(rows); summary.to_csv(report/'summary.csv',index=False)
    predictions.to_csv(report/'validation_predictions.csv',index=False)
    manifest=dict(selected=selected,selection_metric='validation roc_auc',threshold_metric='validation F1',test_used=False,exploratory=True,params=config['params'],groups=groups,
        versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__),
        inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [DATASET,TRAIN_PATH,VALIDATION_PATH,source,*extra_inputs]},
        variants={n:{k:v for k,v in b.items() if k!='model'} for n,b in bundles.items()})
    (models/'selection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    fields=['variant','domain','roc_auc','average_precision','accuracy','precision','recall','f1','fp','fn']
    content='''<!doctype html><html lang="es"><meta charset="utf-8"><title>Variables basadas en errores</title><style>body{font:16px/1.6 system-ui;max-width:1300px;margin:40px auto;padding:20px}td,th{padding:9px;border-bottom:1px solid #ccc}div{overflow:auto}</style><h1>Variables basadas en errores</h1><p>40 artículos; entrenamiento 2023–2024, validación enero–junio 2025. Definición original y mismos hiperparámetros. Selección exploratoria por AUC; umbral por F1. No se usa test.</p><p>Estado del episodio: día actualmente alto, duración de la racha alta e inicio en los últimos tres días. Calendario anual: intensidad máxima y días altos en los siete días equivalentes del año natural anterior, para captar recurrencias de fecha fija que el desplazamiento existente de 52 semanas puede desalinear. Ninguna variable usa observaciones futuras al emitir la predicción.</p>'''
    if description:
        content=content[:content.index('<h1>')]+description
    content+='<p>Seleccionado: <b>'+selected+'</b>.</p><div>'+summary[fields].to_html(index=False,float_format=lambda x:f'{x:.6f}')+'</div><p>La validación se ha usado previamente para diagnosticar errores: se requiere confirmación temporal independiente. Los modelos anteriores se conservan.</p></html>'
    (ROOT/'reports'/report_file).write_text(content,encoding='utf-8')
    print('Selected',selected)

if __name__=='__main__': main()
