"""Known historical anniversaries and previously documented announced events."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ANNIVERSARIES=ROOT/'data/raw/scientist_anniversaries.csv'
EVENTS=ROOT/'reports/peak_scheduled_events.csv'
GROUPS={
    'anniversaries':['anniversary_next_7d','days_to_anniversary'],
    'event_countdown':['science_event_days','science_event_count_7d'],
}

def context_features(history,anniversaries=None,events=None):
    anniversaries=pd.read_csv(ANNIVERSARIES,dtype={'page_id':str}) if anniversaries is None else anniversaries
    events=pd.read_csv(EVENTS,dtype={'page_id':str}) if events is None else events
    dates=pd.DatetimeIndex(sorted(pd.to_datetime(history.date).unique()))
    pages=sorted(history.page_id.unique())
    keys=pd.MultiIndex.from_product([dates,pages],names=['date','page_id'])
    result=pd.DataFrame(index=keys)
    result['anniversary_next_7d']=0.
    result['days_to_anniversary']=366.
    result['science_event_days']=31.
    result['science_event_count_7d']=0.
    for row in anniversaries.itertuples(index=False):
        if row.page_id not in pages: continue
        origin=pd.Timestamp(row.historical_date)
        # This catalogue contains only historical facts predating training.
        if origin>=dates.min(): raise ValueError('Anniversary not known before this history')
        for year in range(dates.min().year,dates.max().year+2):
            try: event=pd.Timestamp(year,origin.month,origin.day)
            except ValueError: continue # Feb 29 anniversaries only in leap years.
            delta=(event-dates).days.to_numpy()
            eligible=(delta>=1)&(delta<=366)
            k=pd.MultiIndex.from_product([dates[eligible],[row.page_id]],names=keys.names)
            result.loc[k,'days_to_anniversary']=np.minimum(result.loc[k,'days_to_anniversary'],delta[eligible])
            k=pd.MultiIndex.from_product([dates[(delta>=1)&(delta<=7)],[row.page_id]],names=keys.names)
            result.loc[k,'anniversary_next_7d']=1.
    for row in events.itertuples(index=False):
        if row.page_id not in pages or row.domain!='ciencia_tecnologia' or row.status!='verificado': continue
        event,announced=pd.Timestamp(row.scheduled_date),pd.Timestamp(row.announcement_date)
        if announced>=event: raise ValueError('Event not announced in advance')
        delta=(event-dates).days.to_numpy()
        # Conservative next-day availability because intraday publication times are unknown.
        eligible=(dates>announced)&(delta>=1)&(delta<=30)
        k=pd.MultiIndex.from_product([dates[eligible],[row.page_id]],names=keys.names)
        result.loc[k,'science_event_days']=np.minimum(result.loc[k,'science_event_days'],delta[eligible])
        k=pd.MultiIndex.from_product([dates[eligible&(delta<=7)],[row.page_id]],names=keys.names)
        result.loc[k,'science_event_count_7d']+=1.
    return result

def main():
    from experiment_error_features import main as run
    description='''<h1>Aniversarios y eventos de ciencia y tecnología</h1><p>Entrenamiento 2023–2024; validación enero–junio 2025; 40 artículos. Misma definición original de pico, arquitectura y selección por AUC. Umbral por F1 de validación.</p><p>Se incluyen las fechas de nacimiento de los cuatro científicos y las de fallecimiento de los tres fallecidos. El catálogo completo se aplica tanto a entrenamiento como a validación, sin seleccionar solo aniversarios que coinciden con picos. Fuentes verificadas retrospectivamente en 2026: son hechos históricos anteriores al entrenamiento, no anuncios nuevos.</p><p>Dos variables: aniversario en los próximos siete días y días hasta el siguiente. Otras dos: días hasta el siguiente evento científico documentado y número de eventos en siete días. Se reutiliza el catálogo de eventos existente, que es incompleto; ausencia de registro no demuestra ausencia de eventos. Los anuncios se incorporan al día siguiente de su publicación. No se han añadido lanzamientos retrospectivamente por coincidir con un pico.</p><p>Fuentes de aniversarios: <a href="https://www.nps.gov/people/manhattan-project-pioneers-albert-einstein.htm">NPS: Einstein</a>, <a href="https://www.mariecurie.org.uk/about-us/our-history/marie-curie-the-scientist">Marie Curie</a>, <a href="https://www.turing.org.uk/">Andrew Hodges: Turing</a>, <a href="https://www.pas.va/en/academicians/ordinary/doudna.html">Academia Pontificia: Doudna</a>.</p>'''
    run(feature_builder=context_features,groups=GROUPS,experiment='peak_science_context',
        report_file='contexto_cientifico.html',description=description,extra_inputs=(ANNIVERSARIES,EVENTS))
    # Compare identical eligible episodes, not just overlapping positive windows.
    import json
    report=ROOT/'reports/peak_science_context'
    predictions=pd.read_csv(report/'validation_predictions.csv',dtype={'page_id':str},float_precision='round_trip')
    episodes=pd.read_csv(ROOT/'reports/peak_definition_audit/episodes.csv',dtype={'page_id':str})
    selection=json.loads((ROOT/'models/peak_science_context/selection.json').read_text())
    lookup=predictions.set_index(['page_id','date'])
    for name in selection['variants']:
        covered=[]
        for row in episodes.itertuples():
            keys=[(row.page_id,str((pd.Timestamp(row.date)-pd.Timedelta(days=i)).date())) for i in range(1,8)]
            covered.append(bool(lookup.loc[keys,name+'_alert'].any()))
        episodes[name+'_covered']=covered
        assert sum(covered)==selection['variants'][name]['episodes']['covered_episodes']
    episodes.to_csv(report/'episode_comparison.csv',index=False)
    names=['baseline_covered',selection['selected']+'_covered']
    coverage=episodes.groupby('domain')[list(dict.fromkeys(names))].sum()
    path=ROOT/'reports/contexto_cientifico.html'
    content=path.read_text(encoding='utf-8')
    content=content.replace('</html>','<h2>Episodios anticipados por dominio</h2>'+coverage.to_html()+
        '<p>Se comparan los mismos 135 episodios evaluables. La cobertura por episodio y el recall por ventana miden cosas distintas: aumentar ventanas acertadas no garantiza anticipar más episodios diferentes.</p></html>')
    path.write_text(content,encoding='utf-8')

if __name__=='__main__': main()
