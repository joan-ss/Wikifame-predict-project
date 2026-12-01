"""Validation-only error audit and sensitivity of peak semantics, without retraining."""

import hashlib
import html
import io
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

try:
    from .train_peak_models import ROOT, validation_metrics
except ImportError:
    from train_peak_models import ROOT, validation_metrics


DEFINITIONS = {
    'original': (2., 3., 0),
    'lower_floor': (1.5, 3., 0),
    'lower_iqr': (2., 2., 0),
    'moderate': (1.5, 2., 0),
    'merge_gap_2d': (2., 3., 2),
}
LABELS = {
    'original': 'Actual: màxim(2 × mediana, mediana + 3 × IQR)',
    'lower_floor': 'Mínim 1,5 × mediana; manté 3 × IQR',
    'lower_iqr': 'Manté mínim 2 × mediana; baixa a 2 × IQR',
    'moderate': 'Moderat: màxim(1,5 × mediana, mediana + 2 × IQR)',
    'merge_gap_2d': 'Llindar actual; agrupa pauses de fins a 2 dies',
}


def classify(views, floor=2., iqr_factor=3., gap=0):
    """Strict exceedance; current day excluded from reference; short gaps suppress restarts."""
    past = views.shift().rolling(30)
    median = past.median()
    iqr = past.quantile(.75) - past.quantile(.25)
    threshold = np.maximum(floor * median, median + iqr_factor * iqr)
    high = views.gt(threshold).astype(float).where(views.notna() & threshold.notna())
    previous = high.shift().rolling(gap + 1).max()
    starts = (high.eq(1) & previous.eq(0)).astype(float)
    starts = starts.where(high.eq(0) | (high.notna() & previous.notna()))
    return dict(threshold=threshold, high=high, starts=starts, median=median, iqr=iqr)


def future_max(wide, first=1, last=7):
    """Require every daily observation in a calendar-based forward window."""
    # Reverse rolling avoids losing the first complete forward windows.
    return wide.iloc[::-1].shift(first).rolling(last - first + 1).max().iloc[::-1]


def lookup(wide, frame):
    dates = wide.index.get_indexer(pd.to_datetime(frame.date))
    pages = wide.columns.get_indexer(frame.page_id)
    if (dates < 0).any() or (pages < 0).any():
        raise ValueError('Prediction without matching daily observation')
    return wide.to_numpy()[dates, pages]


def make_episode_rows(state, views, predictions, threshold, metadata):
    keys = {(r.page_id, pd.Timestamp(r.date)): (r.score, r.alert)
            for r in predictions.itertuples(index=False)}
    result = []
    starts = state['starts']
    for page_id in starts:
        for day in starts.index[starts[page_id].eq(1) & starts.index.to_series().between('2025-01-01', '2025-06-30')]:
            prior = [(page_id, day-pd.Timedelta(days=i)) for i in range(1, 8)]
            if not all(key in keys for key in prior):
                continue
            scores = [keys[key][0] for key in prior]
            leads = [i for i, key in enumerate(prior, 1) if keys[key][1]]
            end = day
            while end + pd.Timedelta(days=1) in views.index and state['high'].loc[end + pd.Timedelta(days=1), page_id] == 1:
                end += pd.Timedelta(days=1)
            traffic = views.loc[day:end, page_id]
            result.append(dict(page_id=page_id, title=metadata.loc[page_id, 'title'],
                               domain=metadata.loc[page_id, 'domain'], date=str(day.date()),
                               end_date=str(end.date()), duration_days=len(traffic),
                               start_views=float(views.loc[day, page_id]), max_views=float(traffic.max()),
                               start_threshold=float(state['threshold'].loc[day, page_id]),
                               start_to_threshold=float(views.loc[day,page_id]/state['threshold'].loc[day,page_id]),
                               covered=bool(leads), max_prior_score=max(scores),
                               lead_days=max(leads) if leads else None,
                               previous_day_high=bool(state['high'].loc[day-pd.Timedelta(days=1),page_id]),
                               score_threshold=threshold))
    return pd.DataFrame(result)


def plot_case(views, states, row, predictions, image_path=None):
    page_id, day = row['page_id'], pd.Timestamp(row['date'])
    lo, hi = max(views.index.min(), day-pd.Timedelta(days=21)), min(views.index.max(), day+pd.Timedelta(days=16))
    series = views.loc[lo:hi, page_id]
    fig = Figure(figsize=(10.5, 3.4), layout='constrained')
    ax = fig.subplots()
    ax.plot(series.index, series, label='Visites', color='#245bd6', linewidth=1.7)
    for name, color, label in [('original', '#a85e13', 'Llindar actual'), ('lower_iqr', '#229169', 'Llindar amb 2 IQR')]:
        ax.plot(series.index, states[name]['threshold'].loc[lo:hi,page_id], '--', color=color, label=label)
    high = states['original']['starts'].loc[lo:hi,page_id].eq(1)
    ax.scatter(series.index[high], series[high], c='#bf244f', s=32, label='Inici actual', zorder=5)
    local = predictions.loc[predictions.page_id.eq(page_id) & pd.to_datetime(predictions.date).between(lo, hi) & predictions.alert]
    if len(local):
        dates = pd.to_datetime(local.date)
        ax.scatter(dates, views.loc[dates,page_id], marker='^', c='#7650ab', s=35, label='Avís emès', zorder=4)
    ax.axvspan(day+pd.Timedelta(days=1), min(day+pd.Timedelta(days=7),hi), color='#8fa9ce', alpha=.18, label='7 dies següents')
    ax.axvline(day,color='#555',linewidth=1)
    ax.set_title(f"{row['title']} · {row['date']} · {row['category']}")
    ax.set_ylabel('Visites diàries')
    ax.tick_params(axis='x', labelrotation=25)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, loc='upper left', ncol=3)
    buf = io.StringIO()
    fig.savefig(buf,format='svg')
    if image_path:
        fig.savefig(image_path,dpi=130)
    return buf.getvalue()[buf.getvalue().index('<svg'):]


def main():
    report = ROOT / 'reports/peak_definition_audit'
    report.mkdir(parents=True,exist_ok=True)
    predictions_path = ROOT / 'reports/peak_momentum/validation_predictions.csv'
    manifest_path = ROOT / 'models/peak_momentum/selection.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    selected = manifest['selected']
    threshold = manifest['variants'][selected]['threshold']
    pred = pd.read_csv(predictions_path,dtype={'page_id':str},float_precision='round_trip')
    pred['score'] = pred[selected+'_score']
    pred['alert'] = pred.score >= threshold
    assert np.array_equal(pred.alert.astype(int),pred[selected+'_alert'])
    meta = pd.read_csv(ROOT/'data/raw/articles.csv',dtype={'page_id':str}).set_index('page_id')
    raw_paths = [ROOT/'data/raw/pageviews_2022.csv', ROOT/'data/raw/pageviews.csv']
    raw = pd.concat([pd.read_csv(p,dtype={'page_id':str},parse_dates=['date']) for p in raw_paths],ignore_index=True)
    # Do not inspect the historical test: every diagnostic ends at validation end.
    raw = raw.loc[raw.date <= '2025-06-30']
    if raw.duplicated(['page_id','date']).any():
        raise ValueError('Duplicate traffic day')
    views = raw.pivot(index='date',columns='page_id',values='views').sort_index().asfreq('D')
    states = {name:classify(views,*params) for name,params in DEFINITIONS.items()}
    summaries, audits = [], pred[['page_id','date','target_start','target_end','domain','peak_next_7d','score','alert']].copy()
    candidate_events, definition_changes = [], []
    for name,state in states.items():
        target = lookup(future_max(state['starts']),pred)
        assert np.isfinite(target).all()
        audits[name+'_label'] = target.astype(int)
        if name == 'original':
            np.testing.assert_array_equal(target,pred.peak_next_7d)
        original_starts = states['original']['starts'].loc['2025-01-01':'2025-06-30']
        current_starts = state['starts'].loc[original_starts.index]
        definition_changes.append(dict(definition=name,
            added_start_dates=int((current_starts.eq(1)&original_starts.eq(0)).sum().sum()),
            removed_start_dates=int((current_starts.eq(0)&original_starts.eq(1)).sum().sum()),
            added_positive_windows=int(np.sum((target==1)&pred.peak_next_7d.eq(0))),
            removed_positive_windows=int(np.sum((target==0)&pred.peak_next_7d.eq(1)))))
        if name != 'original':
            for page_id in current_starts:
                for day in current_starts.index[current_starts[page_id].eq(1)&original_starts[page_id].eq(0)]:
                    candidate_events.append(dict(definition=name,page_id=page_id,
                        title=meta.loc[page_id,'title'],domain=meta.loc[page_id,'domain'],date=str(day.date()),
                        views=float(views.loc[day,page_id]),median_30=float(state['median'].loc[day,page_id]),
                        iqr_30=float(state['iqr'].loc[day,page_id]),
                        old_threshold=float(states['original']['threshold'].loc[day,page_id]),
                        alternative_threshold=float(state['threshold'].loc[day,page_id]),
                        views_to_median=float(views.loc[day,page_id]/state['median'].loc[day,page_id]),
                        original_day_high=bool(states['original']['high'].loc[day,page_id])))
        for domain in ['all', *sorted(pred.domain.unique())]:
            mask = np.ones(len(pred),dtype=bool) if domain == 'all' else pred.domain.eq(domain).to_numpy()
            metrics = validation_metrics(target[mask],pred.score.to_numpy()[mask],threshold)
            metrics['accuracy'] = (metrics['tp']+metrics['tn'])/metrics['rows']
            relevant = state['starts'].loc['2025-01-01':'2025-06-30']
            columns = relevant.columns if domain == 'all' else meta.index[meta.domain.eq(domain)]
            summaries.append(dict(definition=name,domain=domain,description=LABELS[name],
                                  starts=int(relevant[columns].sum().sum()),
                                  high_days=int(state['high'].loc['2025-01-01':'2025-06-30',columns].sum().sum()),
                                  changed_labels=int(np.sum(target[mask]!=pred.peak_next_7d.to_numpy()[mask])),**metrics))
    audits['title'] = audits.page_id.map(meta.title)
    audits['issue_high'] = lookup(states['original']['high'],pred).astype(bool)
    audits['issue_views'] = lookup(views,pred)
    audits['issue_threshold'] = lookup(states['original']['threshold'],pred)
    audits['future_any_high'] = lookup(future_max(states['original']['high']),pred).astype(bool)
    audits['future_max_threshold_ratio'] = lookup(future_max(views/states['original']['threshold']),pred)
    audits['future_max_views'] = lookup(future_max(views),pred)
    audits['future_max_to_issue_views'] = (1+audits.future_max_views)/(1+audits.issue_views)
    audits['start_previous_3d'] = lookup(states['original']['starts'].rolling(4).max(),pred).astype(bool)
    late = lookup(future_max(states['original']['starts'],8,14),pred)
    audits['start_days_8_14'] = late # NaN near end of validation: not assumed negative.
    audits['outcome'] = np.select([
        audits.alert & audits.original_label.eq(1), audits.alert & audits.original_label.eq(0),
        ~audits.alert & audits.original_label.eq(1)],['TP','FP','FN'], default='TN')
    fp = audits.outcome.eq('FP')
    audits['category'] = 'Altres'
    audits.loc[fp,'category'] = 'FP: sense senyal proper segons aquestes regles'
    # Ordered mutually exclusive categories; additional flags retain overlaps.
    checks = [
        (audits.future_max_threshold_ratio.ge(.8), 'FP: futur a prop del llindar (80–100 %)'),
        (audits.start_days_8_14.eq(1), 'FP: inici posterior (dies 8–14)'),
        (audits.lower_floor_label.eq(1) | audits.lower_iqr_label.eq(1) | audits.moderate_label.eq(1), 'FP: inici amb algun llindar alternatiu'),
        (audits.start_previous_3d, 'FP: inici ja produït en els últims 3 dies'),
        (audits.issue_high, 'FP: el dia de l’avís ja és alt'),
    ]
    for mask,label in checks:
        audits.loc[fp & mask,'category'] = label
    audits.to_csv(report/'window_audit.csv',index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(report/'definition_sensitivity.csv',index=False)
    changes = pd.DataFrame(definition_changes)
    changes.to_csv(report/'definition_changes.csv',index=False)
    candidates = pd.DataFrame(candidate_events)
    candidates.to_csv(report/'candidate_starts.csv',index=False)
    episodes = make_episode_rows(states['original'],views,pred,threshold,meta)
    episodes.to_csv(report/'episodes.csv',index=False)
    episode_domains = episodes.groupby('domain').covered.agg(evaluable_episodes='count',covered_episodes='sum').reset_index()
    episode_domains['missed_episodes'] = episode_domains.evaluable_episodes - episode_domains.covered_episodes
    episode_domains['coverage'] = episode_domains.covered_episodes/episode_domains.evaluable_episodes
    episode_domains.to_csv(report/'episodes_by_domain.csv',index=False)
    error_groups = audits.groupby(['domain','outcome']).size().rename('windows').reset_index()
    error_groups.to_csv(report/'errors_by_domain.csv',index=False)
    categories = audits.loc[fp].groupby('category').size().sort_values(ascending=False).rename('windows').reset_index()
    categories['share_of_fp'] = categories.windows/fp.sum()
    categories.to_csv(report/'false_alert_categories.csv',index=False)
    flags = {name:int((fp & flag).sum()) for name,flag in {
        'issue_already_high':audits.issue_high,
        'start_in_previous_3_days':audits.start_previous_3d,
        'high_day_in_next_7_but_no_start':audits.future_any_high,
        'alternative_start_moderate':audits.moderate_label.eq(1),
        'alternative_start_any':audits.lower_floor_label.eq(1)|audits.lower_iqr_label.eq(1)|audits.moderate_label.eq(1),
        'future_near_threshold_80pct':audits.future_max_threshold_ratio.ge(.8),
        'start_days_8_14':audits.start_days_8_14.eq(1),
    }.items()}
    # Select diverse inspection cases without treating the plots as human ground truth.
    cases = []
    for category,group in audits.loc[fp].groupby('category'):
        sample = group.sort_values('score',ascending=False).drop_duplicates('page_id').head(2)
        cases.extend(sample.to_dict('records'))
    missing = episodes.loc[~episodes.covered].sort_values('max_views',ascending=False).drop_duplicates('page_id').head(4)
    for row in missing.to_dict('records'):
        # Plot the last admissible issue date, one day before the missed onset.
        row['date'] = str((pd.Timestamp(row['date'])-pd.Timedelta(days=1)).date())
        row['category'] = 'Episodi no anticipat: inici l’endemà'
        cases.append(row)
    threshold_cases = candidates.loc[candidates.definition.eq('lower_iqr')&~candidates.original_day_high]
    threshold_cases = threshold_cases.sort_values('views',ascending=False).drop_duplicates('page_id').head(6)
    for row in threshold_cases.to_dict('records'):
        row['category'] = 'Inici amb 2 IQR que la regla actual no marca'
        cases.append(row)
    pd.DataFrame(cases).to_csv(report/'review_cases.csv',index=False)
    audit = dict(model=selected,model_threshold=threshold,validation_rows=len(pred),
                 period='2025-01-01 to 2025-06-30 target dates',test_used=False,retrained=False,
                 source_model_unchanged=True,definitions=DEFINITIONS,
                 false_alert_flags_overlapping=flags,
                 false_alert_future14_unknown=int((fp & audits.start_days_8_14.isna()).sum()),
                 evaluable_episodes=len(episodes),covered_episodes=int(episodes.covered.sum()),
                 inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [*raw_paths,predictions_path,manifest_path]})
    (report/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    def table(frame):
        return '<div class="scroll">'+frame.to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</div>'
    content = '''<!doctype html><html lang="ca"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Errors i definició de pic</title>
<style>body{font:16px/1.6 system-ui;max-width:1260px;margin:30px auto;padding:20px;background:#f4f7fb;color:#18304a}section{background:white;padding:22px;margin:22px 0;border-radius:12px}.scroll{overflow:auto}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}svg{width:100%;height:auto}.note{border-left:4px solid #ac6530;padding:16px;background:#fff2df}h1{font-size:36px}</style>
<h1>Errors del model i definició de pic</h1><p>Diagnòstic de validació · 40 articles · gener–juny de 2025 · model de 35 variables.</p>
<p class="note">No s’ha reentrenat cap model ni modificat cap etiqueta original. Canviar la definició canvia allò que intentem predir: les mètriques alternatives són un diagnòstic amb les mateixes puntuacions i el mateix llindar, no una millora del model. No s’ha utilitzat el test històric.</p>
<section><h2>Què prediu exactament el model?</h2><p>Un dia és alt quan les visites superen estrictament el màxim entre el doble de la mediana dels 30 dies anteriors i aquesta mediana més tres IQR. Un episodi comença quan un dia alt segueix un dia no alt. La predicció pregunta si començarà un episodi entre demà i set dies després: un pic començat avui queda fora de l’objectiu.</p>
<p>La regla pot deixar fora pujades menors del doble de la mediana, pujades en articles molt variables i períodes alts sostinguts als quals la referència de 30 dies ja s’ha adaptat. També pot separar un únic esdeveniment en diversos episodis si hi ha baixades breus sota el llindar. Aquests són límits de la definició, no proves que cada cas descartat sigui un pic real.</p></section>'''
    metrics_fields = ['domain','roc_auc','average_precision','accuracy','precision','recall','f1','tp','fp','fn','tn']
    content += '<section><h2>Mètriques actuals, sense canvis</h2>'+table(summary.loc[summary.definition.eq('original'),metrics_fields])
    content += f'<p>Episodis avaluables: {len(episodes)}; anticipats: {int(episodes.covered.sum())}; no anticipats: {int((~episodes.covered).sum())}. Un episodi pot generar diverses finestres positives i diversos avisos.</p>'+table(episode_domains)+'</section>'
    content += '<section><h2>Què passa amb els falsos avisos?</h2><p>Categories excloents: prioritat a dia d’emissió ja alt, inici en els últims tres dies, alguna definició alternativa, inici als dies 8–14, proximitat al llindar i resta. Són finestres diàries, no esdeveniments independents.</p>'+table(categories)
    content += '<p>Indicadors que se solapen:</p>'+table(pd.DataFrame([dict(indicator=k,windows=v) for k,v in flags.items()]))+'</section>'
    content += '<section><h2>Sensibilitat a la definició</h2><p>Les mateixes 7.000 puntuacions i el mateix llindar fix. Cap entrenament ni selecció de llindar alternatiu. Baixar el llindar no garanteix conservar tots els inicis: pot unir dos episodis i desplaçar-ne l’inici. Una accuracy superior tampoc demostra que la nova definició sigui millor. L’AP també depèn de la proporció de positius, que canvia amb cada definició.</p>'
    content += table(summary.loc[summary.domain.eq('all'),['definition','starts','high_days','positive_rows','changed_labels','roc_auc','average_precision','accuracy','precision','recall','f1','fp']])+'</section>'
    content += '<section><h2>Quins inicis canvien?</h2><p>El recompte d’inicis és de tot el semestre; la cobertura de 135 episodis exigeix, a més, set dies previs amb prediccions. Una data nova no implica necessàriament un esdeveniment nou: pot ser un desplaçament del començament d’un episodi.</p>'+table(changes)
    content += '<h3>Exemples amb 2 IQR, ordenats per visites i sense usar les prediccions</h3>'+table(threshold_cases[['title','date','views','median_30','old_threshold','alternative_threshold','views_to_median']])+'</section>'
    for domain in sorted(pred.domain.unique()):
        content += '<section><h2>'+html.escape(domain)+'</h2>'+table(summary.loc[summary.domain.eq(domain),['definition','starts','positive_rows','roc_auc','average_precision','precision','recall','f1']])+'</section>'
    content += '<section><h2>Casos per revisar visualment</h2><p>Exemples seleccionats per tipus d’error, amb preferència per puntuacions altes i articles diferents; els episodis no anticipats s’ordenen per màxim de visites. La franja mostra els set dies posteriors a la data destacada. Les gràfiques són evidència per revisar, no etiquetes humanes.</p>'
    for index,row in enumerate(cases):
        content += plot_case(views,states,row,pred,report/f'case_{index+1:02d}.png')
    content += '</section><section><h2>Interpretació metodològica</h2><p>Primer cal acordar si l’objectiu és anticipar l’inici d’un episodi nou o detectar qualsevol període de trànsit alt, i revisar una mostra de casos alts, moderats i normals sense mirar les prediccions. Després podem comparar definicions amb el criteri fixat. Si canviem les etiquetes, cal regenerar també les variables que depenen de pics, reentrenar totes les referències i validar en períodes reservats. No hem de triar què és un pic perquè augmenti l’AUC del model actual.</p></section>'
    content += '<section><h2>Conclusió de la revisió</h2><p>La regla actual és una referència coherent per a pujades fortes. Hi ha casos rellevants en articles variables que superen el doble de la mediana però queden per sota de mediana + 3 IQR. La variant de 2 IQR, mantenint el doble de la mediana, és una candidata concreta a revisió: afegeix menys episodis que baixar el mínim a 1,5 i manté el requisit d’una pujada forta.</p><p>No es recomana substituir automàticament la definició. La millora de les mètriques amb etiquetes diferents no prova que siguin millors. A més, el problema de ciència i tecnologia persisteix: la variant de 2 IQR no recupera cap finestra positiva addicional entre els avisos emesos en aquest domini. Cal separar errors de definició, avisos tardans i dificultat real de predicció.</p></section>'
    content += '<p>Reproducció: <code>python scripts/audit_peak_definition.py</code>. Dades detallades a <code>reports/peak_definition_audit/</code>.</p></html>'
    (ROOT/'reports/errors_i_definicio_pic.html').write_text(content,encoding='utf-8')
    print(summary.loc[summary.domain.eq('all'),['definition','starts','positive_rows','roc_auc','average_precision','accuracy','precision','recall','f1','fp']].to_string(index=False))
    print('\nFalse alerts:',categories.to_string(index=False))
    print('\nOverlapping indicators:',flags)
    print('\nEpisodes',len(episodes),'covered',int(episodes.covered.sum()))
    print('\nTop missed episodes:\n',missing[['title','date','max_views','start_to_threshold','max_prior_score']].to_string(index=False))


if __name__ == '__main__':
    main()
