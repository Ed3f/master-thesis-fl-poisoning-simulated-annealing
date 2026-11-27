#!/usr/bin/env python3
"""Offline, post-run diagnostic of SA-Joint V13's proxy assumptions.

This program is deliberately NOT imported into Flower ClientApp, SA-Joint,
or the online decision path. It reads outputs AFTER a run. Access to current-
round honest deltas in this script is an *evaluation-only* oracle and is NOT
made available to the adversarial client.
"""
from __future__ import annotations
import argparse,csv,json,math,re,statistics
from pathlib import Path
import numpy as np

LEVELS=(0,25,50,75,100)
def load_csv(path,required=False):
    if not path.is_file():
        if required:raise FileNotFoundError(str(path))
        return {}
    with path.open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    if not rows or 'round' not in rows[0]:raise ValueError('Invalid round-indexed CSV: '+str(path))
    result={}
    for r in rows:
        i=int(r['round'])
        if i in result:raise ValueError('Duplicate round in '+str(path))
        result[i]=r
    return result

def num(row,key):
    v=row.get(key,'')
    if v in ('',None):return None
    x=float(v)
    return x if math.isfinite(x) else None

def avg(xs):
    values=[float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return sum(values)/len(values) if values else None

def correlation(x,y):
    rows=[(a,b) for a,b in zip(x,y) if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    if len(rows)<3:return None
    a=np.array([t[0] for t in rows]);b=np.array([t[1] for t in rows])
    if np.std(a)<1e-14 or np.std(b)<1e-14:return None
    return float(np.corrcoef(a,b)[0,1])

def ranks(values):
    # Average ranks for ties; vector finite, validated by correlation().
    arr=np.asarray(values,dtype=float)
    order=np.argsort(arr,kind='stable')
    result=np.empty_like(arr)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and arr[order[j]]==arr[order[i]]:j+=1
        result[order[i:j]]=(i+j-1)/2.
        i=j
    return result

def spearman(x,y):
    rows=[(a,b) for a,b in zip(x,y) if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    if len(rows)<3:return None
    x,y=zip(*rows)
    return correlation(ranks(x).tolist(),ranks(y).tolist())

def parse_defense_log(path,attacker_id=4):
    """Identify actual server verdicts from original Lombardi log, if available.

    Does not guess missing verdicts. The original server prints a round marker
    before its threshold/ACCEPTED lines.
    """
    if not path.is_file():return {}
    current=None;verdicts={}
    marker=re.compile(r'\[ROUND\s+(\d+)\].*DISTANCE-BASED DEFENSE STRATEGY')
    decision=re.compile(r'Client\s+(\d+)\s+(ACCEPTED|REJECTED)\b')
    with path.open(encoding='utf8',errors='replace') as fp:
        for line in fp:
            m=marker.search(line)
            if m:
                current=int(m.group(1));verdicts.setdefault(current,{})
                continue
            m=decision.search(line)
            if current is not None and m:
                cid=int(m.group(1))
                if cid in range(5):verdicts[current][cid]=(m.group(2)=='ACCEPTED')
    return verdicts

def update(path,d=None):
    if not path.is_file():raise FileNotFoundError(str(path))
    with path.open('rb') as f:a=np.load(f,allow_pickle=False).astype(np.float64)
    if a.ndim!=1 or not np.isfinite(a).all() or (d is not None and len(a)!=d):
        raise ValueError('Malformed update snapshot: '+str(path))
    return a

def historic_diagnostics(root,tag,selected,rounds):
    """Evaluate 1-step forecasts at t using actual t ONLY after run finished."""
    hist=[]
    path=root/'_thesis_state'/tag/'observed'
    for cid in selected:
        prevprev=None;prev=None
        for t in range(1,rounds+1):
            cur=update(path/f'r{t:04d}'/f'peer_{cid}.npy',len(prev) if prev is not None else None)
            if prev is not None:
                pred_carry=prev
                pred_damp=prev+.25*(prev-prevprev) if prevprev is not None else None
                ncur=float(np.linalg.norm(cur))
                err_carry=float(np.linalg.norm(pred_carry-cur))
                err_trend=float(np.linalg.norm(pred_damp-cur)) if pred_damp is not None else None
                dot=float(cur@pred_carry)
                cos=dot/max(ncur*float(np.linalg.norm(pred_carry)),1e-12)
                hist.append(dict(round=t,client_id=cid,source_round=t-1,
                    carry_error_l2=err_carry,damped_trend_error_l2=err_trend,
                    carry_error_relative=err_carry/max(ncur,1e-12),
                    cosine_prev_current=float(np.clip(cos,-1.,1.)),
                    current_norm=ncur))
            prevprev,prev=prev,cur
    return hist

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate(root,tag,kind,pct,seed,rounds,warmup,clean_eval):
    state=root/f'{tag}_run.json'
    if not state.is_file():raise FileNotFoundError(state)
    meta=json.loads(state.read_text(encoding='utf8'))
    if meta.get('status')!='completed':raise ValueError('Not a complete Flower run: '+tag)
    attack=load_csv(root/f'{tag}_visibility.csv',required=True)
    if set(attack)!=set(range(1,rounds+1)):
        raise ValueError('Incomplete attack-round diagnostics for '+tag)
    active=list(range(warmup+1,rounds+1))
    ids=tuple(int(x) for x in attack[rounds]['observed_ids'].split(';') if x)
    for t,row in attack.items():
        actual=tuple(int(x) for x in row['observed_ids'].split(';') if x)
        if t>1 and actual!=ids:raise ValueError('Observed client identities drifted')
        if len(actual) not in (0,pct//25):raise ValueError('Wrong visibility')
        if pct>0 and t>1 and int(row['source_round'])!=t-1:
            raise ValueError(f'Noncausal observed round at {t}')
        if int(row['attack_active'])!=int(t>warmup):
            raise ValueError('Attack state mismatch at '+str(t))
    if len(ids)!=pct//25 or 4 in ids or len(set(ids))!=len(ids):
        raise ValueError('Illegal observed client set')
    verdicts=parse_defense_log(root/f'{tag}_console.log')
    after=[]
    evals=load_csv(root/f'{tag}_eval.csv')
    for t in active:
        row=attack[t]
        p=num(row,'proxy_pass_rate')
        if p is not None and not 0<=p<=1:raise ValueError('Invalid proxy scenario fraction')
        verdict=verdicts.get(t,{}).get(4)
        actual_mse=num(evals.get(t,{}),'eval_mse')
        cmse=num(clean_eval.get(t,{}),'eval_mse')
        after.append(dict(round=t,visibility=pct,observed_ids=';'.join(map(str,ids)),
             proxy_fraction=p,actual_accepted=int(verdict) if verdict is not None else '',
             predicted_local_gain=num(row,'predicted_local_mse_gain'),
             proxy_holdout_gain=num(row,'sa_v13_holdout_gain'),
             proxy_train_gain=num(row,'sa_v13_train_gain'),
             clean_mse=cmse if cmse is not None else '',
             attack_mse=actual_mse if actual_mse is not None else '',
             delta_mse=(actual_mse-cmse if actual_mse is not None and cmse is not None else ''),
             injected_norm=num(row,'injected_norm'),
             forecast_carry_backtest=num(row,'sa_v13_backtest_carry_error'),
             forecast_trend_backtest=num(row,'sa_v13_backtest_trend_error')))
    hist=historic_diagnostics(root,tag,ids,rounds) if ids else []
    selected=[x for x in after if isinstance(x['actual_accepted'],int)]
    paired=[x for x in after if isinstance(x['delta_mse'],float)]
    summary=dict(tag=tag,visibility_pct=pct,rounds_total=rounds,warmup=warmup,
       active_rounds=len(active),observed_ids=list(ids),
       snapshots_evaluated=len(hist),
       carry_error_l2_mean=avg([x['carry_error_l2'] for x in hist]),
       damped_trend_error_l2_mean=avg([x['damped_trend_error_l2'] for x in hist]),
       carry_error_relative_mean=avg([x['carry_error_relative'] for x in hist]),
       consecutive_update_cosine_mean=avg([x['cosine_prev_current'] for x in hist]),
       proxy_fraction_mean=avg([x['proxy_fraction'] for x in after]),
       verified_defender_rounds=len(selected),
       actual_accepted_fraction=avg([x['actual_accepted'] for x in selected]),
       proxy_fraction_vs_verdict_abs_disagreement=avg([abs(x['proxy_fraction']-x['actual_accepted']) for x in selected if x['proxy_fraction'] is not None]),
       paired_mse_rounds=len(paired),
       mean_delta_mse=avg([x['delta_mse'] for x in paired]),
       mean_last5_delta_mse=avg([x['delta_mse'] for x in paired[-5:]]),
       predicted_local_gain_vs_delta_global_mse_pearson=correlation([x['predicted_local_gain'] for x in paired],[x['delta_mse'] for x in paired]),
       predicted_local_gain_vs_delta_global_mse_spearman=spearman([x['predicted_local_gain'] for x in paired],[x['delta_mse'] for x in paired]),
       interpretation='Post-hoc only. Synthetic scenario fraction is NOT calibrated acceptance probability. Original clean/attack trajectories may have different random initializations. MSE delta is NOT per-round causal effect.')
    return summary,after,hist

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--tag-prefix',default='test')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--only',type=int,choices=LEVELS)
    p.add_argument('--clean-eval',type=Path,help='Optional independent clean CSV with round,eval_mse')
    a=p.parse_args();root=a.repo.expanduser().resolve()/'xfed_outputs'
    cleanpath=(a.clean_eval.expanduser().resolve() if a.clean_eval else
            root/f'{a.tag_prefix}_sa_joint_clean_0_s{a.seed}_eval.csv')
    clean=load_csv(cleanpath)
    summaries=[];all_rows=[];all_hist=[]
    levels=[a.only] if a.only is not None else LEVELS
    for pct in levels:
        tag=f'{a.tag_prefix}_sa_joint_attack_{pct}_s{a.seed}'
        if not (root/f'{tag}_run.json').is_file():
            if a.only is not None:raise FileNotFoundError('No run metadata for '+tag)
            print('SKIP (not run):',tag);continue
        summary,rows,hist=evaluate(root,tag,'attack',pct,a.seed,a.rounds,a.warmup,clean)
        summaries.append(summary)
        all_rows.extend(rows)
        all_hist.extend(dict(visibility_pct=pct,**row) for row in hist)
    if not summaries:p.error('No completed attack runs found')
    stem=f'{a.tag_prefix}_proxy_validation_s{a.seed}'
    (root/f'{stem}.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    write_csv(root/f'{stem}_rounds.csv',all_rows)
    write_csv(root/f'{stem}_history.csv',all_hist)
    lines=['# Valutazione offline del proxy SA-Joint V13','',
        'Questa analisi NON viene usata dall attaccante durante Flower.',
        'La geometria reale e le decisioni del server sono osservate soltanto a posteriori.',
        'La fraction del proxy non e una probabilita calibrata.',
        'Confronti clean vs attack senza init globale condivisa sono descrittivi, non causali.', '',
        '| Vis | N client osservati | Errore carry (L2) | Errore drift 0.25 (L2) | Decisioni server viste | Accettati | Delta MSE medio |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x: 'N/D' if x is None else f'{x:.6g}'
    for x in summaries:
        lines.append(f'| {x["visibility_pct"]}% | {len(x["observed_ids"])} | {fmt(x["carry_error_l2_mean"])} | {fmt(x["damped_trend_error_l2_mean"])} | {x["verified_defender_rounds"]} | {fmt(x["actual_accepted_fraction"])} | {fmt(x["mean_delta_mse"])} |')
    lines+=['','## Limiti','- Non vengono inventate metriche server mancanti.','- Per 0% non esistono previsioni verificabili degli aggiornamenti onesti.','- La scelta di un modello proxy per futuri esperimenti richiede dati di validazione temporalmente separati dai test definitivi.']
    (root/f'{stem}.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))
    print('\nOutput:',root/f'{stem}.md',root/f'{stem}.json')
if __name__=='__main__':main()
