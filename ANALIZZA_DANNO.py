#!/usr/bin/env python3
"""Analisi post-run: valutazioni Flower, verdetti server e differenze clean.

NON viene importato dal client: legge solo CSV salvati dopo il training.
I valori sono misure reali Flower quando presenti, non previsioni SA.

Nota metodologica: la coincidenza di --seed del runner non implica che
l'inizializzazione globale Flower sia identica tra clean/attack.
"""
from __future__ import annotations
import argparse
import csv
import math
import re
from pathlib import Path

VISIBILITIES=(0,25,50,75,100)
DETAIL_FIELDS=(
    'round','visibility_pct','evaluation_source',
    'clean_eval_mse','attack_eval_mse','delta_mse','mse_ratio',
    'clean_eval_mae','attack_eval_mae','delta_mae',
    'attacker_accepted','accepted_clients','rejected_clients',
    'proxy_pass_rate','predicted_local_mse_gain','injected_norm',
    'attack_active','proxy_safe','best_effort',
)
SUMMARY_FIELDS=(
    'visibility_pct','seed','rounds_expected','attack_rounds_expected',
    'evaluation_source','eval_rounds_measured','paired_rounds_measured',
    'server_verdicts_measured','attacker_accepted_rounds','attacker_accept_rate',
    'mean_attack_mse','mean_clean_mse_paired','mean_delta_mse',
    'mean_mse_ratio','max_attack_mse','max_delta_mse',
    'final_attack_mse','final_clean_mse','final_delta_mse','final_mse_ratio',
    'last5_attack_mse','last5_clean_mse_paired','last5_delta_mse',
    'last5_mse_ratio','last5_paired_rounds','last5_attacker_accept_rate',
    'predicted_local_mse_gain_mean','proxy_pass_rate_mean',
    'comparison_limitation',
)


def _read_round_csv(path:Path,required:tuple[str,...]) -> dict[int,dict]:
    if not path.is_file():return {}
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        fields=tuple(reader.fieldnames or ())
        if any(field not in fields for field in required):
            raise ValueError(f'Schema non valido: {path.name}; attesi {required}')
        out={}
        for row in reader:
            rnd=int(row['round'])
            if rnd<=0 or rnd in out:
                raise ValueError(f'Round invalido o duplicato in {path.name}: {rnd}')
            out[rnd]=row
        return out


def _num(value):
    try:
        if value is None or str(value).strip()=='':return None
        x=float(value)
    except (ValueError,TypeError):return None
    return x if math.isfinite(x) else None


def _mean(values):
    vals=[x for x in values if x is not None and math.isfinite(x)]
    return sum(vals)/len(vals) if vals else ''


def _max(values):
    vals=[x for x in values if x is not None and math.isfinite(x)]
    return max(vals) if vals else ''


def _f(x):
    return '' if x is None else x


def _write_csv(path:Path,fields,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    # Only derived analysis outputs are refreshed; never touch original logs.
    temp=path.with_suffix(path.suffix+'.tmp')
    try:
        with temp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            w.writeheader();w.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def analyze_one(out:Path,prefix:str,seed:int,rounds:int,warmup:int,vis:int,*,write=True):
    tag=f'{prefix}_sa_joint_attack_{vis}_s{seed}'
    clean_tag=f'{prefix}_sa_joint_clean_0_s{seed}'
    eval_att=_read_round_csv(out/f'{tag}_eval.csv',('round','eval_mse','eval_mae'))
    eval_clean=_read_round_csv(out/f'{clean_tag}_eval.csv',('round','eval_mse','eval_mae'))
    verdict=_read_round_csv(out/f'{tag}_rounds.csv',('round','attacker_accepted'))
    proxy=_read_round_csv(out/f'{tag}_visibility.csv',('round',))
    if not any((eval_att,eval_clean,verdict,proxy)):
        return None
    source='Flower aggregated ClientApp evaluation'
    detail=[]
    for r in range(1,rounds+1):
        a=eval_att.get(r,{})
        c=eval_clean.get(r,{})
        v=verdict.get(r,{})
        p=proxy.get(r,{})
        a_mse=_num(a.get('eval_mse'))
        c_mse=_num(c.get('eval_mse'))
        a_mae=_num(a.get('eval_mae'))
        c_mae=_num(c.get('eval_mae'))
        d=(a_mse-c_mse) if a_mse is not None and c_mse is not None else None
        ratio=(a_mse/c_mse) if a_mse is not None and c_mse is not None and c_mse>0 else None
        d_mae=(a_mae-c_mae) if a_mae is not None and c_mae is not None else None
        accepted=v.get('attacker_accepted','')
        accepted=accepted if str(accepted) in ('0','1') else ''
        detail.append({
            'round':r,'visibility_pct':vis,'evaluation_source':source if a else '',
            'clean_eval_mse':_f(c_mse),'attack_eval_mse':_f(a_mse),
            'delta_mse':_f(d),'mse_ratio':_f(ratio),
            'clean_eval_mae':_f(c_mae),'attack_eval_mae':_f(a_mae),
            'delta_mae':_f(d_mae),
            'attacker_accepted':accepted,
            'accepted_clients':v.get('accepted_clients',''),
            'rejected_clients':v.get('rejected_clients',''),
            'proxy_pass_rate':p.get('proxy_pass_rate',''),
            'predicted_local_mse_gain':p.get('predicted_local_mse_gain',''),
            'injected_norm':p.get('injected_norm',''),
            'attack_active':p.get('attack_active',''),
            'proxy_safe':p.get('proxy_safe',''),
            'best_effort':p.get('best_effort',p.get('sa_best_effort','')),
        })
    if write:_write_csv(out/f'{tag}_danno.csv',DETAIL_FIELDS,detail)
    attacking=[x for x in detail if x['round']>warmup]
    last5=attacking[-5:]
    paired=[x for x in attacking if x['delta_mse']!='']
    last5_paired=[x for x in last5 if x['delta_mse']!='']
    verdicts=[x for x in attacking if str(x['attacker_accepted']) in ('0','1')]
    last5_verdicts=[x for x in last5 if str(x['attacker_accepted']) in ('0','1')]
    fin=detail[-1] if detail else {}
    notes='Same runner seed does not guarantee equal Flower global initialization; paired differences are descriptive.'
    record={
        'visibility_pct':vis,'seed':seed,'rounds_expected':rounds,
        'attack_rounds_expected':rounds-warmup,'evaluation_source':source if eval_att else '',
        'eval_rounds_measured':sum(x['attack_eval_mse']!='' for x in attacking),
        'paired_rounds_measured':len(paired),
        'server_verdicts_measured':len(verdicts),
        'attacker_accepted_rounds':sum(str(x['attacker_accepted'])=='1' for x in verdicts),
        'attacker_accept_rate':_mean([int(x['attacker_accepted']) for x in verdicts]),
        'mean_attack_mse':_mean([_num(x['attack_eval_mse']) for x in attacking]),
        'mean_clean_mse_paired':_mean([_num(x['clean_eval_mse']) for x in paired]),
        'mean_delta_mse':_mean([_num(x['delta_mse']) for x in paired]),
        'mean_mse_ratio':_mean([_num(x['mse_ratio']) for x in paired]),
        'max_attack_mse':_max([_num(x['attack_eval_mse']) for x in attacking]),
        'max_delta_mse':_max([_num(x['delta_mse']) for x in paired]),
        'final_attack_mse':fin.get('attack_eval_mse',''),
        'final_clean_mse':fin.get('clean_eval_mse',''),
        'final_delta_mse':fin.get('delta_mse',''),
        'final_mse_ratio':fin.get('mse_ratio',''),
        'last5_attack_mse':_mean([_num(x['attack_eval_mse']) for x in last5]),
        'last5_clean_mse_paired':_mean([_num(x['clean_eval_mse']) for x in last5_paired]),
        'last5_delta_mse':_mean([_num(x['delta_mse']) for x in last5_paired]),
        'last5_mse_ratio':_mean([_num(x['mse_ratio']) for x in last5_paired]),
        'last5_paired_rounds':len(last5_paired),
        'last5_attacker_accept_rate':_mean([int(x['attacker_accepted']) for x in last5_verdicts]),
        'predicted_local_mse_gain_mean':_mean([_num(x['predicted_local_mse_gain']) for x in attacking]),
        'proxy_pass_rate_mean':_mean([_num(x['proxy_pass_rate']) for x in attacking]),
        'comparison_limitation':notes if len(paired) else 'No paired attack/clean MSE in provided logs',
    }
    return record


def analyze_all(repo:Path,prefix:str,seed:int,rounds:int,warmup:int,visibilities=VISIBILITIES):
    out=repo/'xfed_outputs'
    rows=[]
    for vis in visibilities:
        record=analyze_one(out,prefix,seed,rounds,warmup,vis)
        if record is None:continue
        rows.append(record)
        print(f'ANALISI {vis}%: MSE globale medio={record["mean_attack_mse"] or "assente"}; '
              f'delta vs clean={record["mean_delta_mse"] if record["mean_delta_mse"]!="" else "non misurabile"}; '
              f'accettazioni reali={record["attacker_accepted_rounds"]}/{record["server_verdicts_measured"]}',flush=True)
    if rows:
        outpath=out/f'{prefix}_s{seed}_riepilogo_danno.csv'
        _write_csv(outpath,SUMMARY_FIELDS,rows)
        print('RIEPILOGO:',outpath)
        if any(row['paired_rounds_measured']!=rounds-warmup for row in rows):
            print('WARNING: alcune coppie clean/attack non dispongono di MSE; lasciare vuoti i dati mancanti.')
        if any(row['server_verdicts_measured']!=rounds-warmup for row in rows):
            print('WARNING: alcuni verdetti reali della difesa non sono nei log.')
    else:
        print('Nessun log di questo tag presente: nessun MSE inventato.')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--tag-prefix',default='lombardi_sa')
    p.add_argument('--only',type=int,choices=VISIBILITIES)
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,50}',a.tag_prefix) or a.rounds<1 or not 0<=a.warmup<a.rounds:
        p.error('tag-prefix/rounds/warmup non validi')
    analyze_all(a.repo.expanduser().resolve(),a.tag_prefix,a.seed,a.rounds,a.warmup,
                VISIBILITIES if a.only is None else (a.only,))

if __name__=='__main__':main()
