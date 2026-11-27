#!/usr/bin/env python3
"""Summarize observed metrics. Never invent missing defense/clean data."""
from __future__ import annotations
import argparse,csv,json,statistics
from pathlib import Path

def load(p):
    if not p.exists():return None
    with p.open(newline='',encoding='utf8') as f:return {int(x['round']):x for x in csv.DictReader(f)}

def mean(vals):return sum(vals)/len(vals) if vals else None

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--repo',type=Path,default=Path('.'))
    a.add_argument('--tag-prefix',default='test')
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--rounds',type=int,default=20)
    a.add_argument('--warmup',type=int,default=5)
    x=a.parse_args()
    root=x.repo.expanduser().resolve()
    manifest=json.loads((root/'SA_JOINT_V13_STANDALONE_MANIFEST.json').read_text())
    method='sa_joint';out=root/'xfed_outputs'
    name=lambda kind,vis:f'{x.tag_prefix}_{method}_{kind}_{vis}_s{x.seed}'
    clean=load(out/f'{name("clean",0)}_eval.csv')
    if clean is None:
        print('CLEAN MSE CSV NOT FOUND: cannot calculate damage relative to clean.')
        print('Original server must export <tag>_eval.csv with round,eval_mse,eval_mae.')
    results=[]
    for vis in (0,25,50,75,100):
        tag=name('attack',vis)
        info=out/f'{tag}_run.json'
        if not info.exists():continue
        status=json.loads(info.read_text()).get('status')
        diag=load(out/f'{tag}_visibility.csv')
        att=load(out/f'{tag}_eval.csv')
        if not diag:
            print('Missing attacker log:',tag);continue
        rounds=[r for r in sorted(diag) if r>x.warmup]
        if att and clean:
            paired=[r for r in rounds if r in clean and r in att]
            dmse=[float(att[r]['eval_mse'])-float(clean[r]['eval_mse']) for r in paired]
        else:paired=[];dmse=[]
        row=dict(method=method,visibility=vis,run_status=status,rounds=len(rounds),
           attempts=sum(int(diag[r]['attack_active']) for r in rounds),
           fixed_observed_ids=diag[rounds[-1]]['observed_ids'] if rounds else '',
           mean_proxy_pass=mean([float(diag[r]['proxy_pass_rate']) for r in rounds]),
           mean_predicted_proxy_gain=mean([float(diag[r]['predicted_local_mse_gain']) for r in rounds]),
           best_effort=sum(int(diag[r]['best_effort']) for r in rounds),
           mean_global_mse=mean([float(att[r]['eval_mse']) for r in rounds if r in att]) if att else None,
           mean_delta_mse=mean(dmse),last5_delta_mse=mean(dmse[-5:]),
           final_delta_mse=dmse[-1] if dmse else None)
        results.append(row)
    if not results:
        print('No attack runs found; check --tag-prefix and --seed');return
    dest=out/f'{x.tag_prefix}_{method}_summary.csv'
    with dest.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    for row in results:print(row)
    print('WROTE:',dest)
    print('NOTE: for real accepted/rejected counts, use server-only defense log; '
          'the attacker log is never a substitute for real server decisions.')

if __name__=='__main__':main()
